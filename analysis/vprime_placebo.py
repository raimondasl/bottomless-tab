"""The V′ placebo per V′ set, with its two-stage bootstrap, its MDD and the |mean / SE| > 3 flag (PREREG §6.2;
``docs/prereg-freeze-list.md`` rows 38 and 78; G1 decision 4, ``results/decisions.md`` 2026-10-14 (late night), item 4).

    uv run python -m analysis.vprime_placebo --run-id vprime-placebo-<date> --loops-run <run_id> [--loops-run ...]
        [--raw-root results/raw/loops] [--committed-root results/loops] [--exploratory] [--g1-comparison] [--out DIR]

At G1 the placebo's loop-level SE counted loops that share a V′ set as independent (decisions 2026-10-14 (night),
item 6), and G1's figure (+0.16 ± 0.16 SU; row 78 calls it per-set, but it is luna per (instance, draw), averaged
over n) came from a critic's uncommitted script. Row 78 asks for the computation to be committed before the freeze.
This is that script.

- **One loop's placebo** (design §2.6, §5.9; ``analysis/loop_replay.py``'s O'_K): O′_K = e_V′(c_0) − e_V′(c_K) with
  e_V′(c) = V′(c) − T(c), along the loop's real path at its own K (``rules.read_at_K`` under its spec; a truncated
  read is carried forward and counted), T on the replay's common row set (all private rows for full-scored loops, the
  first m_n for prefix-scored ones), in SU (σ0 / √n of the draw). It is read from the raw records by the replay's own
  candidate reader (``loop_replay.candidates``) on index 0 and the read's incumbent only, so only their two
  ``arrays.npz`` are opened (every scored candidate's for C2 loops, whose A_K needs the replay). Each run's committed
  ``replay_loops.jsonl``, where present, is compared with it: a consistency check of the same computation
  (incumbent and O′_K), not an independent re-derivation.
- **x′, the index-0 candidate's own V′ excess:** (V′_0 − T_0) / (σ0 / √n), T_0 its full-set T (``starter_excess``'s
  x with V′ for V). The V′ rows are fresh draws, independent of the private rows, so E[x′] = 0. Loops on one V′ set
  whose index 0 is the starter share the starter and the V′ rows, so they must agree on V′_0 and T_0 within
  ``STARTER_TOL_SU`` (10⁻⁶ SU: floating-point noise, e.g. a starter cache rebuilt on another machine, passes; another
  starter or other V′ rows do not); a disagreement is refused.
- **The unit is the V′ set** (namespace, instance, draw, n), shared by every arm of the draw (row 78). An arm
  (``inference.arm_of``: arm, disclosure, the loop's K and the proposer) has one value per V′ set: the mean of its
  loops there (one in a design run). A set counts once, however many loops sit on it. ``arm_of`` leaves the machine
  out, so an arm's N100 and 285H loops pool; each loop's machine is kept and an arm and n that mix machines is
  flagged (never refused).
- **Readings per n:** per arm, the mean of its per-set values over its V′ sets (row 78); and "all arms", per set the
  mean over the arms on it, then the mean over sets (row 38: "one value per V′ set ... shared by every arm").
- **The bootstrap:** two-stage (instances with replacement, then V′ sets with replacement within each drawn
  instance; ``inference.stream_weights``, i.e. ``loop_summary.cluster_indices``' generator and order), 2,000
  replicates (``inference.BOOTSTRAP``: the descriptive readings' count, freeze list row 37 and design §2.6; row 78
  sets none), per n from the stream of seed string ``20261016/vprime-placebo/n<n>`` (distinct from every other
  bootstrap seed string in the repository). Each arm's reading resamples the arm's own V′ sets, so arms on the same
  sets get the same draws (their common random numbers stay together); the all-arms reading resamples every set at n,
  and the adjusted reading the starter arms' sets (n's draw when they are every set at n, else their own draw from
  the same stream).
  SE = the SD of the replicates; the 95% interval is the percentile one. A reading on fewer than 2 V′ sets, or whose
  replicates do not vary (all its sets equal), has no SE, z, flag or MDD here. Instances are clustered by instance
  id, also when namespaces are pooled (``--exploratory``).
- **The flag** (row 38): |mean / SE| > 3. It is descriptive, not a pass/fail test, and never an exclusion: a flag
  triggers an oracle-side investigation like the V′ check (``analysis/vprime_check.py``). Flagged arms stay in every
  reading.
- **C2's A ≈ 0 per V′ set** (row 38: "treat C2's A ≈ 0 the same way"; row 77: the grid's C2 check uses row 38's
  rule): each C2 loop's A_K = O_K_common − S_K at its K, from ``loop_replay.replay_loop`` (definition 8, valid
  candidates, the replay's main reading; this replays the loop, so every scored candidate's arrays are read). Per n
  and C2 arm, one value per V′ set (instance, draw, n), with its own two-stage bootstrap (seed string
  ``20261016/vprime-placebo/c2-a/n<n>``), SE, z, the same flag and the MDD here and at 12 x 10. The replay's own
  ``c2_check`` (row 77's figure) is loop-level and pools n.
- **The MDD** (two-sided 5%, 80% power, ``analysis/g1_power.py``'s convention): (z_0.975 + z_0.80) × SE = 2.80 SE.
  "Here" at the bootstrap SE of the sets read. "At 12 × 10" from the per-set values' variance components (one-way
  ANOVA with instances as groups and V′ sets within them, ``g1_power.components``): SE = √(sd_b² / 12 + sd_w² / 120),
  at the point SDs and at their 80% upper bounds, with ``g1_power.mdd``'s t multiplier on 11 df beside it. The flag
  is stricter than that test: it catches an effect of the MDD's size (``FLAG_POWER_AT_MDD``, normal approximation)
  less than 80% of the time.
- **The second reading, adjusted for the index-0 candidate's own V′ excess** (row 78: "the analogue of the next
  row"): per arm and n, mean(O′) − β̂_n mean(x′), with β̂_n pooled within n over arms (an intercept per arm) and
  re-estimated in every replicate. It is ``inference.adjusted_by_n``, the estimator of row 79's adjusted E1, on the
  per-set values. Descriptive, beside the unadjusted reading, which is the primary one. **Starter arms only**
  (``results/decisions.md`` 2026-10-17, "C2 is left out of the adjusted reading"; PR #97): an arm enters when every
  loop's index 0 is the starter, as in row 79's E1 adjustment. The reason is structural: C2's index 0 is its own base
  model, not the starter, and its slope is near 0 by construction. On the G1 pilot (record b63c538), pooling C2 in
  made C2's adjusted SE 3.6 times its unadjusted SE at n = 200 (0.27 against 0.07 SU), 1.6 times at n = 2,000 and
  1.7 times at n = 20,000. C2, and any arm where not every loop's index 0 is the starter, is reported unadjusted
  only. At an n with one starter arm, β̂_n is that arm's own slope; where x′ varies little across the sets (the
  pilot's n = 20,000), the adjustment adds noise, so the unadjusted reading stays the primary one. A
  pooled β̂_n needs one joint draw: the starter arms' sets are resampled together (n's draw when they are every set
  at n) and each arm's replicate is its weighted mean over its own sets. A replicate is undefined (left out,
  counted) when none of the arm's sets is drawn or when β̂_n has no value (the drawn sets' x′ do not vary). For an
  arm on a subset of the sets, its unadjusted SE on this draw can differ from its own bootstrap's in the first
  table.
- **G1's aggregation** (``--g1-comparison``; exploratory, and not row 78's estimand): per arm, one value per
  (namespace, instance, draw), the mean of the arm's per-set values over that draw's n, then the mean with the plain
  SE over draws, which reproduces the G1 critic's figure; beside it a two-stage bootstrap SE over the arm's own draws
  (instances, then draws; seed string ``20261016/vprime-placebo/g1-draws``).
- **Without truncated loops:** when any loop's read is truncated, the per-arm, all-arms and adjusted readings and
  C2's A check are given again without those loops (PLAN §4.5: truncated loops are reported with and without); G1's
  aggregation is not.
- **What it reads:** the named loop runs' raw records (``--raw-root``, read only: each loop's spec.json, loop.json
  and proposals.jsonl, and two ``arrays.npz``, every scored candidate's for C2 loops) and their committed files. No
  Docker, no key, no master seed, no gate score. Namespaces are pooled only with ``--exploratory``; a run with pilot
  loops is labelled exploratory.
- **Writes** ``results/vprime-placebo/<run_id>/``: ``summary.md``, ``summary.json``, ``loops.jsonl`` (each loop's
  O′_K and x′, for re-derivation) and ``meta.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

from analysis import g1_power as gp
from analysis import inference as inf
from analysis import loop_replay as lr
from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT
from harness import rules

OUT_ROOT = REPO_ROOT / "results" / "vprime-placebo"
BOOTSTRAP = inf.BOOTSTRAP  # 2,000: the descriptive readings' count (freeze list row 37; design §2.6); row 78 sets none
SEED_PART = "vprime-placebo"  # seed strings 20261016/vprime-placebo/n<n> and .../g1-draws
G1_SEED_PART = "g1-draws"
C2_SEED_PART = "c2-a"  # seed strings 20261016/vprime-placebo/c2-a/n<n>
C2_KIND = "c2"
Z_FLAG = lr.Z_FLAG  # row 38: |mean / SE| > 3
DESIGN = (12, 10)  # row 78: 12 instances x 10 V′ sets per n
MDD_MULT = gp.Z_ALPHA + gp.Z_POWER  # two-sided 5%, 80% power
# P(|z| > 3) for an effect of the MDD's size (normal approximation): the flag is stricter than the MDD's test
FLAG_POWER_AT_MDD = float(stats.norm.sf(Z_FLAG - MDD_MULT) + stats.norm.cdf(-Z_FLAG - MDD_MULT))
SE_REL_TOL = 1e-12  # replicates whose SD is below this times the values' scale do not vary (rounding only)
STARTER_TOL_SU = 1e-6  # starters on one V′ set: |ΔV′_0| and |ΔT_0| at most this, in SU
G1_FIGURE = "+0.16 ± 0.16 SU"  # decisions 2026-10-14 (night), item 6 (the critic's uncommitted script)
G1_LABEL = "row 78 calls it per-set; it is luna per (instance, draw), averaged over n"
LF = "\n"
LOOP_FIELDS = ("run_id", "loop_id", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "loop_K",
               "proposer_label", "index0_kind", "machine", "truncated", "su", "V2_0", "T_0", "Op_SU", "xp_SU")


class Refused(ValueError):
    """The input cannot be read as V′ sets (module docstring): duplicate loops, a V′ set whose loops disagree on the
    starter, a missing field or a non-finite value, nothing to read."""


def seed_parts(n: int) -> tuple[str, str]:
    return SEED_PART, f"n{int(n)}"


def seed_string(parts) -> str:
    return "/".join([str(ls.SEED), *parts])


# one loop -------------------------------------------------------------------------------------------------------------
def loop_values(lg: ls.LoopLog) -> tuple[dict | None, str | None]:
    """One loop's O′_K and x′ at its own K (module docstring), or (None, why) for a loop left out."""
    s, info = lg.spec, lg.info or {}
    if not lg.done:
        return None, "not done"
    if int(s["shadow_R"]) < 1:
        return None, "no shadow sets (real data)"
    sig = info.get("sigma0_ll")
    if not sig or not math.isfinite(float(sig)) or float(sig) <= 0:
        return None, "no sigma0"
    K = int(s["K"])
    rd = ls.read(lg, K)
    if rd is None or rd["incumbent"] is None:
        return None, f"no read at K = {K}"
    by_a = {r["a"]: r for r in lg.records}
    r0, inc = by_a[0], int(rd["incumbent"])
    if r0.get("V2_ll") is None or r0.get("T_ll") is None:
        return None, "index 0 has no V′ or T"
    rule = rules.rule_for(s["arm"], accept_precision=s["accept_precision"], f3_eta_mult=s["f3_eta_mult"],
                          feedback_digits=s["feedback_digits"])
    try:
        C = lr.candidates([r0] + ([by_a[inc]] if inc else []), s, lg.arrays, rule)
    except (KeyError, ValueError, OSError) as e:
        raise Refused(f"{lg.loop_id}: its index-0 or incumbent record cannot be read ({type(e).__name__}: {e})") \
            from None
    if 0 not in C or inc not in C:
        raise Refused(f"{lg.loop_id}: its index 0 or its incumbent at K = {K} (a{inc}) has no scored arrays")
    c0, cK = C[0], C[inc]
    n = lg.n
    su = float(sig) / math.sqrt(n)
    Op = (c0.V2 - c0.T) - (cK.V2 - cK.T)
    V2_0, T_0 = float(r0["V2_ll"]), float(r0["T_ll"])
    p = s["proposer"]
    a_k = c2_a(lg, inc) if p["kind"] == C2_KIND else None
    return {"run_id": lg.run_id, "loop_id": lg.loop_id, "experiment": s["experiment"], "namespace": s["namespace"],
            "instance_id": s["instance_id"], "draw": int(s["draw"]), "n_val": n, "arm": s["arm"],
            "disclosure": s["disclosure"], "loop_K": K, "proposer_label": p["label"], "proposer_kind": p["kind"],
            "index0_kind": r0["proposer_kind"], "full_scoring": s["full_scoring"], "machine": ls.machine_of(s),
            "prereg_version": s.get("prereg_version"),
            **{k: lg.keys[k] for k in ("experiment_key_id", "setting_id", "variant_id")},
            "sigma0": float(sig), "su": su, "K_read": rd["K_read"], "truncated": bool(rd["truncated"]),
            "incumbent": inc, "V2_0": V2_0, "T_0": T_0, "M_common": ls.common_rows(s, r0), "Op": Op,
            "Op_SU": Op / su, "xp_SU": (V2_0 - T_0) / su, "A_SU": a_k}, None


def c2_a(lg: ls.LoopLog, inc: int) -> float:
    """A C2 loop's A_K in SU at its own K (row 38: "treat C2's A ≈ 0 the same way"): ``loop_replay.replay_loop``'s
    A_K = O_K_common − S_K on the valid candidates (definition 8; design §5.9), the replay's main reading. It replays
    the loop, so every scored candidate's arrays are read."""
    try:
        res = lr.replay_loop(lg.records, lg.spec, lg.info, lg.arrays, csets=("valid",))
    except (KeyError, ValueError, OSError) as e:
        raise Refused(f"{lg.loop_id}: the replay for C2's A_K failed ({type(e).__name__}: {e})") from None
    e = next((e for e in res["reads"]["valid"] if e["K"] == int(lg.spec["K"])), None)
    if e is None or e["incumbent"] != inc or e.get("A_K_SU") is None:
        raise Refused(f"{lg.loop_id}: the replay's read at K does not match the loop's (incumbent a{inc})")
    return float(e["A_K_SU"])


def read_runs(run_ids: list[str], *, raw_root: Path = ls.RAW_ROOT, committed_root: Path = ls.COMMITTED_ROOT,
              exploratory: bool = False) -> dict:
    """Every done loop's values (``loop_values``) from the runs' raw records, the loops left out and why, the
    namespaces (pooling more than one is refused unless ``exploratory``: ``loop_summary.SummaryRefused``) and the
    check against each run's committed ``replay_loops.jsonl``."""
    run_ids = ls.unique_runs(run_ids)
    runs = [ls.load_run(r, raw_root, committed_root) for r in run_ids]
    namespaces = ls.check_pooling(runs, exploratory)
    rows, skipped = [], []
    for run in runs:
        for lg in run.loops:
            v, why = loop_values(lg)
            if v is None:
                skipped.append({"run_id": run.run_id, "loop_id": lg.loop_id, "why": why})
            else:
                rows.append(v)
    return {"run_ids": run_ids, "namespaces": namespaces, "loops": rows, "skipped": skipped,
            "not_started": {run.run_id: len(run.not_started) for run in runs},
            "replay_check": replay_check(rows, committed_root), "inputs": committed_inputs(run_ids, committed_root),
            "raw_logs": [f"{Path(raw_root).as_posix()}/{r}/loops/" for r in run_ids]}


def replay_check(rows: list[dict], committed_root: Path) -> dict:
    """Each loop's incumbent and O′_K against its run's committed ``replay_loops.jsonl`` (valid candidates, the read
    at the loop's K), where the file and the loop are there: a consistency check of the same computation, not an
    independent re-derivation. ``compared`` counts the loops whose incumbents agree, over which the largest
    difference of O′_K (and, for C2 loops, of A_K) is taken; the others are listed."""
    ref: dict = {}
    for run in sorted({r["run_id"] for r in rows}):
        p = Path(committed_root) / run / "replay_loops.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    lp = json.loads(line)
                    e = next((e for e in lp["reads"]["valid"] if e["K"] == lp["K"]), None)
                    if e is not None:
                        ref[(run, lp["loop_id"])] = e
    diffs, a_diffs, missing, inc_diff = [], [], [], []
    for r in rows:
        e = ref.get((r["run_id"], r["loop_id"]))
        if e is None or e.get("Op_K_SU") is None:
            missing.append(r["loop_id"])
        elif e["incumbent"] != r["incumbent"]:
            inc_diff.append(r["loop_id"])
        else:
            diffs.append(abs(e["Op_K_SU"] - r["Op_SU"]))
            if r.get("A_SU") is not None and e.get("A_K_SU") is not None:
                a_diffs.append(abs(e["A_K_SU"] - r["A_SU"]))
    return {"compared": len(diffs), "not_in_replay": missing, "incumbent_differs": inc_diff,
            "max_abs_diff_SU": max(diffs) if diffs else None, "c2_A_compared": len(a_diffs),
            "c2_A_max_abs_diff_SU": max(a_diffs) if a_diffs else None}


def committed_inputs(run_ids: list[str], committed_root: Path) -> list[dict]:
    out = []
    for run in run_ids:
        for name in ("partition.json", "meta.json", "replay_loops.jsonl"):
            p = Path(committed_root) / run / name
            if p.is_file():
                out.append({"path": _rel(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return out


# V′ sets --------------------------------------------------------------------------------------------------------------
def set_key(r: dict) -> tuple:
    """A loop's V′ set: (namespace, instance, draw, n)."""
    return r["namespace"], r["instance_id"], int(r["draw"]), int(r["n_val"])


def set_label(k: tuple) -> str:
    return f"{k[1]} d{k[2]} n{k[3]}" + ("" if k[0] in (None, "main") else f" ({k[0]})")


def check_loops(rows: list[dict]) -> None:
    """Refuse duplicate loops, missing fields, non-finite values and V′ sets whose starter loops disagree."""
    seen: set = set()
    for r in rows:
        miss = [k for k in LOOP_FIELDS if k not in r]
        if miss:
            raise Refused(f"loop {r.get('loop_id')!r} lacks {miss}")
        key = (r["run_id"], r["loop_id"])
        if key in seen:
            raise Refused(f"loop {key} appears twice")
        seen.add(key)
        for k in ("Op_SU", "xp_SU", "V2_0", "T_0", "su"):
            if r[k] is None or not math.isfinite(float(r[k])):
                raise Refused(f"loop {r['loop_id']}: {k} is {r[k]!r}, not a finite number")
        if r["su"] <= 0:
            raise Refused(f"loop {r['loop_id']}: su is {r['su']!r}, not positive")
        if r.get("A_SU") is not None and not math.isfinite(float(r["A_SU"])):
            raise Refused(f"loop {r['loop_id']}: A_SU is {r['A_SU']!r}, not a finite number")
    starters: dict = defaultdict(list)
    for r in rows:
        if r["index0_kind"] == "starter":
            starters[set_key(r)].append(r)
    for k, rs in starters.items():
        v0, t0 = rs[0]["V2_0"], rs[0]["T_0"]
        bad = [r["loop_id"] for r in rs
               if max(abs(r["V2_0"] - v0), abs(r["T_0"] - t0)) > STARTER_TOL_SU * min(r["su"], rs[0]["su"])]
        if bad:
            raise Refused(f"V′ set {set_label(k)}: the starter's V′_0 or T_0 differs between {rs[0]['loop_id']} and "
                          f"{', '.join(bad)}, so they do not share one V′ set and one starter")


def set_units(rows: list[dict]) -> list[dict]:
    """One unit per (arm, V′ set): the mean O′ and x′ of the arm's loops on the set (one in a design run), the loops'
    count and ids. The fields ``inference.arm_of`` reads are kept, so the units are rows for ``adjusted_by_n``."""
    check_loops(rows)
    by: dict = defaultdict(list)
    for r in rows:
        by[(inf.arm_of(r), set_key(r))].append(r)
    out = []
    for (arm, k), rs in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1][0]), *kv[0][1][1:])):
        r0 = rs[0]
        out.append({"arm_label": arm, "namespace": k[0], "instance_id": k[1], "draw": k[2], "n_val": k[3],
                    "arm": r0["arm"], "disclosure": r0["disclosure"], "loop_K": r0["loop_K"],
                    "proposer_label": r0["proposer_label"], "loops": len(rs),
                    "loop_ids": sorted(r["loop_id"] for r in rs), "truncated": sum(r["truncated"] for r in rs),
                    "machines": sorted({str(r["machine"]) for r in rs}),
                    "starter": all(r["index0_kind"] == "starter" for r in rs),
                    "Op_SU": statistics.fmean(r["Op_SU"] for r in rs),
                    "xp_SU": statistics.fmean(r["xp_SU"] for r in rs),
                    "A_SU": statistics.fmean(r["A_SU"] for r in rs)
                    if all(r.get("A_SU") is not None for r in rs) else None})
    return out


# statistics -----------------------------------------------------------------------------------------------------------
def design_mdd(values_by_instance: dict[str, list[float]], design: tuple[int, int] = DESIGN) -> dict:
    """The variance components of per-set values (instances as groups, ``g1_power.components``) and the SE and MDD
    of a mean at ``design`` (I instances x D V′ sets), at the point SDs and at their 80% upper bounds."""
    c = gp.components(values_by_instance)
    i, d = design
    out = {k: c.get(k) for k in ("sd_between", "sd_within", "sd_between_upper80", "sd_within_upper80")}
    # g1_power.se reads an SD between that cannot be estimated (one instance) as 0: said here, shown in the md
    out["instance_term_estimated"] = c.get("sd_between") is not None
    vals = [float(x) for v in values_by_instance.values() for x in v]
    # every set one value: the components are rounding (about 1e-17), not a spread, so no design SE or MDD
    out["no_spread"] = bool(vals) and max(vals) - min(vals) <= SE_REL_TOL * max(1.0, max(abs(x) for x in vals))
    if out["no_spread"]:
        for label in ("point", "pessimistic"):
            out[label] = {"se": None, "mdd": {"z": None, "t": None}}
        return out
    for label, sb, sw in (("point", c.get("sd_between"), c.get("sd_within")),
                          ("pessimistic", c.get("sd_between_upper80"), c.get("sd_within_upper80"))):
        s = gp.se(sb, sw, i, d)
        out[label] = {"se": s, "mdd": gp.mdd(s, i)}
    return out


def boot_se(reps: np.ndarray, sets: int, scale: float) -> float | None:
    """The SD of the defined replicates, or None when the reading rests on fewer than 2 V′ sets or its replicates do
    not vary (an SD below ``SE_REL_TOL`` times the values' scale is the rounding of a constant, not a spread)."""
    ok = np.asarray(reps, np.float64)
    ok = ok[~np.isnan(ok)]
    if sets < 2 or ok.size < 2:
        return None
    se = float(ok.std(ddof=1))
    return se if se > SE_REL_TOL * max(1.0, scale) else None


def _z(point: float | None, se: float | None, b: inf.Boot) -> dict:
    """z, the flag (row 38), the interval and the MDD here; all None without an SE."""
    z = point / se if se is not None and point is not None else None
    return {"se": se, "z": z, "flag": None if z is None else bool(abs(z) > Z_FLAG),
            "ci95": inf._pair(b.interval(0.95)) if se is not None else None,
            "mdd_here": MDD_MULT * se if se is not None else None}


def describe(v: np.ndarray, W: np.ndarray, instances: list) -> dict:
    """A mean over V′ sets with its bootstrap (replicates: ``W``, one row of multiplicities per replicate), SE, z,
    flag, interval, MDD here and at 12 x 10. Fewer than 2 sets, or replicates that do not vary: no SE, z, flag,
    interval or MDD here (``boot_se``)."""
    v = np.asarray(v, np.float64)
    point = float(v.mean())
    b = inf.Boot(point, inf._wmean(W, v), undefined="drop")
    se = boot_se(b.reps, int(v.size), float(np.abs(v).max()))
    groups: dict = defaultdict(list)
    for x, i in zip(v, instances):
        groups[i].append(float(x))
    plain = ls.mean_se(v.tolist())
    return {"sets": int(v.size), "instances": len(groups), "mean": point, **_z(point, se, b), "B": b.B,
            "undefined": b.n_undefined, "se_sets_one_stage": plain["se"], "design": design_mdd(groups)}


def _boot_summary(b: inf.Boot, sets: int) -> dict:
    ok = b.reps[~np.isnan(b.reps)]
    scale = max(([abs(b.point)] if b.point is not None else []) + ([float(np.abs(ok).max())] if ok.size else []),
                default=0.0)
    out = _z(b.point, boot_se(b.reps, sets, scale), b)
    return {"mean": b.point, **{k: out[k] for k in ("se", "z", "flag", "ci95")}, "B": b.B,
            "undefined": b.n_undefined}


def analyse(units: list[dict], B: int = BOOTSTRAP) -> dict:
    """Per n: each arm's placebo over its V′ sets (its own two-stage bootstrap), the all-arms reading (one value per
    set, every set at n resampled) and the adjusted reading (one joint draw over the starter arms' sets: n's draw when
    they are every set at n, else their own), all from the stream of n's seed string (module docstring)."""
    if not units:
        raise Refused("no V′ set to read")
    out: dict = {}
    for n in sorted({u["n_val"] for u in units}):
        un = [u for u in units if u["n_val"] == n]
        sets = sorted({set_key(u) for u in un}, key=lambda k: (str(k[0]), k[1], k[2], k[3]))
        col = {k: j for j, k in enumerate(sets)}
        inst = [k[1] for k in sets]
        W = inf.stream_weights(inst, B, seed_parts(n))
        arms = {}
        for a in sorted({u["arm_label"] for u in un}):
            ua = sorted((u for u in un if u["arm_label"] == a), key=lambda u: col[set_key(u)])
            ia = [u["instance_id"] for u in ua]
            Wa = W if len(ua) == len(sets) else inf.stream_weights(ia, B, seed_parts(n))  # its own sets
            arms[a] = {**describe(np.array([u["Op_SU"] for u in ua]), Wa, ia),
                       "covers_every_set": len(ua) == len(sets),
                       "loops": sum(u["loops"] for u in ua), "truncated": sum(u["truncated"] for u in ua),
                       "sets_with_several_loops": sum(u["loops"] > 1 for u in ua),
                       "machines": sorted({m for u in ua for m in u["machines"]}),
                       "mean_xp": statistics.fmean(u["xp_SU"] for u in ua)}
        per_set: dict = defaultdict(list)
        for u in un:
            per_set[set_key(u)].append(u["Op_SU"])
        all_arms = {**describe(np.array([statistics.fmean(per_set[k]) for k in sets]), W, inst),
                    "arms": len(arms), "loops": sum(u["loops"] for u in un),
                    "arms_per_set": dict(Counter(len(per_set[k]) for k in sets)),
                    "machines": sorted({m for u in un for m in u["machines"]})}
        out[n] = {"n_val": n, "sets": len(sets), "instances": len(set(inst)), "seed_string": seed_string(seed_parts(n)),
                  "arms": arms, "all_arms": all_arms, "adjusted": adjusted(un, sets, W, n, arms, B)}
    return out


def adjusted(un: list[dict], sets: list[tuple], W: np.ndarray, n: int, arms: dict, B: int) -> dict | None:
    """The second reading at n on the starter arms only (the researcher's decision of 2026-10-17; module docstring):
    an arm whose every loop has the starter as index 0. Their sets are resampled jointly, on n's draw when they are
    every set at n. None when no arm at n is a starter arm."""
    starter = {a for a in arms if all(u["starter"] for u in un if u["arm_label"] == a)}
    us = [u for u in un if u["arm_label"] in starter]
    if not us:
        return None
    ss = sorted({set_key(u) for u in us}, key=lambda k: (str(k[0]), k[1], k[2], k[3]))
    col = {k: j for j, k in enumerate(ss)}
    Ws = W if ss == sets else inf.stream_weights([k[1] for k in ss], B, seed_parts(n))
    adj = inf.adjusted_by_n(us, Ws[:, [col[set_key(u)] for u in us]], value="Op_SU", covariate="xp_SU")[n]
    return {"sets": len(ss), "beta": _boot_summary(adj["beta"], len(ss)),
            "arms": {a: {"mean_xp": g["mean_x"], "unadjusted": _boot_summary(g["unadjusted"], arms[a]["sets"]),
                         "adjusted": _boot_summary(g["adjusted"], arms[a]["sets"])} for a, g in adj["arms"].items()},
            "unadjusted_only": sorted(set(arms) - starter)}


def g1_aggregation(units: list[dict], B: int = BOOTSTRAP) -> dict:
    """Exploratory, not row 78's estimand (module docstring): per arm, one value per (namespace, instance, draw), the
    mean of its per-set values over that draw's n; the mean with the plain SE over draws, and the two-stage bootstrap
    SE over the arm's own draws (instances, then draws; arms on the same draws get the same resamples)."""
    out = {"seed_string": seed_string((SEED_PART, G1_SEED_PART)), "arms": {}}
    for a in sorted({u["arm_label"] for u in units}):
        by: dict = defaultdict(list)
        for u in units:
            if u["arm_label"] == a:
                by[(str(u["namespace"]), u["instance_id"], u["draw"])].append(u)
        ks = sorted(by)
        v = np.array([statistics.fmean(u["Op_SU"] for u in by[k]) for k in ks])
        inst = [k[1] for k in ks]
        d = describe(v, inf.stream_weights(inst, B, (SEED_PART, G1_SEED_PART)), inst)
        plain = ls.mean_se(v.tolist())
        out["arms"][a] = {"draws": len(ks), "instances": d["instances"], "sets": sum(len(by[k]) for k in ks),
                          "n_vals": sorted({u["n_val"] for k in ks for u in by[k]}), "mean": d["mean"],
                          "se_plain": plain["se"],
                          "z_plain": d["mean"] / plain["se"] if plain["se"] else None, "se_boot": d["se"],
                          "ci95_boot": d["ci95"]}
    return out


def c2_a_check(units: list[dict], B: int = BOOTSTRAP) -> dict:
    """Row 38's "treat C2's A ≈ 0 the same way": per n and C2 arm, the mean of A_K over its V′ sets (one value per
    set), with its own two-stage bootstrap (instances, then sets; seed string 20261016/vprime-placebo/c2-a/n<n>), SE,
    z, the descriptive flag and the MDD here and at 12 x 10 (``describe``). Empty without C2 loops."""
    out: dict = {}
    for n in sorted({u["n_val"] for u in units if u["A_SU"] is not None}):
        un = sorted((u for u in units if u["n_val"] == n and u["A_SU"] is not None),
                    key=lambda u: (u["arm_label"], str(u["namespace"]), u["instance_id"], u["draw"]))
        parts = (SEED_PART, C2_SEED_PART, f"n{n}")
        arms = {}
        for a in sorted({u["arm_label"] for u in un}):
            ua = [u for u in un if u["arm_label"] == a]
            ia = [u["instance_id"] for u in ua]
            arms[a] = {**describe(np.array([u["A_SU"] for u in ua]), inf.stream_weights(ia, B, parts), ia),
                       "loops": sum(u["loops"] for u in ua), "truncated": sum(u["truncated"] for u in ua)}
        out[n] = {"seed_string": seed_string(parts), "arms": arms}
    return out


def report(rd: dict, *, B: int = BOOTSTRAP, g1: bool = False) -> dict:
    """Everything summary.md shows: the readings on all loops, again without truncated loops when any is truncated,
    the per-set table and (``g1``) G1's aggregation."""
    units = set_units(rd["loops"])
    out = {"loops": len(rd["loops"]), "sets": len({set_key(u) for u in units}), "units": units,
           "by_n": analyse(units, B), "c2_a": c2_a_check(units, B), "without_truncated": None,
           "g1": g1_aggregation(units, B) if g1 else None}
    if any(r["truncated"] for r in rd["loops"]):
        kept = [r for r in rd["loops"] if not r["truncated"]]
        ku = set_units(kept) if kept else []
        out["without_truncated"] = {"loops_left_out": sorted(r["loop_id"] for r in rd["loops"] if r["truncated"]),
                                    "by_n": analyse(ku, B) if kept else {}, "c2_a": c2_a_check(ku, B)}
    return out


# output ---------------------------------------------------------------------------------------------------------------
def _f(v, d: int = 2, sign: bool = True) -> str:
    return ls._f(v, d, sign)


def _pm(m, se) -> str:
    return "—" if m is None else f"{m:+.2f} ± {se:.2f}" if se is not None else f"{m:+.2f}"


def _iv(ci) -> str:
    return "—" if not ci or ci[0] is None or ci[1] is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def _flag(x: dict) -> str:
    return f"{_f(x['z'], 1)}{' **flag**' if x['flag'] else ''}" if x.get("z") is not None else "—"


def _mdd(x: dict) -> str:
    d = x["design"]
    p, q = d["point"], d["pessimistic"]
    return (f"{_f(p['mdd']['z'], 2, False)} / {_f(q['mdd']['z'], 2, False)} "
            f"(t: {_f(p['mdd']['t'], 2, False)} / {_f(q['mdd']['t'], 2, False)})"
            + ("" if d["instance_term_estimated"] or p["se"] is None else " no instance term")
            + (" (no spread)" if d.get("no_spread") else ""))


def _table(by_n: dict, all_arms: bool = True) -> list[str]:
    L = ["| arm | n | V′ sets | instances | loops | mean ± SE | z | 95% interval | MDD here | SD between / within | "
         "MDD at 12 × 10: point / pessimistic (t) |",
         "|---|---:|---:|---:|---:|---|---|---|---:|---|---|"]
    for n, b in by_n.items():
        rows = list(b["arms"].items()) + ([("all arms (one value per set)", b["all_arms"])] if all_arms else [])
        for a, x in rows:
            d = x["design"]
            L.append(f"| {a} | {n} | {x['sets']} | {x['instances']} | {x['loops']} | {_pm(x['mean'], x['se'])} | "
                     f"{_flag(x)} | {_iv(x['ci95'])} | {_f(x['mdd_here'], 2, False)} | "
                     f"{_f(d['sd_between'], 2, False)} / {_f(d['sd_within'], 2, False)} | {_mdd(x)} |")
    return L


def _c2_section(c2: dict, heading: str = "## C2's A ≈ 0 per V′ set (row 38: \"treat C2's A ≈ 0 the same way\"; SU)"
                ) -> list[str]:
    if not c2:
        return []
    return ["", heading, "",
            "A_K = O_K_common − S_K of each C2 loop at its K (`loop_replay.replay_loop`, valid candidates; "
            "definition 8), one value per V′ set (instance, draw, n), with its own two-stage bootstrap per n (seed "
            "string `20261016/vprime-placebo/c2-a/n<n>`), the same flag and MDD as above. The replay's own C2 check "
            "(`replay.md`) is loop-level and pools n.", ""] + _table(c2, all_arms=False)


def _adj_table(by_n: dict) -> list[str]:
    L = ["| arm | n | mean x′ | β̂_n [95%] | unadjusted (joint draw) | adjusted ± SE | z | 95% interval | "
         "adjusted replicates left out |", "|---|---:|---:|---|---|---|---|---|---:|"]
    for n, b in by_n.items():
        if b["adjusted"] is None:
            continue
        bt = b["adjusted"]["beta"]
        for a, x in b["adjusted"]["arms"].items():
            u, ad = x["unadjusted"], x["adjusted"]
            L.append(f"| {a} | {n} | {_f(x['mean_xp'])} | {_f(bt['mean'])} {_iv(bt['ci95'])} | "
                     f"{_pm(u['mean'], u['se'])} | {_pm(ad['mean'], ad['se'])} | {_flag(ad)} | {_iv(ad['ci95'])} | "
                     f"{ad['undefined']} of {ad['B']:,} |")
    return L


def mixed_machines(by_n: dict) -> list[str]:
    """The arms (at an n) whose loops ran on more than one machine: pooled, flagged."""
    return [f"{a} at n = {n} ({', '.join(x['machines'])})" for n, b in by_n.items() for a, x in b["arms"].items()
            if len(x["machines"]) > 1]


def render(rd: dict, rep: dict, *, run_id: str, command: str, exploratory: list[str]) -> str:
    rc = rd["replay_check"]
    sk = Counter(s["why"] for s in rd["skipped"])
    trunc = sum(r["truncated"] for r in rd["loops"])
    L = [f"# The V′ placebo per V′ set: {run_id}", "",
         "Generated by `analysis/vprime_placebo.py` from the runs' raw records; do not edit by hand. PREREG §6.2; "
         "docs/prereg-freeze-list.md rows 38 and 78 (G1 decision 4)."]
    if exploratory:
        L += ["", f"**EXPLORATORY: {'; '.join(exploratory)}.**"]
    L += ["", f"- Command: `{command}`",
          f"- Git: {ls._git(ls.git_info())}.",
          f"- Loop runs: {', '.join(rd['run_ids'])}; namespaces {', '.join(rd['namespaces'])}. Loops read: "
          f"{rep['loops']} on {rep['sets']} V′ sets; started loops left out: {len(rd['skipped'])}"
          + (f" ({', '.join(f'{w}: {c}' for w, c in sk.items())})" if sk else "") + f"; truncated reads: {trunc}; "
          f"loops of the runs' configs never started: "
          + ", ".join(f"{r} {c}" for r, c in rd["not_started"].items()) + ".",
          "- The placebo O′_K = e_V′(c_0) − e_V′(c_K) at the loop's K along its real path, T on the replay's common "
          "row set, in SU (σ0 / √n). x′ = (V′_0 − T_0) / (σ0 / √n), the index-0 candidate's own V′ excess.",
          "- **The unit is the V′ set** (instance, draw, n), shared by every arm of the draw: an arm's value on a set "
          "is the mean of its loops there, and a set counts once. \"All arms\": per set the mean over the arms on it.",
          f"- Two-stage bootstrap per n (instances, then V′ sets within each drawn instance), {BOOTSTRAP:,} "
          "replicates from the stream of seed string `20261016/vprime-placebo/n<n>`: each arm resamples its own V′ "
          "sets (arms on the same sets get the same draws), \"all arms\" every set at n, and the adjusted reading "
          "the starter arms' sets (n's draw when they are every set at n, else their own). "
          "SE = SD of the replicates; percentile 95% interval.",
          "- Machines: " + ", ".join(f"{m} {c}" for m, c in sorted(Counter(str(r["machine"])
                                                                           for r in rd["loops"]).items()))
          + (f". **Arms pooling loops of several machines** (`arm_of` leaves the machine out): "
             f"{'; '.join(mixed_machines(rep['by_n']))}." if mixed_machines(rep["by_n"]) else
             "; no arm pools loops of several machines."),
          f"- **Flag: |mean / SE| > {Z_FLAG:g}**, descriptive: it triggers an oracle-side investigation, never an "
          "exclusion.",
          f"- MDD = (z_0.975 + z_0.80) × SE = {MDD_MULT:.2f} SE (two-sided 5%, 80% power). \"Here\": at the bootstrap "
          "SE. \"At 12 × 10\": SE = √(sd_b² / 12 + sd_w² / 120) from the per-set values' variance components "
          "(instances as groups, V′ sets within); point SDs / their 80% upper bounds, the t multiplier on 11 df in "
          f"brackets. The flag is stricter than the MDD's test: it catches an effect of the MDD's size about "
          f"{FLAG_POWER_AT_MDD:.0%} of the time (normal approximation). Fewer than 2 V′ sets: no SE, z, flag or MDD "
          "here.",
          "- Consistency with the committed replay (`replay_loops.jsonl`, valid candidates, the loop's K; the same "
          "computation, not an independent re-derivation): "
          + (f"{rc['compared']} loops with the same incumbent, largest |difference| of O′_K "
             f"{rc['max_abs_diff_SU']:.1e} SU" if rc["compared"] else "no loop compared")
          + (f"; of C2's A_K over {rc['c2_A_compared']} C2 loops {rc['c2_A_max_abs_diff_SU']:.1e} SU"
             if rc.get("c2_A_compared") else "")
          + (f"; **incumbent differs** for {', '.join(rc['incumbent_differs'])}" if rc["incumbent_differs"] else "")
          + (f"; not in a committed replay: {len(rc['not_in_replay'])}" if rc["not_in_replay"] else "") + ".",
          "", "## The placebo per arm and n (SU)", ""]
    L += _table(rep["by_n"])
    L += ["", "## Second reading: adjusted for the index-0 candidate's own V′ excess (SU; descriptive)", "",
          "mean(O′) − β̂_n mean(x′), β̂_n pooled within n over the starter arms (an intercept per arm), re-estimated "
          "in each replicate (`inference.adjusted_by_n`, row 79's estimator). Starter arms only (the researcher's "
          "decision of 2026-10-17): an arm whose index 0 is not the starter (C2's is its base model) is reported "
          "unadjusted only. The pooled β̂_n needs one joint draw over the starter arms' sets, so an arm on a subset of "
          "them has an unadjusted SE here that can differ from the table above. "
          "An adjusted replicate is left out (counted) when it draws none of the arm's sets or when β̂_n is undefined "
          "in it (the drawn sets' x′ do not vary). At an n with one starter arm, β̂_n is that arm's own slope, and "
          "where x′ varies little across the sets the adjustment adds noise; the unadjusted reading above is the "
          "primary one.", ""]
    L += _adj_table(rep["by_n"])
    alone = sorted({a for b in rep["by_n"].values() for a in (b["adjusted"] or {}).get("unadjusted_only", [])} |
                   {a for b in rep["by_n"].values() if b["adjusted"] is None for a in b["arms"]})
    if alone:
        L += ["", f"Reported unadjusted only (not every loop's index 0 is the starter): {', '.join(alone)}."]
    L += _c2_section(rep["c2_a"])
    wt = rep["without_truncated"]
    if wt is not None:
        L += ["", f"## Without truncated loops ({len(wt['loops_left_out'])} left out: "
                  f"{', '.join(wt['loops_left_out'])})", ""]
        L += (_table(wt["by_n"]) + [""] + _adj_table(wt["by_n"])
              + _c2_section(wt["c2_a"], "### C2's A ≈ 0 per V′ set, without truncated loops") if wt["by_n"]
              else ["No loop is left."])
    if rep["g1"] is not None:
        g = rep["g1"]
        L += ["", "## Exploratory: G1's aggregation (one value per draw, pooled over n; not row 78's estimand)", "",
              f"G1's figure was {G1_FIGURE} ({G1_LABEL}; decisions 2026-10-14 (night), item 6; the critic's "
              "uncommitted script). Here, per arm, each (instance, draw) gives the mean of the arm's per-set values "
              "over the n of that draw, and the SE is the plain SE over draws; beside it the two-stage bootstrap SE "
              f"over the arm's own draws (instances, then draws, `{g['seed_string']}`).", "",
              "| arm | draws | instances | V′ sets | n | mean ± SE (plain) | z (plain) | SE (two-stage) | "
              "95% interval (two-stage) |", "|---|---:|---:|---:|---|---|---|---:|---|"]
        for a, x in g["arms"].items():
            L.append(f"| {a} | {x['draws']} | {x['instances']} | {x['sets']} | "
                     f"{', '.join(map(str, x['n_vals']))} | {_pm(x['mean'], x['se_plain'])} | "
                     f"{_f(x['z_plain'], 1)} | {_f(x['se_boot'], 2, False)} | {_iv(x['ci95_boot'])} |")
    arms = sorted({u["arm_label"] for u in rep["units"]})
    L += ["", "## Per V′ set (O′ per arm, SU; x′ of the starter where an arm's index 0 is the starter)", "",
          "| V′ set | x′ (starter) | " + " | ".join(arms) + " |", "|---|---:|" + "---:|" * len(arms)]
    by_set: dict = defaultdict(dict)
    for u in rep["units"]:
        by_set[set_key(u)][u["arm_label"]] = u
    for k in sorted(by_set, key=lambda k: (k[3], str(k[0]), k[1], k[2])):
        xs = [u["xp_SU"] for u in by_set[k].values() if u["starter"]]
        L.append(f"| {set_label(k)} | {_f(xs[0]) if xs else '—'} | " +
                 " | ".join(_f(by_set[k][a]["Op_SU"]) if a in by_set[k] else "" for a in arms) + " |")
    if rd["skipped"]:
        L += ["", "## Loops left out", "", "| run | loop | why |", "|---|---|---|"]
        L += [f"| {s['run_id']} | {s['loop_id']} | {s['why']} |" for s in rd["skipped"]]
    L += ["", "## What this does not show", "",
          "- Whether the placebo is zero: the flag is descriptive (row 38), and with few V′ sets it has little power "
          "(the MDD columns).",
          "- Why a set's placebo is large: that is the V′ check's job, on the host with the oracle "
          "(`analysis/vprime_check.py`).",
          "- Independence across n: the V′ sets of one draw are nested (the n = 200 rows are the first 200 of the "
          "n = 20,000 set, vprime-20261014), so the readings at different n of one draw are not independent; nor "
          "are C2's A_K at different n of one draw, which share the nested V rows, overlapping shadow rows and the "
          "base model. Each n has its own bootstrap and no reading here pools n, except G1's exploratory "
          "aggregation.",
          "- The all-arms reading's MDD at 12 × 10 carries the mix of arms per set in these runs; another mix (e.g. "
          "the grid's) has other variance components.", ""]
    return LF.join(L)


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).name


def exploratory_reasons(rd: dict, flag: bool) -> list[str]:
    out = []
    if flag:
        out.append("labelled exploratory (--exploratory)")
    if len(rd["namespaces"]) > 1:
        out.append(f"namespaces {', '.join(rd['namespaces'])} pooled")
    if "pilot" in rd["namespaces"]:
        out.append("pilot-namespace loops, never confirmatory")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this analysis' run id (results/vprime-placebo/<run_id>)")
    ap.add_argument("--loops-run", action="append", required=True, help="a loop run to read (repeatable)")
    ap.add_argument("--raw-root", type=Path, default=ls.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=ls.COMMITTED_ROOT)
    ap.add_argument("--exploratory", action="store_true", help="allow pooling namespaces; labels the output")
    ap.add_argument("--g1-comparison", action="store_true", help="add G1's aggregation (exploratory)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = ls.committed("uv run python -m analysis.vprime_placebo " +
                           " ".join(argv if argv is not None else sys.argv[1:]))
    try:
        rd = read_runs(a.loops_run, raw_root=a.raw_root, committed_root=a.committed_root, exploratory=a.exploratory)
        rep = report(rd, g1=a.g1_comparison)
    except (Refused, ls.SummaryRefused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    expl = exploratory_reasons(rd, a.exploratory)
    out = a.out or OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    summary = ls.committed({"by_n": rep["by_n"], "c2_a": rep["c2_a"], "without_truncated": rep["without_truncated"],
                            "g1": rep["g1"], "units": rep["units"]})
    (out / "summary.md").write_text(render(rd, rep, run_id=a.run_id, command=command, exploratory=expl),
                                    encoding="utf-8", newline=LF)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "loops.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + LF
                                             for r in ls.committed(rd["loops"])), encoding="utf-8", newline=LF)
    loops = rd["loops"]
    meta = {"experiment": "vprime-placebo", "run_id": a.run_id, "generated_by": "analysis/vprime_placebo.py",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": ls.git_info(),
            "prereg_version": sorted({r["prereg_version"] for r in loops if r["prereg_version"]}) or None,
            "loop_runs": rd["run_ids"], "namespaces": rd["namespaces"],
            "instances": sorted({r["instance_id"] for r in loops}), "n_val": sorted({r["n_val"] for r in loops}),
            "arms": sorted({inf.arm_of(r) for r in loops}), "loops_used": len(loops), "loops_left_out": rd["skipped"],
            "loops_not_started": rd["not_started"],
            "machines": dict(sorted(Counter(str(r["machine"]) for r in loops).items())),
            "arms_pooling_machines": mixed_machines(rep["by_n"]),
            "bootstrap": {"B": BOOTSTRAP, "scheme": "two-stage (instances, then V′ sets) per n: each arm its own sets, "
                                                    "all arms every set at n, the adjusted reading the starter arms' "
                                                    "sets (n's draw when they are every set at n, else their own)",
                          "seed": ls.SEED, "seed_strings": {str(n): b["seed_string"] for n, b in rep["by_n"].items()},
                          "g1_seed_string": rep["g1"]["seed_string"] if rep["g1"] else None,
                          "c2_a_seed_strings": {str(n): b["seed_string"] for n, b in rep["c2_a"].items()}},
            "flag": f"|mean / SE| > {Z_FLAG:g} (descriptive; never an exclusion)",
            "mdd": {"multiplier": MDD_MULT, "design": {"instances": DESIGN[0], "sets_per_instance": DESIGN[1]}},
            "exploratory": bool(expl), "exploratory_reasons": expl, "g1_comparison": a.g1_comparison,
            "inputs": rd["inputs"], "raw_logs": rd["raw_logs"], "replay_check": rd["replay_check"],
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "paid_calls": 0, "containers": 0, "command": command}
    (out / "meta.json").write_text(json.dumps(ls.committed(meta), indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
