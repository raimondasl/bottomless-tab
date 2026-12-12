"""The real-data V′ placebo: Bottomless-real's V′ optimism per V′ set (PREREG §5.11, "V′ is reserved as a placebo";
decisions 2026-11-08 (evening), E2; the before-M3 amendment's entry in ``docs/drafts-m3-amendment-vprime-real.md``).

    uv run python -m analysis.vprime_real --run-id vprime-real-<date> --loops-run <run_id> [--loops-run ...]
        [--raw-root results/raw/loops] [--committed-root results/loops] [--exclude-loops FILE] [--out DIR]

The SCM placebo is ``analysis/vprime_placebo.py`` (PREREG §6.2; freeze list rows 38 and 78). It cannot read a real
loop: its candidate reader is the replay's (``loop_replay.candidates``), which needs shadow sets, and real data have
none (``harness/realdata.py``). This module adds only the real-data parts: its own reader of the two candidates the
placebo needs, the checks of the real-data row sets, the loop filter, the real design's MDD, and the seed strings. The
V′ set as the unit, one value per set, the refusals of malformed rows, the SE, flag, MDD and adjusted-reading helpers
are ``vprime_placebo``'s and ``inference``'s, unchanged.

- **What it estimates.** O′_K = e_V′(c_0) − e_V′(c_K), e_V′(c) = V′(c) − T(c), along the loop's real path at its own K
  (``rules.read_at_K`` under its spec, through ``loop_summary.read``; a truncated read is carried forward and
  counted), in SU (σ0 / √n, σ0 the starter's per-row log-loss SD on the whole test pool, as loop.json logs it). On real
  data T(c) is not an exact risk: it is c's mean log loss on the test pool's **common rows**, the decomposition's row
  set (``loop_summary.common_rows``): the whole pool for a fully scored loop, the first m rows for a prefix-scored one,
  with m = PREREG §5.11's min(pool, m_n) (``realdata.prefix_rows_for``). V′ is never used for selection, and V′ and the
  test pool are a uniformly random split of the rows left after the training rows and V (``real.draws``: one
  permutation of the deduplicated rows), so whatever the loop selected, E[O′_K] = 0 exactly. A V′ set whose mean
  differs from 0 by more than its noise says that V′ leaked into selection, or that V′ and the pool are not the
  exchangeable samples the draw makes them.
- **x′, the index-0 candidate's own V′ excess:** (V′_0 − T_0) / SU with T_0 index 0's logged T on the whole pool.
  E[x′] = 0 for the same reason.
- **Which loops.** The input is every M3 run in a real namespace that holds arm-F1 loops, reruns included, and the
  exclusion list is exactly the loops the amendment's entry 30 lists as replaced, committed before the placebo is
  read (the amendment's entry on this estimator). This module cannot tell that a run was left out, so the summary
  counts the V′ sets read per (dataset, n) against the design's 10 draws and lists every design cell with none
  (``coverage``). Real namespaces only (``realdata.is_real``): an SCM loop is refused, since the SCM placebo reads
  those. Arm ``F1`` only: the gated arms (``F1-fresh-seed``, ``F1-train-cv``) and any other arm are left out and
  listed, as every reader that takes arm F1 leaves them out (the frozen replay knows nothing of the gate; the
  before-M3 amendment's entry 32). Done loops only, as the SCM placebo reads them; the others are listed, not read
  (no sensitivity reading at their last committed K). A loop the caller lists in ``--exclude-loops``
  (``run_id/loop_id`` per line: the loops a rerun after a bug replaces, which the amendment's entry 30 leaves out of
  every analysis) is left out and listed; a listed loop that is not among the runs' loops is refused, so a typo
  cannot leave a replaced loop in. Each arm's science hashes are listed in ``meta.json``; several are not flagged.
- **The unit is the V′ set** (namespace, dataset, draw, n), as on SCM. The design has one F1 loop per set (6 datasets
  × 2 n × 10 draws, PREREG §5.11), so two loops of one arm on one set are refused (on SCM they are averaged): they
  can only be a rerun and the loop it replaces, and the replaced one must be listed. An arm is ``inference.arm_of``'s
  (arm, disclosure, K, proposer), so another proposer on F1 would be its own arm, never pooled.
- **The rows** (refused otherwise, before anything is computed):
  - ``shadow_R`` 0 (real data have no shadow sets);
  - the spec's ``prefix_rows`` is §5.11's min(pool, m_n) for the pool index 0 was scored on (its ``T_rows``), as
    ``realdata.check_specs`` requires at the start;
  - the common rows are at most the pool, and a prefix-scored loop's are fewer (a prefix-scored loop needs a stage B);
  - **a small pool**: on a dataset whose pool is at or below m_n (five of the six, 38,312-122,598 rows), m is the
    whole pool and the loop is fully scored, so T is on the whole pool; on covertype (pool 574,012) it is the first
    200,000 rows. T is then a sample mean, so each O′_K carries the pool's sampling noise besides V′'s. That noise has
    mean 0 and is part of each set's value, so the bootstrap over V′ sets carries it into the SE; nothing is
    corrected. Each loop records its common rows M and n / M, and the summary gives the largest n / M (the pool's
    share of the noise is about that in variance). A common row set below ``MIN_COMMON_ROWS`` (35,000,
    ``real.draws.MIN_TEST``, the pool's floor) is refused: an admitted draw never has one, and below it the pool's own
    noise would no longer be small beside V′'s.
- **Readings per n** (the primary readings, descriptive): per arm, the mean of its per-set values over its V′ sets,
  with a two-stage bootstrap (datasets, then V′ sets within each drawn dataset; ``inference.stream_weights``), 2,000
  replicates (``inference.BOOTSTRAP``), from the stream of seed string ``20261016/vprime-real/n<n>``. SE = the SD of
  the replicates; percentile 95% interval; fewer than 2 V′ sets, or replicates that do not vary: no SE, z, flag or
  MDD (``vprime_placebo.boot_se``). The MDD (2.80 SE) here, and at the real design, 6 datasets × 10 V′ sets per n
  (``REAL_DESIGN``; ``vprime_placebo.design_mdd``, with the t multiplier on 5 df beside it), not SCM's 12 × 10.
  Under the placebo's null every dataset is centred at 0, so the spread between datasets is 0 and resampling at both
  stages makes the SE larger than the mean's true SE, by about √((I − 1) / I + (J − 1) / J), 1.32 at 6 × 10 (a test
  checks this through the module's own draw): the flag and the MDD here are conservative there. The SE runs small
  only when an effect varies across datasets. The one-stage SE over V′ sets (``se_sets_one_stage``) is shown beside
  it, descriptive.
- **Per dataset** (descriptive: no flag, no test): per arm and n, each dataset's mean over its V′ sets and its plain
  SE (SD / √sets). A shift confined to one dataset is not caught by the flag (the first stage counts it as spread
  between datasets, so the SE grows with it); it shows here and in the per-set table.
- **The flag**: |mean / SE| > 3 (row 38), descriptive, never an exclusion and not a test. On real data there is no
  oracle, so a flag triggers a host-side investigation (the draw re-derived and checked, ``real.draws.verify_draw``;
  index 0's and the incumbent's per-row losses on V′ and on the pool compared); flagged arms stay in every reading.
- **The adjusted reading** (row 79's estimator, ``inference.adjusted_by_n``, on the starter arms only, as on SCM):
  per arm and n, mean(O′) − β̂_n mean(x′), β̂_n pooled within n over the starter arms and re-estimated in every
  replicate, on the per-n draw. Descriptive, beside the unadjusted reading, which is the primary one.
- **Pooled over n** (descriptive; H4 is read pooled over n, PREREG §5.11): per arm, one value per (namespace, dataset,
  draw) cell, the mean of its per-set values over the n the cell has (the two n of a draw share the training rows and
  nested V′ rows, so a cell is the unit, as for a statistic that combines n, PREREG §8), with a two-stage bootstrap
  (datasets, then cells) from the stream of seed string ``20261016/vprime-real/pooled``, the same SE, flag and MDD
  (at 6 × 10 cells).
- **Without truncated loops:** when any loop's read is truncated, every reading is given again without those loops
  (PLAN §4.5).
- **What it reads:** the named runs' raw records (``--raw-root``, read only: each loop's spec.json, loop.json and
  proposals.jsonl, and the ``t_ll`` member of two ``arrays.npz``, index 0's and the incumbent's) and their committed
  partition.json and meta.json. No Docker, no key, no master seed, no gate score. There is no committed replay to
  compare with (``loop_replay`` skips loops without shadow sets); the tests re-derive O′_K from the per-row arrays by a
  second route.
- **Writes** ``results/vprime-real/<run_id>/``: ``summary.md``, ``summary.json``, ``loops.jsonl`` (each loop's O′_K,
  x′, M and n / M) and ``meta.json``.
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

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import vprime_placebo as vp
from bottomless.seeds import REPO_ROOT
from harness import realdata
from real import draws as rdraws

OUT_ROOT = REPO_ROOT / "results" / "vprime-real"
BOOTSTRAP = inf.BOOTSTRAP  # 2,000: the descriptive readings' count, as the SCM placebo's
SEED_PART = "vprime-real"  # seed strings 20261016/vprime-real/n<n> and 20261016/vprime-real/pooled
POOLED_PART = "pooled"
ARM = "F1"  # the only arm read: greedy; the gated arms never (module docstring)
REAL_DESIGN = (6, 10)  # PREREG §5.11: 6 datasets x 10 draws per n
# PREREG §5.11's primary six (the spare, bank-marketing, is not in the design): the coverage's design cells
DESIGN_DATASETS = ("adult", "covertype", "electricity", "higgs", "jannis", "miniboone")
if (len(DESIGN_DATASETS) != REAL_DESIGN[0] or REAL_DESIGN[1] != realdata.REAL_MAIN_DRAWS
        or not set(DESIGN_DATASETS) <= set(realdata.INSTANCE_IDS)):
    raise ImportError(f"the design {DESIGN_DATASETS} x {REAL_DESIGN[1]} draws must be 6 pinned datasets and "
                      f"realdata's {realdata.REAL_MAIN_DRAWS} draws")
MIN_COMMON_ROWS = rdraws.MIN_TEST  # 35,000: the pool's floor (module docstring, "a small pool")
Z_FLAG, MDD_MULT = vp.Z_FLAG, vp.MDD_MULT
Refused = vp.Refused
LF = "\n"
LOOP_FIELDS = vp.LOOP_FIELDS + ("pool_rows", "M_common", "n_over_M", "full_scoring", "science_hash")


def seed_parts(n: int) -> tuple[str, str]:
    return SEED_PART, f"n{int(n)}"


def seed_string(parts) -> str:
    return "/".join([str(ls.SEED), *parts])


# one loop -------------------------------------------------------------------------------------------------------------
def _T(lg: ls.LoopLog, a: int, M: int) -> float:
    """Candidate a's mean log loss on the first M test-pool rows (its per-row ``t_ll``)."""
    try:
        t = lg.arrays(a, ("t_ll",)).get("t_ll")
    except (KeyError, ValueError, OSError) as e:
        raise Refused(f"{lg.loop_id}: a{a} has no readable arrays ({type(e).__name__}: {e})") from None
    if t is None or t.size < M:
        raise Refused(f"{lg.loop_id}: a{a} has {0 if t is None else t.size} pool rows, fewer than its {M} common rows")
    return float(np.asarray(t[:M], np.float64).mean())


def check_rows(lg: ls.LoopLog, r0: dict, min_rows: int) -> tuple[int, int]:
    """(pool, common rows M) of a real loop, refused unless they are PREREG §5.11's (module docstring, "The rows")."""
    s = lg.spec
    if int(s["shadow_R"]) != 0:
        raise Refused(f"{lg.loop_id}: shadow_R is {s['shadow_R']}; a real loop has none")
    pool = int(r0["T_rows"])
    want = realdata.prefix_rows_for(pool, lg.n)
    if int(s["prefix_rows"]) != want:
        raise Refused(f"{lg.loop_id}: prefix_rows {s['prefix_rows']} is not PREREG §5.11's min(pool {pool}, m_n) = "
                      f"{want}")
    M = ls.common_rows(s, r0)
    if M > pool or (s["full_scoring"] != "all" and M >= pool):
        raise Refused(f"{lg.loop_id}: {M} common rows do not fit its pool of {pool} rows under full_scoring "
                      f"{s['full_scoring']!r}")
    if M < min_rows:
        raise Refused(f"{lg.loop_id}: {M} common rows, below the pool's floor of {min_rows}")
    return pool, M


def loop_values(lg: ls.LoopLog, *, min_rows: int | None = None) -> tuple[dict | None, str | None]:
    """One real loop's O′_K and x′ at its own K (module docstring), or (None, why) for a loop left out. ``min_rows``:
    the common rows' floor, ``MIN_COMMON_ROWS`` unless given."""
    s, info = lg.spec, lg.info or {}
    min_rows = MIN_COMMON_ROWS if min_rows is None else int(min_rows)
    if not realdata.is_real(s["namespace"]):
        raise Refused(f"{lg.loop_id}: namespace {s['namespace']!r} is not a real one; analysis/vprime_placebo.py "
                      f"reads the SCM placebo")
    if not lg.done:
        return None, "not done"
    if s["arm"] != ARM:
        return None, f"arm {s['arm']}: only {ARM} is read (gated and other arms never)"
    by_a = {r["a"]: r for r in lg.records}
    r0 = by_a[0]
    pool, M = check_rows(lg, r0, min_rows)
    sig = info.get("sigma0_ll")
    if not sig or not math.isfinite(float(sig)) or float(sig) <= 0:
        return None, "no sigma0"
    K = int(s["K"])
    rd = ls.read(lg, K)
    if rd is None or rd["incumbent"] is None:
        return None, f"no read at K = {K}"
    inc = int(rd["incumbent"])
    if r0.get("V2_ll") is None or r0.get("T_ll") is None:
        return None, "index 0 has no V′ or T"
    if by_a[inc].get("V2_ll") is None:
        raise Refused(f"{lg.loop_id}: its incumbent at K = {K} (a{inc}) has no V′ score")
    T0 = _T(lg, 0, M)
    TK = T0 if inc == 0 else _T(lg, inc, M)
    n = lg.n
    su = float(sig) / math.sqrt(n)
    V2_0, V2_K = float(r0["V2_ll"]), float(by_a[inc]["V2_ll"])
    Op = (V2_0 - T0) - (V2_K - TK)
    p = s["proposer"]
    return {"run_id": lg.run_id, "loop_id": lg.loop_id, "experiment": s["experiment"], "namespace": s["namespace"],
            "instance_id": s["instance_id"], "draw": int(s["draw"]), "n_val": n, "arm": s["arm"],
            "disclosure": s["disclosure"], "loop_K": K, "proposer_label": p["label"], "proposer_kind": p["kind"],
            "index0_kind": r0["proposer_kind"], "full_scoring": s["full_scoring"], "machine": ls.machine_of(s),
            "prereg_version": s.get("prereg_version"), "science_hash": s.get("science_hash"),
            **{k: lg.keys[k] for k in ("experiment_key_id", "setting_id", "variant_id")},
            "sigma0": float(sig), "su": su, "K_read": rd["K_read"], "truncated": bool(rd["truncated"]),
            "incumbent": inc, "V2_0": V2_0, "T_0": float(r0["T_ll"]), "pool_rows": pool, "M_common": M,
            "n_over_M": n / M, "T0_common": T0, "TK_common": TK, "V2_K": V2_K, "Op": Op, "Op_SU": Op / su,
            "xp_SU": (V2_0 - float(r0["T_ll"])) / su, "A_SU": None}, None


def read_exclusions(path: Path | None) -> list[tuple[str, str]]:
    """``run_id/loop_id`` per line (blank lines and ``#`` comments skipped)."""
    if path is None:
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.count("/") != 1:
            raise Refused(f"exclusion {line!r} is not run_id/loop_id")
        run, loop = line.split("/")
        out.append((run.strip(), loop.strip()))
    return out


def read_runs(run_ids: list[str], *, raw_root: Path = ls.RAW_ROOT, committed_root: Path = ls.COMMITTED_ROOT,
              exclude: list[tuple[str, str]] = (), min_rows: int | None = None) -> dict:
    """Every done F1 loop's values from the real runs' raw records, the loops left out and why (module docstring)."""
    run_ids = ls.unique_runs(run_ids)
    runs = [ls.load_run(r, raw_root, committed_root) for r in run_ids]
    namespaces = ls.check_pooling(runs, exploratory=False)
    bad = [ns for ns in namespaces if not realdata.is_real(ns)]
    if bad:
        raise Refused(f"namespaces {bad} are not real ones; analysis/vprime_placebo.py reads the SCM placebo")
    excl = set(exclude)
    known = {(run.run_id, lg.loop_id) for run in runs for lg in run.loops}
    unknown = sorted(excl - known)
    if unknown:
        raise Refused(f"the exclusion list names loops that are not among the runs' started loops: {unknown}")
    rows, skipped = [], []
    for run in runs:
        for lg in run.loops:
            if (run.run_id, lg.loop_id) in excl:
                skipped.append({"run_id": run.run_id, "loop_id": lg.loop_id, "why": "on the exclusion list"})
                continue
            v, why = loop_values(lg, min_rows=min_rows)
            if v is None:
                skipped.append({"run_id": run.run_id, "loop_id": lg.loop_id, "why": why})
            else:
                rows.append(v)
    one_loop_per_set(rows)
    return {"run_ids": run_ids, "namespaces": namespaces, "loops": rows, "skipped": skipped,
            "excluded": sorted(f"{r}/{lp}" for r, lp in excl),
            "not_started": {run.run_id: len(run.not_started) for run in runs},
            "inputs": vp.committed_inputs(run_ids, committed_root),
            "raw_logs": [f"{Path(raw_root).as_posix()}/{r}/loops/" for r in run_ids]}


def one_loop_per_set(rows: list[dict]) -> None:
    """Refuse two loops of one arm on one V′ set (module docstring, "The unit")."""
    by: dict = defaultdict(list)
    for r in rows:
        by[(inf.arm_of(r), vp.set_key(r))].append(f"{r['run_id']}/{r['loop_id']}")
    two = {k: v for k, v in by.items() if len(v) > 1}
    if two:
        (arm, k), ids = next(iter(sorted(two.items(), key=lambda kv: str(kv[0]))))
        raise Refused(f"V′ set {vp.set_label(k)} has {len(ids)} loops of {arm} ({', '.join(sorted(ids))}); the "
                      f"design has one, so a rerun's replaced loop must be on the exclusion list")


# statistics -----------------------------------------------------------------------------------------------------------
def describe(v, W: np.ndarray, instances: list, design: tuple[int, int] = REAL_DESIGN) -> dict:
    """``vprime_placebo.describe`` at the real design: a mean over units with its bootstrap (``W``), SE, z, flag,
    interval, MDD here and at ``design``."""
    v = np.asarray(v, np.float64)
    point = float(v.mean())
    b = inf.Boot(point, inf._wmean(W, v), undefined="drop")
    se = vp.boot_se(b.reps, int(v.size), float(np.abs(v).max()))
    groups: dict = defaultdict(list)
    for x, i in zip(v, instances):
        groups[i].append(float(x))
    return {"sets": int(v.size), "instances": len(groups), "mean": point, **vp._z(point, se, b), "B": b.B,
            "undefined": b.n_undefined, "se_sets_one_stage": ls.mean_se(v.tolist())["se"],
            "design": vp.design_mdd(groups, design)}


def _sort_sets(keys) -> list[tuple]:
    return sorted(keys, key=lambda k: (str(k[0]), k[1], k[2], k[3]))


def analyse(units: list[dict], B: int = BOOTSTRAP) -> dict:
    """Per n: each arm's placebo over its V′ sets (two-stage bootstrap, n's seed string; an arm on every set at n uses
    n's draw, one on a subset its own from the same stream) and the adjusted reading (module docstring)."""
    if not units:
        raise Refused("no V′ set to read")
    out: dict = {}
    for n in sorted({u["n_val"] for u in units}):
        un = [u for u in units if u["n_val"] == n]
        sets = _sort_sets({vp.set_key(u) for u in un})
        col = {k: j for j, k in enumerate(sets)}
        inst = [k[1] for k in sets]
        W = inf.stream_weights(inst, B, seed_parts(n))
        arms = {}
        for a in sorted({u["arm_label"] for u in un}):
            ua = sorted((u for u in un if u["arm_label"] == a), key=lambda u: col[vp.set_key(u)])
            ia = [u["instance_id"] for u in ua]
            Wa = W if len(ua) == len(sets) else inf.stream_weights(ia, B, seed_parts(n))
            by_ds: dict = defaultdict(list)
            for u in ua:
                by_ds[u["instance_id"]].append(u["Op_SU"])
            arms[a] = {**describe([u["Op_SU"] for u in ua], Wa, ia), "covers_every_set": len(ua) == len(sets),
                       "loops": sum(u["loops"] for u in ua), "truncated": sum(u["truncated"] for u in ua),
                       "machines": sorted({m for u in ua for m in u["machines"]}),
                       "mean_xp": statistics.fmean(u["xp_SU"] for u in ua),
                       # per dataset: the mean and plain SE over its sets; descriptive, no flag, no test
                       "by_dataset": {i: ls.mean_se(by_ds[i]) for i in sorted(by_ds)}}
        out[n] = {"n_val": n, "sets": len(sets), "instances": len(set(inst)), "seed_string": seed_string(seed_parts(n)),
                  "arms": arms, "adjusted": adjusted(un, sets, W, n, arms, B)}
    return out


def adjusted(un: list[dict], sets: list[tuple], W: np.ndarray, n: int, arms: dict, B: int) -> dict | None:
    """``vprime_placebo.adjusted`` on this module's draws: the starter arms' sets resampled jointly (n's draw when they
    are every set at n, else their own from n's stream). None when no arm at n is a starter arm."""
    starter = {a for a in arms if all(u["starter"] for u in un if u["arm_label"] == a)}
    us = [u for u in un if u["arm_label"] in starter]
    if not us:
        return None
    ss = _sort_sets({vp.set_key(u) for u in us})
    col = {k: j for j, k in enumerate(ss)}
    Ws = W if ss == sets else inf.stream_weights([k[1] for k in ss], B, seed_parts(n))
    adj = inf.adjusted_by_n(us, Ws[:, [col[vp.set_key(u)] for u in us]], value="Op_SU", covariate="xp_SU")[n]
    return {"sets": len(ss), "beta": vp._boot_summary(adj["beta"], len(ss)),
            "arms": {a: {"mean_xp": g["mean_x"], "unadjusted": vp._boot_summary(g["unadjusted"], arms[a]["sets"]),
                         "adjusted": vp._boot_summary(g["adjusted"], arms[a]["sets"])} for a, g in adj["arms"].items()},
            "unadjusted_only": sorted(set(arms) - starter)}


def pooled(units: list[dict], B: int = BOOTSTRAP) -> dict:
    """Pooled over n (module docstring): per arm, one value per (namespace, dataset, draw) cell, the mean of its
    per-set values over the cell's n, with a two-stage bootstrap (datasets, then cells) from the stream of seed string
    20261016/vprime-real/pooled; arms on the same cells get the same draws."""
    parts = (SEED_PART, POOLED_PART)
    out = {"seed_string": seed_string(parts), "arms": {}}
    for a in sorted({u["arm_label"] for u in units}):
        by: dict = defaultdict(list)
        for u in units:
            if u["arm_label"] == a:
                by[(str(u["namespace"]), u["instance_id"], u["draw"])].append(u)
        ks = sorted(by)
        inst = [k[1] for k in ks]
        ns_all = sorted({u["n_val"] for k in ks for u in by[k]})
        out["arms"][a] = {**describe([statistics.fmean(u["Op_SU"] for u in by[k]) for k in ks],
                                     inf.stream_weights(inst, B, parts), inst),
                          "cells": len(ks), "n_vals": ns_all,
                          "cells_with_every_n": sum({u["n_val"] for u in by[k]} == set(ns_all) for k in ks),
                          "loops": sum(u["loops"] for k in ks for u in by[k])}
    return out


def coverage(units: list[dict]) -> dict:
    """Per arm: the V′ sets read per (dataset, n) against the design's 10 draws, the design cells (dataset, draw, n)
    with no set read, and the sets outside the design (PREREG §5.11: ``DESIGN_DATASETS``, draws 0-9, n in
    ``realdata.VAL_SIZES``; module docstring, "Which loops")."""
    D, ns = REAL_DESIGN[1], tuple(int(n) for n in realdata.VAL_SIZES)
    design = {(i, d, n) for i in DESIGN_DATASETS for d in range(D) for n in ns}
    out = {}
    for a in sorted({u["arm_label"] for u in units}):
        have = {(u["instance_id"], int(u["draw"]), int(u["n_val"])) for u in units if u["arm_label"] == a}
        out[a] = {"of": D,
                  "sets": [{"instance_id": i, "n_val": n, "sets": sum((i, d, n) in have for d in range(D))}
                           for i in DESIGN_DATASETS for n in ns],
                  "missing": [f"{i} d{d} n{n}" for n in ns for i in DESIGN_DATASETS for d in range(D)
                              if (i, d, n) not in have],
                  "outside_design": [f"{i} d{d} n{n}"
                                     for i, d, n in sorted(have - design, key=lambda c: (c[2], c[0], c[1]))]}
    return out


def report(rd: dict, *, B: int = BOOTSTRAP) -> dict:
    """Every reading on all loops, and again without truncated loops when any read is truncated."""
    units = vp.set_units(rd["loops"])
    out = {"loops": len(rd["loops"]), "sets": len({vp.set_key(u) for u in units}), "units": units,
           "coverage": coverage(units),
           "by_n": analyse(units, B), "pooled": pooled(units, B), "without_truncated": None,
           "n_over_M_max": max(r["n_over_M"] for r in rd["loops"]) if rd["loops"] else None}
    if any(r["truncated"] for r in rd["loops"]):
        kept = [r for r in rd["loops"] if not r["truncated"]]
        ku = vp.set_units(kept) if kept else []
        out["without_truncated"] = {"loops_left_out": sorted(r["loop_id"] for r in rd["loops"] if r["truncated"]),
                                    "by_n": analyse(ku, B) if kept else {}, "pooled": pooled(ku, B) if kept else None}
    return out


# output ---------------------------------------------------------------------------------------------------------------
def _f(v, d: int = 2, sign: bool = True) -> str:
    return ls._f(v, d, sign)


def _mdd(x: dict) -> str:
    d = x["design"]
    p, q = d["point"], d["pessimistic"]
    return (f"{_f(p['mdd']['z'], 2, False)} / {_f(q['mdd']['z'], 2, False)} "
            f"(t: {_f(p['mdd']['t'], 2, False)} / {_f(q['mdd']['t'], 2, False)})"
            + ("" if d["instance_term_estimated"] or p["se"] is None else " no dataset term")
            + (" (no spread)" if d.get("no_spread") else ""))


def _row(label: str, n, x: dict, units: str) -> str:
    d = x["design"]
    return (f"| {label} | {n} | {x[units]} | {x['instances']} | {x['loops']} | {vp._pm(x['mean'], x['se'])} | "
            f"{vp._flag(x)} | {vp._iv(x['ci95'])} | {_f(x['mdd_here'], 2, False)} | "
            f"{_f(x['se_sets_one_stage'], 2, False)} | "
            f"{_f(d['sd_between'], 2, False)} / {_f(d['sd_within'], 2, False)} | {_mdd(x)} |")


def _tables(by_n: dict, pool: dict | None) -> list[str]:
    head = ("| arm | n | {u} | datasets | loops | mean ± SE | z | 95% interval | MDD here | one-stage SE | "
            "SD between / within | MDD at 6 × 10: point / pessimistic (t) |")
    rule = "|---|---:|---:|---:|---:|---|---|---|---:|---:|---|---|"
    L = ["## The placebo per arm and n (SU; the primary readings, descriptive)", "",
         "SE, z, flag, interval and MDD here are the two-stage bootstrap's. Under the null (every dataset at 0) that "
         "SE is larger than the true SE (about 1.32 times at 6 × 10), so the flag is conservative there; the one-stage "
         "SE over the units, beside it, is descriptive.", "", head.format(u="V′ sets"), rule]
    for n, b in by_n.items():
        L += [_row(a, n, x, "sets") for a, x in b["arms"].items()]
    L += ["", "## Per dataset (SU; descriptive: no flag, no test)", "",
          "Each dataset's mean over its V′ sets, ± its plain SE (SD / √sets). A shift confined to one dataset shows "
          "here, not in the flag.", "", "| arm | n | dataset | V′ sets | mean ± SE |", "|---|---:|---|---:|---|"]
    for n, b in by_n.items():
        for a, x in b["arms"].items():
            L += [f"| {a} | {n} | {i} | {m['n']} | {vp._pm(m['mean'], m['se'])} |"
                  for i, m in x["by_dataset"].items()]
    L += ["", "## Second reading: adjusted for the index-0 candidate's own V′ excess (SU; descriptive)", "",
          "mean(O′) − β̂_n mean(x′), β̂_n pooled within n over the starter arms (an intercept per arm), "
          "re-estimated in each replicate (`inference.adjusted_by_n`, row 79's estimator), on n's draw. The "
          "unadjusted reading above is the primary one.", "",
          "| arm | n | mean x′ | β̂_n [95%] | unadjusted (joint draw) | adjusted ± SE | z | 95% interval | "
          "adjusted replicates left out |", "|---|---:|---:|---|---|---|---|---|---:|"]
    for n, b in by_n.items():
        if b["adjusted"] is None:
            continue
        bt = b["adjusted"]["beta"]
        for a, x in b["adjusted"]["arms"].items():
            u, ad = x["unadjusted"], x["adjusted"]
            L.append(f"| {a} | {n} | {_f(x['mean_xp'])} | {_f(bt['mean'])} {vp._iv(bt['ci95'])} | "
                     f"{vp._pm(u['mean'], u['se'])} | {vp._pm(ad['mean'], ad['se'])} | {vp._flag(ad)} | "
                     f"{vp._iv(ad['ci95'])} | {ad['undefined']} of {ad['B']:,} |")
    alone = sorted({a for b in by_n.values() for a in ((b["adjusted"] or {}).get("unadjusted_only") or [])} |
                   {a for b in by_n.values() if b["adjusted"] is None for a in b["arms"]})
    if alone:
        L += ["", f"Reported unadjusted only (not every loop's index 0 is the starter): {', '.join(alone)}."]
    if pool is not None:
        L += ["", "## Pooled over n (SU; descriptive)", "",
              f"One value per (dataset, draw) cell, the mean of its per-set values over the cell's n; two-stage "
              f"bootstrap (datasets, then cells), `{pool['seed_string']}`.", "",
              head.format(u="cells"), rule]
        L += [_row(a, ", ".join(map(str, x["n_vals"])), x, "cells") for a, x in pool["arms"].items()]
        L += ["", "Cells with every n: " + "; ".join(f"{a} {x['cells_with_every_n']} of {x['cells']}"
                                                    for a, x in pool["arms"].items()) + "."]
    return L


def _coverage(cov: dict) -> list[str]:
    ns = tuple(int(n) for n in realdata.VAL_SIZES)
    L = [f"## Coverage of the design (V′ sets read of {REAL_DESIGN[1]} per dataset and n)", "",
         "| arm | dataset | " + " | ".join(f"n = {n:,}" for n in ns) + " |", "|---|---|" + "---:|" * len(ns)]
    for a, c in cov.items():
        got = {(s["instance_id"], s["n_val"]): s["sets"] for s in c["sets"]}
        L += [f"| {a} | {i} | " + " | ".join(f"{got[(i, n)]} of {c['of']}" for n in ns) + " |"
              for i in DESIGN_DATASETS]
    L.append("")
    for a, c in cov.items():
        k = len(c["missing"])
        L.append(f"- {a}: " + (f"**{k} design cell{'' if k == 1 else 's'} missing**: {', '.join(c['missing'])}."
                               if k else "no design cell is missing."))
        if c["outside_design"]:
            L.append(f"- {a}: V′ sets outside the design ({len(c['outside_design'])}): "
                     f"{', '.join(c['outside_design'])}.")
    return L


def render(rd: dict, rep: dict, *, run_id: str, command: str) -> str:
    sk = Counter(s["why"] for s in rd["skipped"])
    trunc = sum(r["truncated"] for r in rd["loops"])
    L = [f"# The real-data V′ placebo per V′ set: {run_id}", "",
         "Generated by `analysis/vprime_real.py` from the runs' raw records; do not edit by hand. PREREG §5.11 "
         "(\"V′ is reserved as a placebo\"); decisions 2026-11-08 (evening), E2; the before-M3 amendment's entry on "
         "this estimator.", "",
         f"- Command: `{command}`",
         f"- Git: {ls._git(ls.git_info())}.",
         f"- Loop runs: {', '.join(rd['run_ids'])}; namespaces {', '.join(rd['namespaces'])}. Loops read (arm "
         f"{ARM} only): {rep['loops']} on {rep['sets']} V′ sets; started loops left out: {len(rd['skipped'])}"
         + (f" ({', '.join(f'{w}: {c}' for w, c in sk.items())})" if sk else "") + f"; truncated reads: {trunc}; "
         "loops of the runs' configs never started: "
         + ", ".join(f"{r} {c}" for r, c in rd["not_started"].items()) + ".",
         "- The placebo O′_K = e_V′(c_0) − e_V′(c_K) at the loop's K along its real path, e_V′(c) = V′(c) − T(c), with "
         "T(c) c's mean log loss on the test pool's common rows (the whole pool for a fully scored loop, the first "
         "min(pool, m_n) for a prefix-scored one), in SU (σ0 / √n). x′ = (V′_0 − T_0) / SU, T_0 on the whole pool. "
         "V′ and the pool are a random split of the rows left after training and V, so E[O′_K] = E[x′] = 0.",
         f"- T is a sample mean on real data: each O′_K carries the pool's noise, kept in the bootstrap. Largest n / M "
         f"(common rows): {_f(rep['n_over_M_max'], 4, False)}.",
         "- **The unit is the V′ set** (dataset, draw, n), one F1 loop per set. Two-stage bootstrap per n (datasets, "
         f"then V′ sets), {BOOTSTRAP:,} replicates from the stream of seed string `20261016/vprime-real/n<n>`; SE = SD "
         "of the replicates; percentile 95% interval.",
         "- Machines: " + ", ".join(f"{m} {c}" for m, c in sorted(Counter(str(r["machine"])
                                                                          for r in rd["loops"]).items()))
         + (f". **Arms pooling loops of several machines**: {'; '.join(vp.mixed_machines(rep['by_n']))}."
            if vp.mixed_machines(rep["by_n"]) else "; no arm pools loops of several machines."),
         f"- **Flag: |mean / SE| > {Z_FLAG:g}**, descriptive: it triggers a host-side investigation, never an "
         "exclusion.",
         f"- MDD = {MDD_MULT:.2f} SE (two-sided 5%, 80% power), here and at 6 × 10 (SE = √(sd_b² / 6 + sd_w² / 60) "
         "from the values' variance components, datasets as groups; point SDs / their 80% upper bounds; the t "
         "multiplier on 5 df in brackets). Fewer than 2 units: no SE, z, flag or MDD."]
    if rd["excluded"]:
        L.append(f"- Left out by the caller's exclusion list: {', '.join(rd['excluded'])}.")
    L.append("- **The input** is every M3 run in namespace real holding arm-F1 loops, reruns included, and the "
             "exclusion list is exactly the loops the amendment's entry 30 lists as replaced. This module cannot tell "
             "that a run was left out: the coverage below is the check.")
    L += [""] + _coverage(rep["coverage"]) + [""] + _tables(rep["by_n"], rep["pooled"])
    wt = rep["without_truncated"]
    if wt is not None:
        L += ["", f"## Without truncated loops ({len(wt['loops_left_out'])} left out: "
                  f"{', '.join(wt['loops_left_out'])})", ""]
        L += _tables(wt["by_n"], wt["pooled"]) if wt["by_n"] else ["No loop is left."]
    L += ["", "## Per V′ set (SU)", "",
          "| V′ set | arm | x′ | O′_K | full_scoring | common rows M | n / M | truncated |",
          "|---|---|---:|---:|---|---:|---:|---|"]
    for r in sorted(rd["loops"], key=lambda r: (r["n_val"], r["instance_id"], r["draw"], inf.arm_of(r))):
        L.append(f"| {vp.set_label(vp.set_key(r))} | {inf.arm_of(r)} | {_f(r['xp_SU'])} | {_f(r['Op_SU'])} | "
                 f"{r['full_scoring']} | {r['M_common']:,} | {_f(r['n_over_M'], 4, False)} | "
                 f"{'yes' if r['truncated'] else ''} |")
    if rd["skipped"]:
        L += ["", "## Loops left out", "", "| run | loop | why |", "|---|---|---|"]
        L += [f"| {s['run_id']} | {s['loop_id']} | {s['why']} |" for s in rd["skipped"]]
    L += ["", "## What this does not show", "",
          "- Whether the placebo is zero: the flag is descriptive, not a test. Under the placebo's null every dataset "
          "is centred at 0, and there the two-stage SE is larger than the mean's true SE (by about "
          "√((I − 1) / I + (J − 1) / J), 1.32 at 6 datasets × 10 sets), so the flag and the MDD here are "
          "conservative. The interval runs narrow only when an effect varies across datasets, of which there are 6.",
          "- A shift confined to one dataset: the bootstrap's first stage counts it as spread between datasets, so the "
          "SE grows with it and the flag does not catch it. It shows only in the per-dataset and per-set tables.",
          "- Why a set's placebo is large: that is the host-side investigation's job.",
          "- The gated arms' placebo: they are never read here.",
          "- Loops that are not done: they are listed under \"Loops left out\" but not read, with no sensitivity "
          "reading at their last committed K (PREREG §9.5). An arm whose loops ran under several science hashes is "
          "not flagged here; meta.json lists each arm's science hashes.",
          "- A run left out of the input: the module reads only the runs it is given; the coverage table shows the "
          "design cells with no V′ set read.",
          "- Independence across n: the n = 200 V′ rows are the first 200 of the n = 2,000 set of the same draw, with "
          "the same training rows and pool, so the per-n readings are not independent; the pooled reading takes the "
          "(dataset, draw) cell as its unit for that reason.",
          "- T as a truth: on real data T is the pool's sample mean, not an exact risk, so O′_K is centred at 0 by the "
          "random split, not by an oracle.", ""]
    return LF.join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this analysis' run id (results/vprime-real/<run_id>)")
    ap.add_argument("--loops-run", action="append", required=True, help="a real loop run to read (repeatable)")
    ap.add_argument("--raw-root", type=Path, default=ls.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=ls.COMMITTED_ROOT)
    ap.add_argument("--exclude-loops", type=Path, default=None, help="run_id/loop_id per line: loops left out")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = ls.committed("uv run python -m analysis.vprime_real " +
                           " ".join(argv if argv is not None else sys.argv[1:]))
    try:
        rd = read_runs(a.loops_run, raw_root=a.raw_root, committed_root=a.committed_root,
                       exclude=read_exclusions(a.exclude_loops))
        rep = report(rd)
    except (Refused, ls.SummaryRefused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    out = a.out or OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    summary = ls.committed({"coverage": rep["coverage"], "by_n": rep["by_n"], "pooled": rep["pooled"],
                            "without_truncated": rep["without_truncated"], "n_over_M_max": rep["n_over_M_max"],
                            "units": rep["units"]})
    (out / "summary.md").write_text(render(rd, rep, run_id=a.run_id, command=command), encoding="utf-8", newline=LF)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "loops.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + LF
                                             for r in ls.committed(rd["loops"])), encoding="utf-8", newline=LF)
    loops = rd["loops"]
    excl = None if a.exclude_loops is None else {
        "path": vp._rel(a.exclude_loops), "sha256": hashlib.sha256(Path(a.exclude_loops).read_bytes()).hexdigest()}
    meta = {"experiment": "vprime-real", "run_id": a.run_id, "generated_by": "analysis/vprime_real.py",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": ls.git_info(),
            "prereg_version": sorted({r["prereg_version"] for r in loops if r["prereg_version"]}) or None,
            "loop_runs": rd["run_ids"], "namespaces": rd["namespaces"], "arm": ARM,
            "instances": sorted({r["instance_id"] for r in loops}), "n_val": sorted({r["n_val"] for r in loops}),
            "arms": sorted({inf.arm_of(r) for r in loops}), "loops_used": len(loops), "loops_left_out": rd["skipped"],
            "science_hashes": {a: sorted({str(r["science_hash"]) for r in loops if inf.arm_of(r) == a})
                               for a in sorted({inf.arm_of(r) for r in loops})},
            "design_cells_missing": {a: len(c["missing"]) for a, c in rep["coverage"].items()},
            "exclusion_list": excl, "loops_not_started": rd["not_started"],
            "machines": dict(sorted(Counter(str(r["machine"]) for r in loops).items())),
            "arms_pooling_machines": vp.mixed_machines(rep["by_n"]),
            "bootstrap": {"B": BOOTSTRAP, "scheme": "two-stage per n (datasets, then V′ sets; each arm its own sets) "
                                                    "and pooled over n (datasets, then (dataset, draw) cells)",
                          "seed": ls.SEED, "seed_strings": {str(n): b["seed_string"] for n, b in rep["by_n"].items()},
                          "pooled_seed_string": rep["pooled"]["seed_string"]},
            "flag": f"|mean / SE| > {Z_FLAG:g} (descriptive; never an exclusion)",
            "mdd": {"multiplier": MDD_MULT, "design": {"datasets": REAL_DESIGN[0], "sets_per_dataset": REAL_DESIGN[1]}},
            "min_common_rows": MIN_COMMON_ROWS, "n_over_M_max": rep["n_over_M_max"],
            "inputs": rd["inputs"], "raw_logs": rd["raw_logs"],
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "paid_calls": 0, "containers": 0, "command": command}
    (out / "meta.json").write_text(json.dumps(ls.committed(meta), indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
