"""The `sonnet` group's second program (sheet ``docs/rederive/sonnet.md``), written blind to the original.

It re-derives the exploratory Sonnet 5.5 arm's numbers on the cells that the Sonnet arm, gpt-6-luna and GLM-5.3 share:
the shared-cell selection (C99), the per-arm rows at n = 200 and 2,000 read at K = 100 (C95), the paired per-cell
differences Sonnet minus luna and Sonnet minus GLM-5.3 (C96), the logged-replay decomposition's S_K and A_K (C97) and
the operations (C98). Its inputs are the first-stage outputs only: the loop reader's views (``docs/rederive/loops.md``)
and the replay program's line files (``docs/rederive/replay.md``). It opens no raw record.

    uv run python -m analysis.rederive.sonnet --out DIR [--loops-out DIR_L] [--replay-out DIR_R] [--B 2000]
        [--try FILE] [--view-file ARM=PATH ...] [--replay-file ARM=PATH ...]

Outputs (sheet section 8): ``DIR/values.json`` (every token of section 5 in exactly one of ``values`` and
``not_computed``), the diagnostics ``cells.jsonl``, ``rows.jsonl``, ``paired.jsonl``, ``decomp.jsonl`` and
``ops.jsonl``, and ``meta.json``. A selection refusal prints one ``refused: <reason>`` line on stderr, exits with code
2 and writes nothing.

Resampling: the percentile two-stage cluster bootstrap of ``docs/g3-interface.md`` section 6 with the sheet's seed
parts (section 6.3), B replicates, one fresh generator per estimate. Single-threaded; numpy and the standard library
only; nothing is imported from ``analysis/`` outside ``analysis/rederive/`` (and nothing from another group's module).
The console shows only counts, paths and sha256s.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "sonnet"
SHEET = "docs/rederive/sonnet.md"

BASE_SEED = 20261016          # docs/g3-interface.md section 6.1
READ_K = 100                  # every token reads K = 100 (sheet 4.4)
DIAG_KS = (10, 30, 100)       # decomp.jsonl adds K = 10 and 30 (diagnostics only; no token reads them)
BOOT_KS = (10, 30, 100, 300)  # the replay reads that become boot rows (sheet 4.7 step 3)
LEVEL = 0.95
Q_LOW = (1.0 - LEVEL) / 2.0   # sheet 6.5: computed in double precision in that order
Q_HIGH = 1.0 - Q_LOW
TOKEN_NS = (200, 2000)

ROLES = ("sonnet", "luna", "glm")
OTHER_ROLES = ("luna", "glm")
DESIGN = ("namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K")  # sheet 3.4: the cell
REPLAY_FACTORS = ("instance_id", "draw", "n_val", "arm", "K")                    # sheet 3.3 / 4.7 step 1

# sheet 4.1 (official run)
OFFICIAL_ARMS = {
    "sonnet": {"view": "sonnet-joint", "replay": "sonnet-joint", "proposer_label": "sonnet-medium",
               "model_requested": "claude-sonnet-5-5"},
    "luna": {"view": "m2-f1-grid", "replay": "f1-controls", "proposer_label": "luna-flex",
             "model_requested": "gpt-6-luna"},
    "glm": {"view": "glm", "replay": "glm", "proposer_label": "glm-low", "model_requested": "zai-org/GLM-5.3"},
}
# sheet 4.2 step 4: the planned cells (the fixed instance order is the units' order)
INSTANCE_ORDER = ("pool-002", "pool-004", "pool-006", "pool-013", "pool-029", "pool-035")
OFFICIAL_PLANNED = {"namespace": "main", "arm": "F1", "disclosure": "D1", "K": 100,
                    "instances": list(INSTANCE_ORDER), "n_val": [200, 2000], "draws": [0, 1, 2, 3, 4]}
# sheet 3.5: the two Sonnet configs and their current hashes (a mismatch is recorded, not a refusal)
CONFIG_PINS = {
    "harness/configs/m4-sonnet-pilot.json": "82d4205167c18df06ae7aae9b8fb81fba0eb269d2b4c67add2e9e0907718f23d",
    "harness/configs/m4-sonnet-opt2.json": "cbbf64f4d3aa6f9e8d043f966ac71097fde1de2c7495e20b214d671127a827b8",
}
# sheet 3.5: the original's inputs, for the record only (never opened)
ORIGINAL_INPUTS = {
    ("view", "sonnet"): ("results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/loops.jsonl",
                         "6b2fe86eb84b5bddbf0ca9cd337bd7a36572c5b87a7fe4584c9bcc987b25f501"),
    ("view", "luna"): ("results/loops/m2-f1-grid/loops.jsonl",
                       "11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a"),
    ("view", "glm"): ("results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl",
                      "6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27"),
    ("replay", "sonnet"): ("results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/replay_loops.jsonl",
                           "b6d7342b8fdb651bff052682f40517fb1f37c8849b279ab85d0b4a14e78d6879"),
    ("replay", "luna"): ("results/m4-decomp/m4-decomp-20261129/f1-controls/replay_loops.jsonl",
                         "f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636"),
    ("replay", "glm"): ("results/m4-decomp/m4-decomp-20261129/glm/replay_loops.jsonl",
                        "dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193"),
}
ORIGINAL_RECORD = {
    "filter_paired_decomp_git_commit": "820308dbfaf0c66ddba7238399c9fc917aefbd65",
    "estimands_git_commit": "19900adbc0a6622390da3406fbd1dbd2feee8592",
    "prereg_sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    "numpy": "2.5.3",
    "m4_decomposition_sha256": "fe579c6d9bbfe08fb26bd2fae89ced589c81201e90e60b150c55905c265741ac",
}
# sheet 4.3: the mixed-settings fields, in this order
MIXED_FIELDS = ("machine_time_factor", "accept_predict_headroom", "science_hash", "template_version",
                "prereg_version", "setting_id", "history_window", "accept_precision", "feedback_digits", "counting",
                "truncated_K_rule", "max_attempts", "full_scoring", "prefix_rows", "shadow_R", "eval_mode",
                "max_tokens", "card_hash", "image_id", "limits", "host_packages")

# per-arm and paired value names; the paired stream's per-loop field (sheet 6.3)
VALUE_NAMES = ("E1_SU", "E2_SU", "vgain_SU", "E4_fpr", "E3_host")
PAIR_FIELD = {"E1_SU": "O_SU", "E2_SU": "tgain_SU", "vgain_SU": "vgain_SU", "E4_fpr": "E4_fpr",
              "E3_host": "E3_host"}
TOKEN_Q = {"e1": "E1_SU", "e2": "E2_SU", "e3": "E3_host", "e4": "E4_fpr", "vg": "vgain_SU"}
DECOMP_Q = {"a": "A_K_SU", "s": "S_K_SU"}
OPS_FIELDS = ("attempts", "cost_nall", "cut", "fail_nall", "failed", "replies", "total")

OUTPUT_FILES = ("values.json", "cells.jsonl", "rows.jsonl", "paired.jsonl", "decomp.jsonl", "ops.jsonl",
                "meta.json")


class Refusal(Exception):
    """A selection refusal: stops the run, exit code 2, nothing written."""


class DecompRefusal(Exception):
    """A decomposition refusal: every C97 token is not computed, the rest of the run goes on."""


# --------------------------------------------------------------------------------------------------------------------
# small helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def finite_or_none(x):
    if x is None or not is_num(x):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def canon(value) -> str:
    """Sheet 4.3: the canonical JSON text (sorted keys, compact separators, ASCII escaping)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def clean(obj):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def read_jsonl(path: Path, name: str) -> tuple[list[dict], bytes]:
    data = path.read_bytes()
    out = []
    for i, raw in enumerate(data.split(b"\n"), start=1):
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            raise Refusal(f"{name}: line {i} is not JSON")
        if not isinstance(obj, dict):
            raise Refusal(f"{name}: line {i} is not a JSON object")
        out.append(obj)
    return out, data


# --------------------------------------------------------------------------------------------------------------------
# the token map (sheet section 5; hard-coded)


def build_tokens() -> list[tuple[str, tuple]]:
    toks: list[tuple[str, tuple]] = []
    for role in ("glm", "luna", "sonnet"):
        for q, vname in TOKEN_Q.items():
            for n in TOKEN_NS:
                base = f"C95.{role}_{q}_n{n}"
                toks.append((base, ("arm", role, vname, n, "pt")))
                toks.append((base + "_hi", ("arm", role, vname, n, "hi")))
                toks.append((base + "_lo", ("arm", role, vname, n, "lo")))
    toks.append(("C95.loops_n200", ("arm_loops", "sonnet", 200)))
    toks.append(("C96.cells_n200", ("paired_cells", "luna", 200)))
    for x in ("glm", "luna"):
        for q, vname in TOKEN_Q.items():
            for n in TOKEN_NS:
                base = f"C96.s_{x}_{q}_n{n}"
                toks.append((base, ("paired", x, vname, n, "pt")))
                toks.append((base + "_hi", ("paired", x, vname, n, "hi")))
                toks.append((base + "_lo", ("paired", x, vname, n, "lo")))
    toks.append(("C99.cells_balanced", ("sel", "balanced_cells")))
    toks.append(("C99.luna_mixed_cells", ("sel", "mixed_luna")))
    toks.append(("C99.units_complete", ("sel", "complete_units")))
    toks.append(("C99.units_planned", ("sel", "planned_units")))
    for role in ("glm", "luna", "sonnet"):
        for q, qname in DECOMP_Q.items():
            for n in TOKEN_NS:
                base = f"C97.{role}_{q}_n{n}"
                toks.append((base, ("decomp", role, qname, n, "pt")))
                toks.append((base + "_hi", ("decomp", role, qname, n, "hi")))
                toks.append((base + "_lo", ("decomp", role, qname, n, "lo")))
    for role in ("glm", "luna", "sonnet"):
        for f in OPS_FIELDS:
            toks.append((f"C98.{role}_{f}", ("ops", role, f)))
    ids = [t for t, _ in toks]
    assert len(ids) == 213 and len(set(ids)) == 213, "token map"
    return toks


# --------------------------------------------------------------------------------------------------------------------
# resampling (docs/g3-interface.md section 6; sheet section 6)


def seed_string(parts) -> str:
    return "/".join([str(BASE_SEED)] + [str(p) for p in parts])


def generator(parts) -> np.random.Generator:
    ints = [BASE_SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(ints))


def multiplicities(labels: list, B: int, gen: np.random.Generator) -> np.ndarray:
    """Sheet 6.2: the (B, U) two-stage multiplicity matrix; groups in order of the label's first appearance."""
    index: dict = {}
    groups: list[list[int]] = []
    for u, lab in enumerate(labels):
        if lab not in index:
            index[lab] = len(groups)
            groups.append([])
        groups[index[lab]].append(u)
    members = [np.asarray(g, dtype=np.intp) for g in groups]
    n_groups = len(members)
    U = len(labels)
    W = np.zeros((B, U), dtype=np.int64)
    if U == 0:
        return W
    for b in range(B):
        drawn = (0,) if n_groups == 1 else gen.integers(0, n_groups, n_groups)
        row = W[b]
        for g in drawn:
            m = members[int(g)]
            s = m.size
            pos = gen.integers(0, s, s)
            np.add.at(row, m[pos], 1)
    return W


def quantile(values: np.ndarray, q: float) -> float | None:
    """Sheet 6.5: numpy's default (linear) quantile; with an infinite neighbour, that neighbour."""
    a = np.sort(np.asarray(values, dtype=np.float64))
    N = a.size
    if N == 0:
        return None
    if np.all(np.isfinite(a)):
        return float(np.quantile(a, q))
    virtual = N * q + (1 + q * (1 - 1 - 1)) - 1  # numpy's virtual index for the linear method
    if virtual >= N - 1:
        i = j = N - 1
    elif virtual < 0:
        i = j = 0
    else:
        i = int(math.floor(virtual))
        j = i + 1
    gamma = virtual - math.floor(virtual)
    lo, hi = float(a[i]), float(a[j])
    if gamma == 0 or lo == hi or i == j:
        return lo
    if not math.isfinite(lo):
        return lo
    if not math.isfinite(hi):
        return hi
    return float(np.quantile(a, q))


def interval(reps: np.ndarray, rule: str) -> tuple[float | None, float | None, int, int]:
    """Returns (low, high, undefined, defined). Rule 'against' (undefined = -inf / +inf, N = B) or 'drop'."""
    nan = np.isnan(reps)
    undefined = int(nan.sum())
    defined = int(reps.size - undefined)
    if rule == "against":
        lo = quantile(np.where(nan, -np.inf, reps), Q_LOW)
        hi = quantile(np.where(nan, np.inf, reps), Q_HIGH)
        return lo, hi, undefined, defined
    d = reps[~nan]
    if d.size == 0:
        return None, None, undefined, defined
    return quantile(d, Q_LOW), quantile(d, Q_HIGH), undefined, defined


def weighted_mean_reps(W: np.ndarray, v: np.ndarray) -> np.ndarray:
    sw = W.sum(axis=1)
    num = W.astype(np.float64) @ v
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sw > 0, num / np.where(sw > 0, sw, 1), np.nan)


def ratio_reps(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    Wf = W.astype(np.float64)
    sn = Wf @ num
    sd = Wf @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, sn / np.where(sd > 0, sd, 1.0), np.nan)


def sd_or_none(x: np.ndarray) -> float | None:
    x = x[~np.isnan(x)]
    if x.size < 2:
        return None
    return float(np.std(x, ddof=1))


def new_est(parts, B: int, count: int) -> dict:
    return {"point": None, "ci95": None, "se": None, "B": B, "undefined": None, "defined": None, "count": count,
            "seed_string": seed_string(parts), "seed_parts": [str(p) for p in parts], "interval_reason": None}


def finish_interval(est: dict, reps: np.ndarray, rule: str) -> None:
    lo, hi, und, dfn = interval(reps, rule)
    est["undefined"] = und
    est["defined"] = dfn
    if lo is None or hi is None:
        est["interval_reason"] = "no interval (no defined replicates)"
        return
    est["ci95"] = [lo, hi]
    est["se"] = sd_or_none(reps)


def est_mean(values: list[float], labels: list, parts, B: int) -> dict:
    """Per-arm or paired mean (sheet 6.4); undefined replicates: rule 'against'."""
    count = len(values)
    est = new_est(parts, B, count)
    if count == 0:
        return est
    v = np.asarray(values, dtype=np.float64)
    est["point"] = float(np.mean(v))
    if count < 2:
        est["interval_reason"] = "fewer than 2 loops"
        return est
    W = multiplicities(labels, B, generator(parts))
    finish_interval(est, weighted_mean_reps(W, v), "against")
    return est


def est_ratio(nums: list[float], dens: list[float], labels: list, parts, B: int) -> dict:
    """Per-arm ratio of sums (sheet 4.5, 6.4); undefined replicates: rule 'drop'."""
    count = len(nums)
    est = new_est(parts, B, count)
    if count == 0:
        return est
    sn = sum(nums)
    sd = sum(dens)
    if sd > 0:
        est["point"] = float(sn / sd)
    if count < 2:
        est["interval_reason"] = "fewer than 2 loops"
        return est
    if est["point"] is None:
        est["interval_reason"] = "no point"
        return est
    W = multiplicities(labels, B, generator(parts))
    reps = ratio_reps(W, np.asarray(nums, dtype=np.float64), np.asarray(dens, dtype=np.float64))
    finish_interval(est, reps, "drop")
    return est


def est_ratio_diff(na, da, nb, db, labels: list, parts, B: int) -> dict:
    """Paired difference of ratios of sums with one W for both sides (sheet 4.6, 6.4); rule 'drop'."""
    count = len(na)
    est = new_est(parts, B, count)
    if count == 0:
        return est
    Sa, Sb = sum(da), sum(db)
    est["point_a"] = float(sum(na) / Sa) if Sa > 0 else None
    est["point_b"] = float(sum(nb) / Sb) if Sb > 0 else None
    if Sa > 0 and Sb > 0:
        est["point"] = float((sum(na) / Sa) - (sum(nb) / Sb))
    if count < 2:
        est["interval_reason"] = "fewer than 2 pairs"
        return est
    if est["point"] is None:
        est["interval_reason"] = "no point"
        return est
    W = multiplicities(labels, B, generator(parts))
    ra = ratio_reps(W, np.asarray(na, dtype=np.float64), np.asarray(da, dtype=np.float64))
    rb = ratio_reps(W, np.asarray(nb, dtype=np.float64), np.asarray(db, dtype=np.float64))
    reps = np.where(np.isnan(ra) | np.isnan(rb), np.nan, ra - rb)
    finish_interval(est, reps, "drop")
    return est


def est_decomp(values: list[float], labels: list, parts, B: int) -> dict:
    """Decomposition reading (sheet 4.7 steps 5-6); undefined replicates: rule 'drop'; the SE rule."""
    count = len(values)
    est = new_est(parts, B, count)
    if count == 0:
        return est
    v = np.asarray(values, dtype=np.float64)
    est["point"] = float(np.mean(v))
    reason = "no interval (fewer than 2 units or replicates that do not vary)"
    if count < 2:
        est["interval_reason"] = reason
        return est
    W = multiplicities(labels, B, generator(parts))
    reps = weighted_mean_reps(W, v)
    nan = np.isnan(reps)
    est["undefined"] = int(nan.sum())
    est["defined"] = int(reps.size - nan.sum())
    defined = reps[~nan]
    if defined.size < 2:
        est["interval_reason"] = reason
        return est
    sd = float(np.std(defined, ddof=1))
    s = float(np.max(np.abs(v)))
    if not sd > 1e-12 * max(1.0, s):
        est["interval_reason"] = reason
        return est
    est["se"] = sd
    est["ci95"] = [quantile(defined, Q_LOW), quantile(defined, Q_HIGH)]
    return est


# --------------------------------------------------------------------------------------------------------------------
# inputs: first-stage meta checks


def find_expected_sha(meta: dict | None, rel_parts: tuple[str, ...], view_name: str | None) -> set[str]:
    """The output sha256s a first-stage meta.json records for a file (matched on the trailing path parts)."""
    found: set[str] = set()
    if not isinstance(meta, dict):
        return found
    suffix = "/".join(rel_parts)

    def match(key: str) -> bool:
        k = str(key).replace("\\", "/")
        return k == suffix or k.endswith("/" + suffix)

    outs = meta.get("outputs")
    if isinstance(outs, dict):
        for k, v in outs.items():
            if match(k):
                if isinstance(v, str):
                    found.add(v)
                elif isinstance(v, dict) and isinstance(v.get("sha256"), str):
                    found.add(v["sha256"])
    elif isinstance(outs, list):
        for item in outs:
            if isinstance(item, dict) and match(item.get("path", "")) and isinstance(item.get("sha256"), str):
                found.add(item["sha256"])
    if view_name is not None:
        vw = meta.get("views_written")
        if isinstance(vw, dict) and isinstance(vw.get(view_name), dict):
            s = vw[view_name].get("sha256")
            if isinstance(s, str):
                found.add(s)
    return found


def first_stage_meta(folder: Path) -> tuple[dict | None, dict]:
    p = folder / "meta.json"
    info = {"folder": rel(folder), "meta_path": rel(p), "meta_sha256": None, "git_commit": None,
            "meta_present": p.is_file()}
    if not p.is_file():
        return None, info
    data = p.read_bytes()
    info["meta_sha256"] = sha256_bytes(data)
    try:
        meta = json.loads(data)
    except json.JSONDecodeError:
        return None, info
    if isinstance(meta, dict):
        g = meta.get("git")
        if isinstance(g, dict) and isinstance(g.get("commit"), str):
            info["git_commit"] = g["commit"]
        elif isinstance(meta.get("git_commit"), str):
            info["git_commit"] = meta["git_commit"]
    return meta if isinstance(meta, dict) else None, info


def load_input(kind: str, role: str, name: str, path: Path, meta: dict | None, override: bool,
               rel_parts: tuple[str, ...], record: list) -> list[dict] | None:
    """Reads a view or replay file; records path, sha256, lines and the first-stage check. None when missing."""
    orig = ORIGINAL_INPUTS[(kind, role)]
    entry = {"kind": kind, "role": role, "name": name, "path": rel(path), "present": path.is_file(),
             "sha256": None, "lines": None, "check": None, "expected": None,
             "original_input": orig[0], "original_sha256": orig[1]}
    record.append(entry)
    if not path.is_file():
        entry["check"] = "missing"
        return None
    lines, data = read_jsonl(path, f"{kind} {name}")
    entry["sha256"] = sha256_bytes(data)
    entry["lines"] = len(lines)
    if override:
        entry["check"] = "override (no first-stage meta check)"
        return lines
    if meta is None:
        entry["check"] = "unlisted (first-stage meta.json missing or unreadable)"
        return lines
    expected = find_expected_sha(meta, rel_parts, name if kind == "view" else None)
    entry["expected"] = sorted(expected) if expected else None
    if not expected:
        entry["check"] = "unlisted"
    elif entry["sha256"] in expected:
        entry["check"] = "match"
    else:
        entry["check"] = "mismatch"
    return lines


# --------------------------------------------------------------------------------------------------------------------
# selection (sheet 4.2, 4.3)


def cell_of(line: dict) -> tuple:
    return tuple(line.get(f) for f in DESIGN)


def build_planned(planned: dict) -> tuple[list[tuple], list[dict]]:
    """Planned cells in cell order (n, draw, instance position) and the units (n ascending, draw ascending)."""
    cells = []
    units = []
    for n in sorted(planned["n_val"]):
        for d in sorted(planned["draws"]):
            ucells = [(planned["namespace"], inst, d, n, planned["arm"], planned["disclosure"], planned["K"])
                      for inst in planned["instances"]]
            units.append({"n_val": n, "draw": d, "cells": ucells})
            cells.extend(ucells)
    return cells, units


def config_cells(config_paths: list[Path], record: list) -> set[tuple]:
    union: set[tuple] = set()
    for p in config_paths:
        key = rel(p)
        entry = {"path": key, "present": p.is_file(), "sha256": None, "pin": CONFIG_PINS.get(key), "pin_match": None}
        record.append(entry)
        if not p.is_file():
            raise Refusal(f"config {key} missing: the planned cells cannot be checked")
        data = p.read_bytes()
        entry["sha256"] = sha256_bytes(data)
        entry["pin_match"] = entry["sha256"] == entry["pin"]
        cfg = json.loads(data)
        arms = cfg.get("arms") or []
        for g in cfg.get("groups") or []:
            for inst in g.get("instances") or []:
                for n in g.get("n_val") or []:
                    for d in g.get("draws") or []:
                        for arm in arms:
                            union.add((cfg.get("namespace"), inst, d, n, arm, cfg.get("disclosure"), cfg.get("K")))
    return union


def select(arms: dict, planned: dict, view_lines: dict, is_try: bool, config_record: list) -> dict:
    sel: dict = {"per_role": {}}
    # 3.4: a key in two lines refuses the run (within a view: every line; across the arms: the arm's own lines)
    for role in ROLES:
        seen = set()
        for i, line in enumerate(view_lines[role], start=1):
            k = (line.get("run_id"), line.get("loop_id"))
            if k in seen:
                raise Refusal(f"a loop key named twice in {role}'s view (line {i})")
            seen.add(k)
    # step 1: reading
    kept: dict[str, list[dict]] = {}
    for role in ROLES:
        label = arms[role]["proposer_label"]
        model = arms[role]["model_requested"]
        lines = view_lines[role]
        mine = []
        dropped = 0
        for i, line in enumerate(lines, start=1):
            if line.get("proposer_label") != label:
                dropped += 1
                continue
            if line.get("model_requested") != model:
                raise Refusal(f"a line of {role}'s view (line {i}) has the arm's label and another model_requested")
            mine.append(line)
        kept[role] = mine
        sel["per_role"][role] = {"lines_read": len(lines), "dropped_other_label": dropped, "label_lines": len(mine)}
    allkeys: dict = {}
    for role in ROLES:
        for line in kept[role]:
            k = (line.get("run_id"), line.get("loop_id"))
            if k in allkeys and allkeys[k] != role:
                raise Refusal(f"a loop key named in both {allkeys[k]}'s and {role}'s views")
            allkeys[k] = role
    # step 2: cells
    by_cell: dict[str, dict] = {}
    for role in ROLES:
        cmap: dict = {}
        for i, line in enumerate(kept[role], start=1):
            for f in DESIGN + ("done", "machine"):
                if line.get(f) is None:
                    raise Refusal(f"a line of {role}'s view lacks {f}")
            c = cell_of(line)
            if c in cmap:
                raise Refusal(f"a cell named twice in {role}'s view")
            cmap[c] = line
        by_cell[role] = cmap
    # step 3: completed Sonnet loops
    completed = {c: line for c, line in by_cell["sonnet"].items() if line.get("done") is True}
    sel["per_role"]["sonnet"]["completed"] = len(completed)
    if not completed:
        raise Refusal("no completed Sonnet loop")
    # step 4: planned cells
    planned_cells, units = build_planned(planned)
    planned_set = set(planned_cells)
    if len(planned_set) != len(planned_cells):
        raise Refusal("the planned cells name a cell twice")
    if not is_try:
        union = config_cells([REPO_ROOT / p for p in CONFIG_PINS], config_record)
        if union != planned_set:
            raise Refusal("the planned cells differ from the two Sonnet configs' cells")
    for c in completed:
        if c not in planned_set:
            raise Refusal("a completed Sonnet loop lies outside the planned cells")
    # step 5: units
    for u in units:
        u["complete"] = all(c in completed for c in u["cells"])
        u["cells_completed"] = sum(1 for c in u["cells"] if c in completed)
    # step 6: sets
    balanced = [c for u in units if u["complete"] for c in u["cells"]]
    other = [c for u in units if not u["complete"] for c in u["cells"] if c in completed]
    # step 7: the other arms
    for c in balanced + other:
        for role in OTHER_ROLES:
            line = by_cell[role].get(c)
            if line is None or line.get("done") is not True:
                raise Refusal(f"a missing cell: {role} has no done loop in a selected cell")
        machines = {by_cell[r][c].get("machine") for r in ROLES}
        if len(machines) != 1:
            raise Refusal("mixed machines in a selected cell")
    # step 8: kept lines, in the arm's view order
    bset, oset = set(balanced), set(other)
    kept_sets = {"balanced": {}, "other": {}}
    for role in ROLES:
        kept_sets["balanced"][role] = [ln for ln in kept[role] if cell_of(ln) in bset]
        kept_sets["other"][role] = [ln for ln in kept[role] if cell_of(ln) in oset]
        sel["per_role"][role]["kept_balanced"] = len(kept_sets["balanced"][role])
        sel["per_role"][role]["kept_other"] = len(kept_sets["other"][role])
    # 4.3: mixed settings
    cells_out = []
    mixed_counts = {r: 0 for r in OTHER_ROLES}
    mixed_field_counts = {r: {} for r in OTHER_ROLES}
    for set_name, cells in (("balanced", balanced), ("other", other)):
        for c in cells:
            s_line = by_cell["sonnet"][c]
            mixed = {}
            for role in OTHER_ROLES:
                x_line = by_cell[role][c]
                diff = [f for f in MIXED_FIELDS if canon(s_line.get(f)) != canon(x_line.get(f))]
                mixed[role] = diff
                if diff:
                    mixed_counts[role] += 1
                for f in diff:
                    mixed_field_counts[role][f] = mixed_field_counts[role].get(f, 0) + 1
            cells_out.append({
                "set": set_name,
                **{f: v for f, v in zip(DESIGN, c)},
                "loops": {r: [by_cell[r][c].get("run_id"), by_cell[r][c].get("loop_id")] for r in ROLES},
                "machine": s_line.get("machine"),
                "mixed_settings": mixed,
            })
    sel.update({
        "planned_cells": planned_cells, "units": units, "balanced": balanced, "other": other,
        "kept": kept_sets, "label_lines": kept, "by_cell": by_cell, "cells_out": cells_out,
        "counts": {"planned_units": len(units), "complete_units": sum(1 for u in units if u["complete"]),
                   "balanced_cells": len(balanced), "other_cells": len(other),
                   "cells_with_mixed_settings": mixed_counts},
        "mixed_field_counts": mixed_field_counts,
    })
    return sel


# --------------------------------------------------------------------------------------------------------------------
# per-loop values (sheet 4.4)


def arm_key(line: dict) -> str:
    return f"{line.get('arm')}/{line.get('disclosure')}/K{line.get('K')}/{line.get('proposer_label')}"


def loop_values(line: dict, K: int) -> dict | None:
    if line.get("done") is not True:
        return None
    reads = line.get("reads")
    if not isinstance(reads, list):
        return None
    e = next((r for r in reads if isinstance(r, dict) and is_int(r.get("K")) and r.get("K") == K), None)
    if e is None or e.get("T_K") is None:
        return None
    s0 = line.get("sigma0_ll")
    if s0 is None or s0 == 0:
        return None
    for name, v in (("V_0", line.get("V_0")), ("T_0", line.get("T_0")), ("V_K", e.get("V_K")),
                    ("T_K", e.get("T_K")), ("sigma0_ll", s0), ("n_val", line.get("n_val"))):
        if not is_num(v):
            raise Refusal(f"an eligible line lacks a numeric {name}")
    counts = [e.get("n_accepted"), e.get("n_accepted_false"), e.get("n_accepted_unresolved")]
    if not all(is_int(x) for x in counts):
        raise Refusal("a read at the read point lacks the three accepted-edit counts")
    n = line["n_val"]
    su = float(s0) / math.sqrt(n)
    V0, T0 = float(line["V_0"]), float(line["T_0"])
    VK, TK = float(e["V_K"]), float(e["T_K"])
    vgain = V0 - VK
    tgain = T0 - TK
    ref = line.get("ref") if isinstance(line.get("ref"), dict) else {}
    ref_ok = ref.get("status") == "ok" and ref.get("R_ref") is not None
    den = None
    if ref_ok:
        if not is_num(ref.get("R_ref")):
            raise Refusal("an 'ok' reference pair has a non-numeric R_ref")
        den = T0 - float(ref["R_ref"])
    return {
        "run_id": line.get("run_id"), "loop_id": line.get("loop_id"), "namespace": line.get("namespace"),
        "instance_id": line.get("instance_id"), "draw": line.get("draw"), "n_val": n,
        "truncated": line.get("truncated") is True,
        "su": su, "vgain": vgain, "tgain": tgain,
        "O_SU": (vgain - tgain) / su, "tgain_SU": tgain / su, "vgain_SU": vgain / su,
        "f": counts[1], "d": counts[0] - counts[2],
        "ref_ok": ref_ok, "den": den,
        "view_E1_SU": e.get("E1_SU"), "view_E2_SU": e.get("E2_SU"),
    }


def parts_arm(kind: str, key: str, n: int, K: int, vname: str) -> list:
    return ["inference", kind, "m4-estimands", key, f"n{int(n)}", f"K{int(K)}", vname]


def parts_paired(field: str, n: int, K: int) -> list:
    return ["inference", "paired", field, 1.0, "m4-sonnet-cells", "balanced", f"n{int(n)}", f"K{int(K)}"]


def parts_decomp(label: str, n: int, K: int, q: str) -> list:
    return ["m4-decomp", label, f"n{int(n)}", f"K{int(K)}", q]


# --------------------------------------------------------------------------------------------------------------------
# per-arm rows (sheet 4.5)


def per_arm_rows(call: list[dict], K: int, B: int) -> dict:
    groups: dict = {}
    for line in call:
        lv = loop_values(line, K)
        if lv is None:
            continue
        rk = (line.get("namespace"), arm_key(line), line.get("n_val"))
        groups.setdefault(rk, []).append(lv)
    rows = {}
    for rk, loops in groups.items():
        ns, key, n = rk
        seen = set()
        for lv in loops:
            c = (lv["namespace"], lv["instance_id"], lv["draw"])
            if c in seen:
                raise Refusal("two loops of one per-arm row in one cell")
            seen.add(c)
        labels = [lv["instance_id"] for lv in loops]
        vals = {
            "E1_SU": est_mean([lv["O_SU"] for lv in loops], labels, parts_arm("mean", key, n, K, "E1_SU"), B),
            "E2_SU": est_mean([lv["tgain_SU"] for lv in loops], labels, parts_arm("mean", key, n, K, "E2_SU"), B),
            "vgain_SU": est_mean([lv["vgain_SU"] for lv in loops], labels,
                                 parts_arm("mean", key, n, K, "vgain_SU"), B),
            "E4_fpr": est_ratio([lv["f"] for lv in loops], [lv["d"] for lv in loops], labels,
                                parts_arm("ratio", key, n, K, "E4_fpr"), B),
        }
        ok = [lv for lv in loops if lv["ref_ok"]]
        zero = sum(1 for lv in ok if lv["den"] == 0)
        e3 = [lv for lv in ok if lv["den"] != 0]
        est3 = est_ratio([lv["tgain"] for lv in e3], [lv["den"] for lv in e3], [lv["instance_id"] for lv in e3],
                         parts_arm("ratio", key, n, K, "E3_host"), B)
        est3["zero_denominator"] = zero
        est3["ok_loops"] = len(ok)
        vals["E3_host"] = est3
        rows[rk + (K,)] = {
            "namespace": ns, "arm_key": key, "n_val": n, "K": K, "subset": "all", "loops": len(loops),
            "instances": len(set(labels)), "truncated_loops": sum(1 for lv in loops if lv["truncated"]),
            "values": vals, "_loops": loops,
        }
    return rows


# --------------------------------------------------------------------------------------------------------------------
# paired rows (sheet 4.6)


def paired_rows(kept_bal: dict, inst_order: list, K: int, B: int) -> dict:
    pos = {inst: i for i, inst in enumerate(inst_order)}
    n_values = sorted({ln.get("n_val") for ln in kept_bal["sonnet"]})
    out = {}
    for x in OTHER_ROLES:
        for n in n_values:
            side = {}
            for role in ("sonnet", x):
                m = {}
                for ln in kept_bal[role]:
                    if ln.get("n_val") != n:
                        continue
                    lv = loop_values(ln, K)
                    if lv is None:
                        continue
                    m[(lv["namespace"], lv["instance_id"], lv["draw"], lv["n_val"])] = lv
                side[role] = m
            a, b = side["sonnet"], side[x]
            keys = [k for k in a if k in b]
            only_a = sum(1 for k in a if k not in b)
            only_b = sum(1 for k in b if k not in a)
            keys.sort(key=lambda k: (k[3], k[2], pos.get(k[1], len(pos)), k[1]))
            if not keys:
                continue
            labels = [k[1] for k in keys]
            vals = {}
            for vname in ("E1_SU", "E2_SU", "vgain_SU"):
                fld = PAIR_FIELD[vname]
                dvals = [a[k][fld] - 1.0 * b[k][fld] for k in keys]
                est = est_mean(dvals, labels, parts_paired(fld, n, K), B)
                if est["interval_reason"] == "fewer than 2 loops":
                    est["interval_reason"] = "fewer than 2 pairs"
                est["point_a"] = float(np.mean([a[k][fld] for k in keys]))
                est["point_b"] = float(np.mean([b[k][fld] for k in keys]))
                vals[vname] = est
            vals["E4_fpr"] = est_ratio_diff([a[k]["f"] for k in keys], [a[k]["d"] for k in keys],
                                            [b[k]["f"] for k in keys], [b[k]["d"] for k in keys],
                                            labels, parts_paired("E4_fpr", n, K), B)
            no_ok = 0
            zero = 0
            e3keys = []
            for k in keys:
                if not (a[k]["ref_ok"] and b[k]["ref_ok"]):
                    no_ok += 1
                    continue
                if a[k]["den"] == 0 or b[k]["den"] == 0:
                    zero += 1
                    continue
                e3keys.append(k)
            est3 = est_ratio_diff([a[k]["tgain"] for k in e3keys], [a[k]["den"] for k in e3keys],
                                  [b[k]["tgain"] for k in e3keys], [b[k]["den"] for k in e3keys],
                                  [k[1] for k in e3keys], parts_paired("E3_host", n, K), B)
            est3["no_ok_ref"] = no_ok
            est3["zero_denominator"] = zero
            vals["E3_host"] = est3
            out[(x, n, K)] = {
                "comparison": f"sonnet-minus-{x}", "set": "balanced", "n_val": n, "K": K, "subset": "all",
                "cells": len(keys), "instances": len(set(labels)), "only_a": only_a, "only_b": only_b,
                "values": vals,
            }
    return out


# --------------------------------------------------------------------------------------------------------------------
# decomposition (sheet 4.7)


def decomposition(arms: dict, sel: dict, replay_lines: dict, planned_set: set, B: int) -> tuple[dict, dict]:
    """Returns (readings keyed (role, n, K, Q), per-role join info). Raises DecompRefusal."""
    sel_cells = sel["balanced"] + sel["other"]
    sel_factor_set = {(c[1], c[2], c[3], c[4], c[6]) for c in sel_cells}
    joins: dict = {}
    joined_by_role: dict = {}
    for role in ROLES:
        if replay_lines.get(role) is None:
            continue
        label = arms[role]["proposer_label"]
        kept_all = sel["kept"]["balanced"][role] + sel["kept"]["other"][role]
        kept_map = {(ln.get("run_id"), ln.get("loop_id")): ln for ln in kept_all}
        bal_keys = {(ln.get("run_id"), ln.get("loop_id")) for ln in sel["kept"]["balanced"][role]}
        view_map = {(ln.get("run_id"), ln.get("loop_id")): ln for ln in sel["label_lines"][role]}
        info = {"replay_lines": len(replay_lines[role]), "dropped_other_label": 0, "dropped_unjoined": 0,
                "joined": 0, "joined_balanced": 0, "not_reproducing_logged_path": 0}
        joined = {}
        seen = set()
        for rl in replay_lines[role]:
            if rl.get("proposer_label") != label:
                info["dropped_other_label"] += 1
                continue
            key = (rl.get("run_id"), rl.get("loop_id"))
            if key in seen:
                raise DecompRefusal(f"a replay line named twice in {role}'s replay")
            seen.add(key)
            if key in kept_map:
                vl = kept_map[key]
                for f in REPLAY_FACTORS:
                    if rl.get(f) != vl.get(f):
                        raise DecompRefusal(f"a joined line of {role}'s replay differs from its view line in {f}")
                reads = rl.get("reads")
                valid = reads.get("valid") if isinstance(reads, dict) else None
                if not isinstance(valid, list) or rl.get("experiment") is None \
                        or not isinstance(rl.get("truncated"), bool):
                    raise DecompRefusal(f"a joined line of {role}'s replay lacks reads.valid, experiment or "
                                        f"a boolean truncated")
                for e in valid:
                    if not isinstance(e, dict) or not is_int(e.get("K")) or not isinstance(e.get("truncated"), bool) \
                            or "incumbent" not in e:
                        raise DecompRefusal(f"a reads.valid entry of {role}'s replay lacks K, truncated or "
                                            f"incumbent")
                joined[key] = (rl, vl)
                info["joined"] += 1
                if key in bal_keys:
                    info["joined_balanced"] += 1
                if rl.get("real_path_reproduced") is not True:
                    info["not_reproducing_logged_path"] += 1
                continue
            if role == "sonnet":
                vl = view_map.get(key)
                if vl is None:
                    raise DecompRefusal("a Sonnet replay line whose loop is not among Sonnet's view lines")
                c = (vl.get("namespace"), rl.get("instance_id"), rl.get("draw"), rl.get("n_val"), rl.get("arm"),
                     vl.get("disclosure"), rl.get("K"))
                if c not in planned_set:
                    raise DecompRefusal("a Sonnet replay line outside the planned cells")
                info["dropped_unjoined"] += 1
                continue
            if key not in view_map and tuple(rl.get(f) for f in REPLAY_FACTORS) in sel_factor_set:
                raise DecompRefusal(f"a cell named twice in {role}'s replay")
            info["dropped_unjoined"] += 1
        for key in kept_map:
            if key not in joined:
                raise DecompRefusal(f"a missing cell in {role}'s replay")
        labels = {f"{rl.get('arm')}/{rl.get('experiment')}/K{rl.get('K')}/{rl.get('proposer_label')}"
                  for rl, _ in joined.values()}
        if len(labels) > 1:
            raise DecompRefusal(f"{role}'s joined replay lines carry more than one arm label")
        info["arm_label"] = next(iter(labels)) if labels else None
        joins[role] = info
        joined_by_role[role] = (joined, bal_keys)
    readings: dict = {}
    for role, (joined, bal_keys) in joined_by_role.items():
        label = joins[role]["arm_label"]
        rows = []
        for key, (rl, vl) in joined.items():
            if key not in bal_keys:
                continue
            for e in rl["reads"]["valid"]:
                if e.get("incumbent") is None or e.get("K") not in BOOT_KS:
                    continue
                rows.append({
                    "namespace": vl.get("namespace"), "instance_id": rl.get("instance_id"), "draw": rl.get("draw"),
                    "n_val": rl.get("n_val"), "run_id": rl.get("run_id"), "loop_id": rl.get("loop_id"),
                    "K": e.get("K"), "A_K_SU": finite_or_none(e.get("A_K_SU")),
                    "S_K_SU": finite_or_none(e.get("S_K_SU")),
                })
        rows.sort(key=lambda r: (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"]),
                                 str(r["run_id"]), str(r["loop_id"])))
        joins[role]["boot_rows"] = len(rows)
        n_values = sorted({r["n_val"] for r in rows})
        for n in n_values:
            for K in DIAG_KS:
                base = [r for r in rows if r["K"] == K and r["n_val"] == n]
                for q in ("A_K_SU", "S_K_SU"):
                    rr = [r for r in base if r[q] is not None]
                    if not rr:
                        continue
                    est = est_decomp([r[q] for r in rr], [r["instance_id"] for r in rr],
                                     parts_decomp(label, n, K, q), B)
                    est["rows"] = len(rr)
                    est["loops"] = len(base)
                    est["instances"] = len({r["instance_id"] for r in rr})
                    readings[(role, n, K, q)] = est
    return readings, joins


# --------------------------------------------------------------------------------------------------------------------
# operations (sheet 4.8)


def get_field(line: dict, path: tuple[str, ...]):
    obj = line
    for p in path[:-1]:
        obj = obj.get(p) if isinstance(obj, dict) else None
        if obj is None:
            return None
        if not isinstance(obj, dict):
            raise Refusal(f"field {'.'.join(path[:-1])} is not an object")
    v = obj.get(path[-1]) if isinstance(obj, dict) else None
    if v is None:
        return None
    if not is_num(v):
        raise Refusal(f"field {'.'.join(path)} is not a number")
    return v


def operations(lines: list[dict]) -> dict:
    fields = {"attempts": ("failures", "attempts"), "valid": ("failures", "valid"),
              "replies": ("failures", "replies"), "cut_replies": ("failures", "cut_replies"),
              "cost_usd_list": ("cost_usd_list",), "cost_usd_billed_est": ("cost_usd_billed_est",)}
    vals = {k: [] for k in fields}
    missing = {k: 0 for k in fields}
    for ln in lines:
        for k, path in fields.items():
            v = get_field(ln, path)
            if v is None:
                missing[k] += 1
            else:
                vals[k].append(v)
    out = {"loops": len(lines), "not_available": {k: m for k, m in missing.items() if m}}

    def count(k):
        return int(round(sum(vals[k]))) if not missing[k] else None

    out["attempts"] = count("attempts")
    out["valid"] = count("valid")
    out["replies"] = count("replies")
    out["cut_replies"] = count("cut_replies")
    out["failed"] = out["attempts"] - out["valid"] if out["attempts"] is not None and out["valid"] is not None \
        else None
    out["failure_share"] = (out["failed"] / out["attempts"]) if out["failed"] is not None and out["attempts"] \
        else None
    for k, mean_name, total_name in (("cost_usd_list", "cost_per_loop_list", "cost_total_list"),
                                     ("cost_usd_billed_est", "cost_per_loop_billed_est", "cost_total_billed_est")):
        if missing[k] or not vals[k]:
            out[mean_name] = None
            out[total_name] = None
        else:
            xs = [float(v) for v in vals[k]]
            out[mean_name] = statistics.fmean(xs)
            out[total_name] = float(sum(xs))
    return out


# --------------------------------------------------------------------------------------------------------------------
# tokens


def b_note(est: dict) -> str:
    s = f"seed scheme reproduced; seed string {est['seed_string']}; B {est['B']}"
    if est.get("undefined") is not None:
        s += f"; undefined replicates {est['undefined']}"
    return s


def resolve_interval(est: dict, part: str, count_word: str) -> tuple[float | None, str | None]:
    if est["count"] < 2:
        return None, f"fewer than 2 {count_word}"
    if est["point"] is None:
        return None, "no point"
    if est["ci95"] is None:
        return None, est.get("interval_reason") or "no interval"
    v = est["ci95"][1 if part == "hi" else 0]
    if v is None or not math.isfinite(v):
        return None, "interval end infinite"
    return float(v), None


def resolve_tokens(tokens, ctx: dict) -> tuple[dict, dict, dict, dict]:
    values, notes, not_computed, seeds = {}, {}, {}, {}
    global_reason = ctx.get("global_reason")
    for tid, spec in tokens:
        if global_reason:
            not_computed[tid] = global_reason
            continue
        kind = spec[0]
        val, reason, note = None, None, None
        if kind in ("arm", "arm_loops"):
            role = spec[1]
            key = ctx["arm_keys"].get(role)
            n = spec[3] if kind == "arm" else spec[2]
            row = ctx["rows"].get((ctx["namespace"], key, n, READ_K)) if key is not None else None
            if row is None:
                reason = "row has no loops"
            elif kind == "arm_loops":
                val = int(row["loops"])
                note = f"loops in the row; arm key {key}"
            else:
                vname, part = spec[2], spec[4]
                est = row["values"][vname]
                extra = ""
                if vname == "E3_host":
                    extra = (f"; own loop count {est['count']} (of {row['loops']} loops, {est['ok_loops']} with an "
                             f"'ok' pair); zero_denominator {est['zero_denominator']}")
                if part == "pt":
                    if est["point"] is None:
                        reason = "no point"
                    else:
                        val = float(est["point"])
                    note = f"loops {row['loops']}" + extra
                else:
                    val, reason = resolve_interval(est, part, "loops")
                    note = b_note(est) + extra
                    seeds[tid] = est["seed_string"]
        elif kind in ("paired", "paired_cells"):
            x = spec[1]
            n = spec[3] if kind == "paired" else spec[2]
            row = ctx["paired"].get((x, n, READ_K))
            if row is None:
                reason = "row has no loops"
            elif kind == "paired_cells":
                val = int(row["cells"])
                note = f"pairs (cells) of sonnet-minus-{x}; only_a {row['only_a']}, only_b {row['only_b']}"
            else:
                vname, part = spec[2], spec[4]
                est = row["values"][vname]
                extra = ""
                if vname == "E3_host":
                    extra = (f"; own count (kept pairs) {est['count']} of {row['cells']} pairs; no_ok_ref "
                             f"{est['no_ok_ref']}; zero_denominator {est['zero_denominator']}")
                if part == "pt":
                    if est["point"] is None:
                        reason = "no point"
                    else:
                        val = float(est["point"])
                    note = f"pairs {row['cells']}" + extra
                else:
                    val, reason = resolve_interval(est, part, "pairs")
                    note = b_note(est) + extra
                    seeds[tid] = est["seed_string"]
        elif kind == "decomp":
            role, q, n, part = spec[1], spec[2], spec[3], spec[4]
            if ctx.get("decomp_refused"):
                reason = f"decomposition refused: {ctx['decomp_refused']}"
            elif role in ctx["replay_missing"]:
                reason = f"replay {ctx['replay_missing'][role]} missing"
            else:
                est = ctx["readings"].get((role, n, READ_K, q))
                if est is None:
                    reason = "row has no loops"
                elif part == "pt":
                    val = float(est["point"])
                    note = f"rows {est['rows']}; arm label {ctx['joins'][role].get('arm_label')}"
                else:
                    if est["ci95"] is None:
                        reason = est.get("interval_reason") or "no interval"
                    else:
                        v = est["ci95"][1 if part == "hi" else 0]
                        if v is None or not math.isfinite(v):
                            reason = "interval end infinite"
                        else:
                            val = float(v)
                    note = b_note(est) + f"; rows {est['rows']}"
                    seeds[tid] = est["seed_string"]
        elif kind == "ops":
            role, f = spec[1], spec[2]
            ops = ctx["ops"].get(role)
            if ops is None or ops["loops"] == 0:
                reason = "row has no loops"
            else:
                need = {"attempts": ("attempts",), "failed": ("attempts", "valid"),
                        "fail_nall": ("attempts", "valid"), "replies": ("replies",), "cut": ("cut_replies",),
                        "cost_nall": ("cost_usd_list",), "total": ("cost_usd_list",)}[f]
                lacking = [(k, ops["not_available"][k]) for k in need if k in ops["not_available"]]
                if lacking:
                    reason = "not available: " + "; ".join(f"{k} missing on {m} lines" for k, m in lacking)
                else:
                    src = {"attempts": "attempts", "failed": "failed", "fail_nall": "failure_share",
                           "replies": "replies", "cut": "cut_replies", "cost_nall": "cost_per_loop_list",
                           "total": "cost_total_list"}[f]
                    v = ops[src]
                    if v is None:
                        reason = "no point"
                    elif f in ("attempts", "failed", "replies", "cut"):
                        val = int(v)
                    else:
                        val = float(v)
                note = f"lines {ops['loops']}"
        elif kind == "sel":
            c = ctx["sel_counts"]
            name = spec[1]
            if name == "mixed_luna":
                val = int(c["cells_with_mixed_settings"]["luna"])
                note = "cells over both sets whose Sonnet and luna lines differ in a listed setting"
            else:
                val = int(c[name])
        if val is not None and isinstance(val, float) and not math.isfinite(val):
            val, reason = None, "value not finite"
        if val is None:
            not_computed[tid] = reason or "not computed"
        else:
            values[tid] = val
        if note:
            notes[tid] = note
    return values, notes, not_computed, seeds


# --------------------------------------------------------------------------------------------------------------------
# main


def git_state() -> dict:
    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    module = git("status", "--porcelain", "--", "analysis/rederive/sonnet.py")
    return {"commit": commit, "dirty_tracked": (bool(status) if status is not None else None),
            "module_status": (module[:2] if module else ""), "module_sha256": sha256_file(Path(__file__))}


def parse_arm_paths(items: list[str] | None, opt: str) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{opt} takes ARM=PATH")
        arm, path = it.split("=", 1)
        if arm not in ROLES:
            raise SystemExit(f"{opt}: ARM must be one of {', '.join(ROLES)}")
        out[arm] = Path(path)
    return out


def load_try(path: Path) -> tuple[dict, dict]:
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    arms = {}
    for role in ROLES:
        a = t["arms"][role]
        arms[role] = {"view": a["view"], "replay": a["replay"], "proposer_label": a["proposer_label"],
                      "model_requested": a.get("model_requested")}
    p = t["planned"]
    planned = {"namespace": p["namespace"], "arm": p["arm"], "disclosure": p["disclosure"], "K": int(p["K"]),
               "instances": list(p["instances"]), "n_val": [int(x) for x in p["n_val"]],
               "draws": [int(x) for x in p["draws"]]}
    return arms, planned


def write_text_lf(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
    return sha256_bytes(data)


def jsonl_text(objs: list[dict]) -> str:
    return "".join(json.dumps(clean(o), sort_keys=False, allow_nan=False) + "\n" for o in objs)


def est_public(est: dict) -> dict:
    return {k: v for k, v in est.items() if not k.startswith("_")}


def run(args: argparse.Namespace) -> int:
    t_wall = time.time()
    t_cpu = time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    out_dir = Path(args.out)
    for f in OUTPUT_FILES:
        if (out_dir / f).exists():
            raise Refusal(f"the output folder already holds {f}")
    if args.B < 1:
        raise Refusal("B must be at least 1")
    is_try = args.try_file is not None
    if is_try:
        arms, planned = load_try(Path(args.try_file))
    else:
        arms, planned = OFFICIAL_ARMS, OFFICIAL_PLANNED
    loops_out = Path(args.loops_out) if args.loops_out else out_dir.resolve().parent / "loops"
    replay_out = Path(args.replay_out) if args.replay_out else out_dir.resolve().parent / "replay"
    view_over = parse_arm_paths(args.view_file, "--view-file")
    replay_over = parse_arm_paths(args.replay_file, "--replay-file")

    loops_meta, loops_info = first_stage_meta(loops_out)
    replay_meta, replay_info = first_stage_meta(replay_out)
    inputs: list = []
    view_lines: dict = {}
    view_missing: list = []
    for role in ROLES:
        name = arms[role]["view"]
        path = view_over.get(role, loops_out / "views" / f"{name}.jsonl")
        lines = load_input("view", role, name, path, loops_meta, role in view_over, ("views", f"{name}.jsonl"),
                           inputs)
        if lines is None:
            view_missing.append(name)
        else:
            if inputs[-1]["check"] == "mismatch":
                raise Refusal(f"view {name}'s sha256 differs from the loop reader's meta.json")
            view_lines[role] = lines
    replay_lines: dict = {}
    replay_missing: dict = {}
    replay_bad: list = []
    for role in ROLES:
        name = arms[role]["replay"]
        path = replay_over.get(role, replay_out / name / "replay_loops.jsonl")
        try:
            lines = load_input("replay", role, name, path, replay_meta, role in replay_over,
                               (name, "replay_loops.jsonl"), inputs)
        except Refusal as exc:
            replay_bad.append(str(exc))
            continue
        if lines is None:
            replay_missing[role] = name
        else:
            if inputs[-1]["check"] == "mismatch":
                replay_bad.append(f"replay {name}'s sha256 differs from the replay program's meta.json")
            replay_lines[role] = lines

    tokens = build_tokens()
    config_record: list = []
    ctx: dict = {"namespace": planned["namespace"], "replay_missing": replay_missing}
    sel = None
    rows: dict = {}
    paired: dict = {}
    readings: dict = {}
    joins: dict = {}
    ops: dict = {}
    ops_diag: list = []
    consistency = {"checked": 0, "differ": 0, "view_value_missing": 0}
    if view_missing:
        ctx["global_reason"] = f"view {view_missing[0]} missing"
    else:
        sel = select(arms, planned, view_lines, is_try, config_record)
        bal = sel["kept"]["balanced"]
        call = bal["sonnet"] + bal["luna"] + bal["glm"]
        rows.update(per_arm_rows(call, READ_K, args.B))
        for row in rows.values():
            if row["K"] != READ_K:
                continue
            for lv in row["_loops"]:
                consistency["checked"] += 1
                for mine, theirs in ((lv["O_SU"], lv["view_E1_SU"]), (lv["tgain_SU"], lv["view_E2_SU"])):
                    if not is_num(theirs):
                        consistency["view_value_missing"] += 1
                    elif abs(mine - theirs) > 1e-12 * max(1.0, abs(theirs)):
                        consistency["differ"] += 1
        arm_keys = {}
        for role in ROLES:
            ks = sorted({arm_key(ln) for ln in bal[role]})
            arm_keys[role] = ks[0] if len(ks) == 1 else None
        paired = paired_rows(bal, planned["instances"], READ_K, args.B)
        try:
            if replay_bad:
                raise DecompRefusal(replay_bad[0])
            readings, joins = decomposition(arms, sel, replay_lines, set(sel["planned_cells"]), args.B)
        except DecompRefusal as exc:
            ctx["decomp_refused"] = str(exc)
            readings, joins = {}, {}
        for role in ROLES:
            ops[role] = operations(bal[role])
            ops_diag.append({"arm": role, "set": "balanced", "n_val": "all", **ops[role]})
            for n in sorted({ln.get("n_val") for ln in bal[role]}):
                ops_diag.append({"arm": role, "set": "balanced", "n_val": n,
                                 **operations([ln for ln in bal[role] if ln.get("n_val") == n])})
        ctx.update({"arm_keys": arm_keys, "rows": rows, "paired": paired, "readings": readings, "joins": joins,
                    "ops": ops, "sel_counts": sel["counts"]})

    values, notes, not_computed, seeds = resolve_tokens(tokens, ctx)
    assert set(values) | set(not_computed) == {t for t, _ in tokens}
    assert not (set(values) & set(not_computed))

    # ---- write
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    vj = {"unit": UNIT, "values": values, "notes": notes, "not_computed": not_computed,
          "seed_scheme": "reproduced", "se": {}}
    outputs["values.json"] = write_text_lf(out_dir / "values.json",
                                           json.dumps(clean(vj), indent=1, allow_nan=False) + "\n")
    cells_out = sel["cells_out"] if sel else []
    outputs["cells.jsonl"] = write_text_lf(out_dir / "cells.jsonl", jsonl_text(cells_out))
    rows_out = []
    for row in rows.values():
        r = {k: v for k, v in row.items() if not k.startswith("_")}
        r["values"] = {k: est_public(v) for k, v in row["values"].items()}
        rows_out.append(r)
    outputs["rows.jsonl"] = write_text_lf(out_dir / "rows.jsonl", jsonl_text(rows_out))
    outputs["paired.jsonl"] = write_text_lf(out_dir / "paired.jsonl", jsonl_text(list(paired.values())))
    dec_out = []
    for (role, n, K, q), est in readings.items():
        dec_out.append({"type": "reading", "arm": role, "arm_label": joins[role].get("arm_label"), "set": "balanced",
                        "n_val": n, "K": K, "candidates": "valid", "subset": "all", "quantity": q,
                        **est_public(est)})
    for role, info in joins.items():
        dec_out.append({"type": "join", "arm": role, **info})
    if ctx.get("decomp_refused"):
        dec_out.append({"type": "refused", "reason": ctx["decomp_refused"]})
    outputs["decomp.jsonl"] = write_text_lf(out_dir / "decomp.jsonl", jsonl_text(dec_out))
    outputs["ops.jsonl"] = write_text_lf(out_dir / "ops.jsonl", jsonl_text(ops_diag))

    glm_equal = None
    if sel is not None:
        glm_bal = [(ln.get("run_id"), ln.get("loop_id")) for ln in sel["kept"]["balanced"]["glm"]]
        glm_view = [(ln.get("run_id"), ln.get("loop_id")) for ln in view_lines["glm"]]
        glm_equal = glm_bal == glm_view
    estimate_seeds = {}
    for rk, row in rows.items():
        for vname, est in row["values"].items():
            estimate_seeds[f"per-arm {row['namespace']} {row['arm_key']} n{row['n_val']} K{row['K']} {vname}"] = \
                est["seed_string"]
    for pk, row in paired.items():
        for vname, est in row["values"].items():
            estimate_seeds[f"paired {row['comparison']} n{row['n_val']} K{row['K']} {vname}"] = est["seed_string"]
    for (role, n, K, q), est in readings.items():
        estimate_seeds[f"decomp {role} n{n} K{K} {q}"] = est["seed_string"]
    prereg = REPO_ROOT / "PREREG.md"
    meta = {
        "unit": UNIT,
        "sheet": SHEET,
        "sheet_sha256": sha256_file(REPO_ROOT / SHEET) if (REPO_ROOT / SHEET).is_file() else None,
        "try": is_try,
        "try_file": (rel(Path(args.try_file)) if is_try else None),
        "try_file_sha256": (sha256_file(Path(args.try_file)) if is_try else None),
        "git": git_state(),
        "command": [Path(sys.executable).name, "-m", "analysis.rederive.sonnet", *sys.argv[1:]],
        "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_seconds": time.process_time() - t_cpu,
        "wall_seconds": time.time() - t_wall,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "prereg_sha256": sha256_file(prereg) if prereg.is_file() else None,
        "arms": arms,
        "planned": planned,
        "first_stage": {"loops": loops_info, "replay": replay_info},
        "inputs": inputs,
        "configs": config_record if config_record else ("skipped under --try" if is_try else config_record),
        "original_record": ORIGINAL_RECORD,
        "view_missing": view_missing,
        "replay_missing": replay_missing,
        "selection": None if sel is None else {
            "per_role": sel["per_role"],
            "units": [{"n_val": u["n_val"], "draw": u["draw"], "complete": u["complete"],
                       "cells_with_completed_sonnet_loop": u["cells_completed"]} for u in sel["units"]],
            "counts": sel["counts"],
            "mixed_settings_fields": sel["mixed_field_counts"],
        },
        "glm_balanced_lines_equal_glm_view": glm_equal,
        "decomposition": {"refused": ctx.get("decomp_refused"), "joins": joins},
        "consistency_4_4": {**consistency, "tolerance": "1e-12 x max(1, |view value|)",
                            "note": "eligible lines of the per-arm call at K = 100; O_SU against the view's E1_SU, "
                                    "tgain_SU against E2_SU"},
        "B": args.B,
        "base_seed": BASE_SEED,
        "level": LEVEL,
        "seed_scheme": "reproduced: docs/g3-interface.md section 6 with the sheet's section 6.3 parts",
        "token_seed_strings": seeds,
        "estimate_seed_strings": estimate_seeds,
        "tokens": {"total": len(tokens), "computed": len(values), "not_computed": len(not_computed)},
        "outputs": outputs,
    }
    write_text_lf(out_dir / "meta.json", json.dumps(clean(meta), indent=1, allow_nan=False) + "\n")

    # ---- console: counts, paths and sha256s only
    for e in inputs:
        print(f"input {e['kind']} {e['role']}: {e['path']} lines={e['lines']} sha256={e['sha256']} "
              f"check={e['check']}")
    if sel is not None:
        for role in ROLES:
            pr = sel["per_role"][role]
            print(f"selection {role}: lines_read={pr['lines_read']} dropped_other_label={pr['dropped_other_label']} "
                  f"label_lines={pr['label_lines']}")
        print(f"per-arm rows={len(rows)} paired rows={len(paired)} decomposition readings={len(readings)}"
              + (" (decomposition refused)" if ctx.get("decomp_refused") else ""))
    print(f"tokens: total={len(tokens)} computed={len(values)} not_computed={len(not_computed)}")
    for f, h in outputs.items():
        print(f"output {rel(out_dir / f)} sha256={h}")
    print(f"output {rel(out_dir / 'meta.json')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.rederive.sonnet", description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops-out", default=None)
    ap.add_argument("--replay-out", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--try", dest="try_file", default=None)
    ap.add_argument("--view-file", action="append", default=None)
    ap.add_argument("--replay-file", action="append", default=None)
    args = ap.parse_args(argv)
    try:
        return run(args)
    except Refusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
