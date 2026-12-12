"""The SCM and real-data V' placebos of the luna greedy arm (sheet `docs/rederive/vprime.md`).

A blind second program, written from its sheet alone (results/decisions.md, 2026-12-05 (later)). Per loop, O'_K is the
optimism the loop shows on the second validation set V', which never steers selection:
O'_K = (V'(c_0) - T(c_0)) - (V'(c_K) - T(c_K)), in SU (sigma0 / sqrt(n)), along the loop's logged path at its own K.

- SCM (C07): O'_K in SU is the shared replay unit's `Op_K_SU` (replay `f1-controls`, candidate set `valid`, the read at
  the loop's own K), for the loop reader's `m2-f1-grid` lines of the arm `F1/D1/K100/luna-flex` (sheet 4.2-4.3).
- Real (C08): O'_K from the raw records of `m3-real-greedy` (record 0 and the incumbent's `V2_ll` and the mean of the
  first M entries of their `t_ll`), with the read and identity from the loop reader's lines (sheet 4.4-4.5).
- Per V' set (namespace, instance, draw, n) the arm's value is the mean over its loops there; per n the reading is the
  mean over the arm's sets with a two-stage bootstrap (instances, then sets), B = 2,000, seeded by the written scheme
  (`docs/g3-interface.md` section 6; sheet section 6), its SE, percentile 95% interval and MDD (sheet 4.6-4.7). On
  real data a reading pooled over n uses (dataset, draw) cells as units (sheet 4.8).

Command (sheet section 8):
  uv run python -m analysis.rederive.vprime --out DIR [--loops-file FILE] [--replay-root DIR2]
      [--raw-root results/raw/loops] [--committed-root results/loops]
      [--exclude-loops results/g3-runlist/g3-runlist-20261127/vprime_real_exclusions.txt] [--trial-pilot]

The console shows only counts, paths and sha256s. Refusals (sheet's "refuse") stop the program with exit code 2 and
no values.json; missing inputs put the affected path's tokens in `not_computed` (section 8).
"""
from __future__ import annotations

import os
import sys

_NUMPY_LOADED_BEFORE_THREAD_SETTINGS = "numpy" in sys.modules
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "vprime"
SHEET = "docs/rederive/vprime.md"

# ---- constants the sheet gives -------------------------------------------------------------------------------------
B = 2000  # sheet section 6; PREREG.md:741, :1744; freeze-list row 37
SEED_ROOT = 20261016  # docs/g3-interface.md section 6.1 (no "inference" prefix, sheet section 6)
Z_975 = 1.959963984540054  # sheet 4.7, the original's constants as written
Z_80 = 0.8416212335729143
NO_SE_REL = 1e-12  # sheet 4.7: SD at most 1e-12 x max(1, max |v|) means the replicates do not vary
PREFIX_FLOOR = 200_000  # sheet 4.4 (PREREG.md:675)
PREFIX_PER_N = 30
POOL_FLOOR = 35_000  # sheet 4.4: the test pool's floor
REAL_NAMESPACE = "real"  # harness/config.py REAL_NAMESPACES
SCM_NAMESPACE = "main"
TRIAL_NAMESPACE = "pilot"

ARM, DISCLOSURE, ARM_K, PROPOSER = "F1", "D1", 100, "luna-flex"
ARM_LABEL = f"{ARM}/{DISCLOSURE}/K{ARM_K}/{PROPOSER}"  # sheet 4.6
ARM_ID_SUFFIX = f"-{ARM}-{DISCLOSURE}-K{ARM_K}-{PROPOSER}"  # sheet 3.5

SCM_RUN = "m2-f1-grid"
REAL_RUN = "m3-real-greedy"
REAL_ONLINE_RUN = "m3-real-online"
REPLAY_NAME = "f1-controls"
TRIAL_RUN = "pilot-luna-20261010"
TRIAL_PARTITION_RUNS = ("pilot-luna-20261010", "pilot-controls-20261010", "pilot-c2-20261014")
# the SCM original's ten input runs (sheet 3.5, results/decisions.md:9456)
SCM_PARTITION_RUNS = ("m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-f0f3", "m2-f0f3-d89", "m2-k300",
                      "m2-d2", "m2-c5-f0f3", "m2-c5-mixes", "m3-second-proposer")

SCM_NS = (200, 2000, 20000)
REAL_NS = (200, 2000)
SCM_SEED_PART = "vprime-placebo"
REAL_SEED_PART = "vprime-real"
POOLED_SEED_PART = "pooled"
# PREREG section 5.11's primary datasets (PREREG.md:664), by their lowercase ids; draws 0-9; n in {200, 2,000}
DESIGN_DATASETS = ("covertype", "miniboone", "higgs", "jannis", "adult", "electricity")
DESIGN_DRAWS = tuple(range(10))
DESIGN_NS = REAL_NS

# ---- pins (sheet 3.5) ----------------------------------------------------------------------------------------------
RUN_PINS = {  # run: (partition.json sha256, meta.json sha256)
    "m2-f1-grid": ("55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79",
                   "5d608700b5c0160fc5d43aab172c5fbddde5a9eb42f8fbf9056e5bc39bd41037"),
    "m2-controls": ("e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f",
                    "9a30a6c8f64a99e4c7e5e98c20a95903f189a738883759c49852336a4f135af8"),
    "m2-controls-c3r-2k-20k": ("9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f",
                               "24ebc552deafa5239ec861105050e182ff4c27ad06e26b09127ab80cac6cdbbf"),
    "m2-f0f3": ("252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23",
                "2cf7ff063c25a815e4ef804953d55978fa43f1cf6c435b52521e6ed83383a147"),
    "m2-f0f3-d89": ("65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c",
                    "dc2ea84a7ef11665f7bc164d41d51cac234f217468e05adbb07bd22af64b8257"),
    "m2-k300": ("fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73",
                "03a53eced60a81d04357b43b1ca131b59ff936cb2fa7af4c57acc83e70cf8683"),
    "m2-d2": ("d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8",
              "e7d3970572b85617780a007d20cb4e2e6096fb2ba1349c3499ce6dd80ac7ee24"),
    "m2-c5-f0f3": ("9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184",
                   "60236491732bb249c8621233b3f256a6e62218de745b1098aebdc6fea0ce10b8"),
    "m2-c5-mixes": ("a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77",
                    "87c75c4497194fae0371fe588b73ace411d8f91427e473401de7ff1c7c4780ab"),
    "m3-second-proposer": ("84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3",
                           "8fa6cc3990e6ea2af8a423479182c0467a0dc4aafee4c87d61a10d086216f923"),
    "m3-real-greedy": ("49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf",
                       "d24a48415547fe6513cb43a4860838547795ea659296310abde5a0726f47dcf7"),
}
EXCLUSION_LIST_PIN = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"  # an empty file
REAL_ONLINE_PARTITION_PIN = "340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e"
SCIENCE_HASH_EXPECTED = "ed252fc7bc96fde6f2774e7bc0d388b8dc78d5a698edc558711cb61a997fdb53"

DEFAULT_RAW_ROOT = "results/raw/loops"
DEFAULT_COMMITTED_ROOT = "results/loops"
DEFAULT_EXCLUSIONS = "results/g3-runlist/g3-runlist-20261127/vprime_real_exclusions.txt"


def scm_token_ids(n: int) -> list[str]:
    return [f"C07.e_{n}", f"C07.e_{n}_se", f"C07.e_{n}_lo", f"C07.e_{n}_hi", f"C07.mdd_{n}"]


def real_token_ids(n: int) -> list[str]:
    return [f"C08.e_{n}", f"C08.e_{n}_se", f"C08.e_{n}_lo", f"C08.e_{n}_hi", f"C08.mdd_{n}"]


C07_TOKENS = [t for n in SCM_NS for t in scm_token_ids(n)]
C08_TOKENS = [t for n in REAL_NS for t in real_token_ids(n)] + ["C08.pool", "C08.pool_se", "C08.datasets"]
ALL_TOKENS = C07_TOKENS + C08_TOKENS  # the 28 ids of sheet section 5


# ---- small helpers -------------------------------------------------------------------------------------------------
class Refused(RuntimeError):
    """A refusal of the sheet: the program stops, naming the loop, run or file."""


class RecordsDamaged(Refused):
    """A damaged complete JSONL line (harness/records.py's rule): the run stops."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def show(path: Path) -> str:
    """A path for meta and console: relative to the repository with forward slashes, else absolute with ~."""
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        home = Path.home()
        try:
            return "~/" + p.relative_to(home).as_posix()
        except ValueError:
            return p.as_posix()


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def finite_positive(x) -> bool:
    return is_num(x) and math.isfinite(float(x)) and float(x) > 0


def clean(obj):
    """JSON-ready: numpy scalars to Python, non-finite floats to null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def dump_pretty(obj) -> bytes:
    return (json.dumps(clean(obj), indent=1, allow_nan=False) + "\n").encode("utf-8")


def dump_line(obj) -> bytes:
    return (json.dumps(clean(obj), separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def write_bytes(path: Path, data: bytes) -> str:
    """Write with LF line endings exactly as given; return the sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


class Inputs:
    """Every input file read: path, role and sha256 (meta.json `inputs`)."""

    def __init__(self):
        self.files: dict[str, dict] = {}

    def add(self, path: Path, data: bytes, role: str) -> str:
        sha = sha256_bytes(data)
        key = show(path)
        if key not in self.files:
            self.files[key] = {"path": key, "role": role, "sha256": sha}
        return sha

    def read(self, path: Path, role: str) -> bytes | None:
        """The file's bytes (recorded), or None when it is missing or unreadable."""
        try:
            data = Path(path).read_bytes()
        except OSError:
            return None
        self.add(path, data, role)
        return data

    def listing(self) -> list[dict]:
        return list(self.files.values())


def parse_jsonl(data: bytes, path: Path) -> tuple[list[dict], bool]:
    """Complete lines in order; a last line without a final newline is a torn write and is ignored (returned flag);
    a damaged complete line stops the run (harness/records.py:308-323)."""
    end = data.rfind(b"\n") + 1
    torn = bool(data[end:].strip())
    out = []
    for i, line in enumerate(data[:end].split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RecordsDamaged(f"{show(path)}: line {i + 1} is damaged") from None
        if not isinstance(rec, dict):
            raise RecordsDamaged(f"{show(path)}: line {i + 1} is not a JSON object")
        out.append(rec)
    return out, torn


def parse_json(data: bytes, path: Path):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{show(path)} is not valid JSON") from None


def read_at_K(reads, K):
    """The read entry whose `K` equals the loop's own K (sheet 3.2, 3.3), or None."""
    if not isinstance(reads, list):
        return None
    for e in reads:
        if isinstance(e, dict) and e.get("K") == K and is_int(e.get("K")):
            return e
    return None


def arm_label(line: dict) -> str:
    """Sheet 4.6: arm, disclosure, K<K> and proposer label, joined by '/'."""
    return f"{line.get('arm')}/{line.get('disclosure')}/K{line.get('K')}/{line.get('proposer_label')}"


# ---- the bootstrap (sheet section 6; docs/g3-interface.md 6.1-6.2) -------------------------------------------------
def seed_string(p1: str, p2: str) -> str:
    return "/".join([str(SEED_ROOT), str(p1), str(p2)])


def generator(p1: str, p2: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [SEED_ROOT, zlib.crc32(str(p1).encode("utf-8")), zlib.crc32(str(p2).encode("utf-8"))]))


def multiplicities(labels: list, b: int, rng: np.random.Generator) -> np.ndarray:
    """The (b, U) two-stage multiplicity matrix: groups of unit indices by instance label in order of first appearance;
    per replicate, draw the groups (integers(0, I, I), or the one group as it is), then within each drawn group of size
    s draw integers(0, s, s) and add one to each drawn unit."""
    groups: dict = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    group_idx = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    n_groups = len(group_idx)
    W = np.zeros((b, len(labels)), dtype=np.int64)
    for r in range(b):
        drawn = [0] if n_groups == 1 else rng.integers(0, n_groups, n_groups)
        row = W[r]
        for g in drawn:
            idx = group_idx[int(g)]
            s = int(idx.size)
            picks = rng.integers(0, s, s)
            np.add.at(row, idx[picks], 1)
    return W


def reading(values: list[float], labels: list, parts: tuple[str, str]) -> dict:
    """Sheet 4.7 (and 4.8 with cells as units): mean, SE (ddof 1 of the defined replicates), percentile 95% interval
    (numpy's default linear quantile of the defined replicates) and MDD = (z_0.975 + z_0.80) x SE."""
    U = len(values)
    out = {"units": U, "instances": len(set(labels)), "mean": None, "se": None, "ci95": None, "mdd_here": None,
           "B": B, "seed_string": seed_string(*parts), "replicates_defined": None, "replicates_dropped": None,
           "no_se_reason": None}
    if U == 0:
        out["no_se_reason"] = "no units"
        return out
    v = np.asarray(values, dtype=np.float64)
    out["mean"] = float(np.mean(v))
    if U < 2:
        out["no_se_reason"] = "fewer than two units"
        return out
    W = multiplicities(list(labels), B, generator(*parts))
    den = W.sum(axis=1)
    num = W.astype(np.float64) @ v
    reps = np.full(B, np.nan, dtype=np.float64)
    ok = den > 0
    reps[ok] = num[ok] / den[ok]
    defined = reps[~np.isnan(reps)]
    out["replicates_defined"] = int(defined.size)
    out["replicates_dropped"] = int(B - defined.size)
    if defined.size < 2:
        out["no_se_reason"] = "fewer than two defined replicates"
        return out
    sd = float(np.std(defined, ddof=1))
    scale = max(1.0, float(np.max(np.abs(v))))
    if not math.isfinite(sd) or sd <= NO_SE_REL * scale:
        out["no_se_reason"] = "the replicates do not vary"
        return out
    lo, hi = np.quantile(defined, [0.025, 0.975])
    out["se"] = sd
    out["ci95"] = [float(lo), float(hi)]
    out["mdd_here"] = (Z_975 + Z_80) * sd
    return out


# ---- V' sets and cells (sheet 4.6, 4.8) ----------------------------------------------------------------------------
def set_key(row: dict) -> tuple:
    return (row["namespace"], row["instance_id"], row["draw"], row["n_val"])


def build_sets(rows: list[dict]) -> dict[tuple, dict]:
    """Per V' set: the mean of O'_K in SU over the arm's loops there."""
    acc: dict[tuple, list] = {}
    for r in rows:
        acc.setdefault(set_key(r), []).append(r)
    out = {}
    for key, rs in acc.items():
        vals = np.asarray([r["Op_SU"] for r in rs], dtype=np.float64)
        out[key] = {"value": float(np.mean(vals)), "loops": len(rs),
                    "truncated_reads": sum(1 for r in rs if r.get("truncated") is True)}
    return out


def order_key(key: tuple) -> tuple:
    """Sheet 4.6 / 4.8: namespace (text), instance_id (text), draw (integer)."""
    return (str(key[0]), str(key[1]), int(key[2]))


def per_n_reading(sets: dict[tuple, dict], n: int, seed_part: str) -> dict:
    keys = sorted((k for k in sets if k[3] == n), key=order_key)
    values = [sets[k]["value"] for k in keys]
    labels = [k[1] for k in keys]
    rd = reading(values, labels, (seed_part, f"n{n}"))
    rd["sets"] = len(keys)
    rd["loops"] = sum(sets[k]["loops"] for k in keys)
    rd["truncated_reads"] = sum(sets[k]["truncated_reads"] for k in keys)
    return rd


def pooled_reading(sets: dict[tuple, dict]) -> dict:
    cells: dict[tuple, list] = {}
    for k, s in sets.items():
        cells.setdefault(k[:3], []).append(s)
    keys = sorted(cells, key=order_key)
    values = [float(np.mean(np.asarray([s["value"] for s in cells[c]], dtype=np.float64))) for c in keys]
    labels = [c[1] for c in keys]
    rd = reading(values, labels, (REAL_SEED_PART, POOLED_SEED_PART))
    rd["cells"] = len(keys)
    rd["sets"] = sum(len(cells[c]) for c in keys)
    rd["loops"] = sum(s["loops"] for c in keys for s in cells[c])
    rd["truncated_reads"] = sum(s["truncated_reads"] for c in keys for s in cells[c])
    rd["datasets"] = len({c[1] for c in keys})
    return rd


def fill_tokens(ids: list[str], rd: dict, values: dict, not_computed: dict, where: str) -> None:
    """ids = [mean, se, lo, hi, mdd] (any trailing ones may be absent)."""
    mean_id, rest = ids[0], ids[1:]
    if rd["mean"] is None:
        for t in ids:
            not_computed[t] = f"no V' sets ({where})"
        return
    values[mean_id] = rd["mean"]
    if rd["se"] is None:
        for t in rest:
            not_computed[t] = f"no SE: {rd['no_se_reason']} ({where})"
        return
    fields = [rd["se"], rd["ci95"][0], rd["ci95"][1], rd["mdd_here"]]
    for t, v in zip(rest, fields):
        values[t] = v


def reading_note(rd: dict, where: str, left_out: list[dict], extra: str = "") -> str:
    parts = [f"{where}: {rd.get('sets', rd['units'])} V' sets"]
    if "cells" in rd:
        parts.append(f"{rd['cells']} (dataset, draw) cells as units")
    parts.append(f"{rd.get('loops')} loops")
    parts.append(f"{rd['instances']} instances")
    parts.append(f"{rd.get('truncated_reads')} truncated reads (carried forward, kept)")
    parts.append(f"bootstrap B = {B}, seed string {rd['seed_string']}")
    if rd["replicates_defined"] is not None:
        parts.append(f"replicates defined {rd['replicates_defined']}, dropped {rd['replicates_dropped']}")
    if rd["no_se_reason"]:
        parts.append(f"no SE: {rd['no_se_reason']}")
    if left_out:
        lst = "; ".join(f"{x['loop_id']} ({x['why']})" for x in left_out)
        parts.append(f"{len(left_out)} loops left out: {lst}")
    else:
        parts.append("0 loops left out")
    text = "; ".join(parts)
    return text + (f"; {extra}" if extra else "")


# ---- committed files: pins and partition checks (sheet 3.5) --------------------------------------------------------
def pin_check(committed_root: Path, exclusions: Path, inputs: Inputs) -> list[dict]:
    out = []

    def one(label: str, path: Path, expected: str):
        data = inputs.read(path, "pinned committed file")
        found = sha256_bytes(data) if data is not None else None
        out.append({"file": label, "path": show(path), "expected": expected, "found": found,
                    "match": found == expected})

    for run, (p_sha, m_sha) in RUN_PINS.items():
        one(f"{run}/partition.json", committed_root / run / "partition.json", p_sha)
        one(f"{run}/meta.json", committed_root / run / "meta.json", m_sha)
    one("vprime_real_exclusions.txt", exclusions, EXCLUSION_LIST_PIN)
    one(f"{REAL_ONLINE_RUN}/partition.json", committed_root / REAL_ONLINE_RUN / "partition.json",
        REAL_ONLINE_PARTITION_PIN)
    return out


def partition_loops(committed_root: Path, run: str, inputs: Inputs) -> list[str] | None:
    path = committed_root / run / "partition.json"
    data = inputs.read(path, "partition.json")
    if data is None:
        return None
    obj = parse_json(data, path)
    loops = obj.get("loops") if isinstance(obj, dict) else None
    if not isinstance(loops, list):
        return None
    return [str(x) for x in loops]


# ---- the SCM path (sheet 4.2-4.3) ----------------------------------------------------------------------------------
def scm_path(lines: list[dict] | None, replay_path: Path, *, run_id: str, namespace: str,
             partition_runs: tuple[str, ...], committed_root: Path, inputs: Inputs) -> dict:
    """Select the arm's loops, join the replay output and take each loop's O'_K in SU. Returns
    {"complete": bool, "reason": str|None, "rows": [...], "left_out": [...], counts...}."""
    res = {"run_id": run_id, "namespace": namespace, "replay_file": show(replay_path), "complete": False,
           "reason": None, "rows": [], "left_out": [], "candidates": 0, "partition_check": None,
           "join": None, "cross_checks": {}}
    # The partition check: no other run lists a loop id of the arm (its replay output would be needed too).
    missing_partitions = []
    for run in partition_runs:
        if run == run_id:
            continue
        ids = partition_loops(committed_root, run, inputs)
        if ids is None:
            missing_partitions.append(run)
            continue
        hits = [i for i in ids if i.endswith(ARM_ID_SUFFIX)]
        if hits:
            raise Refused(f"run {run} lists {len(hits)} loop ids of the arm {ARM_LABEL} (ending in {ARM_ID_SUFFIX}); "
                          f"its replay output would be needed too")
    res["partition_check"] = {"runs": list(partition_runs), "missing_partition_files": missing_partitions,
                              "passed": not missing_partitions}
    if missing_partitions:
        res["reason"] = (f"the partition check cannot run: partition.json missing or without `loops` for "
                         f"{', '.join(missing_partitions)}")
        return res
    if lines is None:
        res["reason"] = "the loop reader's output is missing"
        return res
    cands = [ln for ln in lines if ln.get("run_id") == run_id and ln.get("done") is True and ln.get("arm") == ARM
             and ln.get("disclosure") == DISCLOSURE and ln.get("K") == ARM_K and is_int(ln.get("K"))
             and ln.get("proposer_label") == PROPOSER]
    res["candidates"] = len(cands)
    if not cands:
        res["reason"] = f"no done loops of {ARM_LABEL} in run {run_id} in the loop reader's output"
        return res
    bad_ns = [ln["loop_id"] for ln in cands if ln.get("namespace") != namespace]
    if bad_ns:
        raise Refused(f"{len(bad_ns)} candidate loops of run {run_id} are not in namespace {namespace!r} "
                      f"(first: {bad_ns[0]})")
    kept = []
    for ln in cands:
        R = ln.get("shadow_R")
        if not is_int(R) or R < 1:
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "no shadow sets"})
            continue
        if not finite_positive(ln.get("sigma0_ll")):
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "no sigma0"})
            continue
        kept.append(ln)
    # The join with the replay output.
    data = inputs.read(replay_path, f"replay output ({replay_path.parent.name})")
    if data is None:
        res["reason"] = f"the replay output {show(replay_path)} is missing"
        res["join"] = {"replay_lines": None, "missing": None, "mismatched": None}
        return res
    rlines, torn = parse_jsonl(data, replay_path)
    by_key: dict[tuple, list] = {}
    for r in rlines:
        by_key.setdefault((r.get("run_id"), r.get("loop_id")), []).append(r)
    missing, mismatched, joined = [], [], []
    for ln in kept:
        hits = by_key.get((ln["run_id"], ln["loop_id"]), [])
        if len(hits) == 0:
            missing.append(ln["loop_id"])
            continue
        if len(hits) > 1:
            mismatched.append(ln["loop_id"])
            continue
        r = hits[0]
        same = all(r.get(f) == ln.get(f) and type(r.get(f)) is type(ln.get(f))
                   for f in ("instance_id", "draw", "n_val", "arm", "K", "proposer_label"))
        if not same:
            mismatched.append(ln["loop_id"])
            continue
        joined.append((ln, r))
    res["join"] = {"replay_lines": len(rlines), "replay_torn_tail": torn, "joined": len(joined),
                   "missing": len(missing), "mismatched_or_duplicate": len(mismatched)}
    if missing or mismatched:
        res["reason"] = (f"the join with the replay output failed: {len(missing)} candidate loops have no line, "
                         f"{len(mismatched)} have a duplicate or mismatched line")
        return res
    read_mismatch, su_mismatch = 0, 0
    for ln, r in joined:
        entry = read_at_K((r.get("reads") or {}).get("valid") if isinstance(r.get("reads"), dict) else None, r.get("K"))
        if entry is None or entry.get("incumbent") is None:
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "no read at K"})
            continue
        op_su = entry.get("Op_K_SU")
        if not is_num(op_su) or not math.isfinite(float(op_su)):
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "no value"})
            continue
        # Cross-checks (notes only): the loop reader's read at K and su against the replay's.
        lr = read_at_K(ln.get("reads"), ln.get("K"))
        if lr is None or any(lr.get(f) != entry.get(f) for f in ("incumbent", "K_read", "truncated")):
            read_mismatch += 1
        su_lr = float(ln["sigma0_ll"]) / math.sqrt(float(ln["n_val"]))
        su_rp = r.get("su")
        if not is_num(su_rp) or abs(float(su_rp) - su_lr) > 1e-9 * max(1.0, abs(su_lr)):
            su_mismatch += 1
        res["rows"].append({
            "run_id": ln["run_id"], "loop_id": ln["loop_id"], "namespace": ln["namespace"],
            "instance_id": ln["instance_id"], "draw": ln["draw"], "n_val": ln["n_val"], "arm": ln["arm"],
            "disclosure": ln["disclosure"], "loop_K": ln["K"], "proposer_label": ln["proposer_label"],
            "su": su_rp, "K_read": entry.get("K_read"), "truncated": entry.get("truncated"),
            "incumbent": entry.get("incumbent"), "Op_SU": float(op_su)})
    res["cross_checks"] = {"loops_whose_loop_reader_read_at_K_differs_from_the_replays": read_mismatch,
                           "loops_whose_replay_su_differs_from_sigma0_over_sqrt_n": su_mismatch}
    res["complete"] = True
    return res


# ---- the real path (sheet 4.4-4.5) ---------------------------------------------------------------------------------
def load_records(folder: Path, inputs: Inputs) -> list[dict] | None:
    """proposals.jsonl sorted by `a`, checked to run 0, 1, 2, ... with no gaps; None when the file is missing."""
    path = folder / "proposals.jsonl"
    data = inputs.read(path, "raw proposals.jsonl")
    if data is None:
        return None
    recs, _torn = parse_jsonl(data, path)
    if not all(is_int(r.get("a")) for r in recs):
        raise Refused(f"{show(path)}: a record has no integer `a`")
    recs.sort(key=lambda r: r["a"])
    if [r["a"] for r in recs] != list(range(len(recs))):
        raise Refused(f"{show(path)}: the records' `a` do not run 0, 1, 2, ... without gaps")
    return recs


def load_t_ll(folder: Path, rec: dict, loop_id: str, inputs: Inputs):
    """(t_ll array, None) or (None, why) when the file is missing or unreadable. A record with no arrays_path is a
    refusal (sheet 4.4)."""
    ap = rec.get("arrays_path")
    if not isinstance(ap, str) or not ap:
        raise Refused(f"loop {loop_id}: attempt {rec.get('a')} has no arrays_path")
    path = folder / ap
    data = inputs.read(path, "raw arrays.npz")
    if data is None:
        return None, "missing"
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            t = np.asarray(z["t_ll"])
    except Exception:  # noqa: BLE001 - any failure to read the member is "unreadable"
        return None, "unreadable"
    if t.ndim != 1:
        raise Refused(f"loop {loop_id}: attempt {rec.get('a')}'s t_ll is not one-dimensional")
    return t, None


def common_mean(t: np.ndarray, M: int, loop_id: str, a) -> float:
    if t.size < M:
        raise Refused(f"loop {loop_id}: attempt {a}'s t_ll has fewer entries than the common rows M")
    return float(t[:M].astype(np.float64).mean())


def real_loop(line: dict, folder: Path, inputs: Inputs, *, real_checks: bool = True) -> dict:
    """One real loop's O'_K (sheet 4.4). Returns {"status": "ok", "row": {...}} or {"status": "left_out", "why": ...}
    or {"status": "arrays_missing", "why": ...} or {"status": "records_missing"}; refusals raise Refused.
    `real_checks=False` switches off the real-data row checks (for a unit test on SCM pilot arrays, sheet section 2)."""
    loop_id = line["loop_id"]
    recs = load_records(folder, inputs)
    if recs is None:
        return {"status": "records_missing", "why": "proposals.jsonl missing"}
    if not recs:
        raise Refused(f"loop {loop_id}: proposals.jsonl holds no record")
    r0 = recs[0]
    n = line.get("n_val")
    pool = r0.get("T_rows")
    prefix_rows, shadow_R, full_scoring = line.get("prefix_rows"), line.get("shadow_R"), line.get("full_scoring")
    if not is_int(n) or n < 1:
        raise Refused(f"loop {loop_id}: n_val is not a positive integer")
    if not is_int(pool) or pool < 1:
        raise Refused(f"loop {loop_id}: index 0's T_rows is not a positive integer")
    if full_scoring == "all":
        M = pool
    else:
        if not is_int(prefix_rows) or not is_int(shadow_R):
            raise Refused(f"loop {loop_id}: prefix_rows or shadow_R is not an integer")
        M = max(prefix_rows, shadow_R * n)
    if real_checks:
        failed = []
        if shadow_R != 0 or not is_int(shadow_R):
            failed.append("shadow_R is not zero")
        if not is_int(prefix_rows) or prefix_rows != min(pool, max(PREFIX_FLOOR, PREFIX_PER_N * n)):
            failed.append("prefix_rows is not min(pool, max(200,000, 30 x n))")
        if not M <= pool:
            failed.append("the common rows exceed the pool")
        if full_scoring != "all" and not M < pool:
            failed.append("a prefix-scored loop's common rows are not fewer than the pool")
        if not M >= POOL_FLOOR:
            failed.append("the common rows are fewer than 35,000")
        if failed:
            raise Refused(f"loop {loop_id}: row check failed: {'; '.join(failed)}")
    entry = read_at_K(line.get("reads"), line.get("K"))
    if entry is None or entry.get("incumbent") is None:
        return {"status": "left_out", "why": "no read at K"}
    sigma0 = line.get("sigma0_ll")
    if not finite_positive(sigma0):
        return {"status": "left_out", "why": "no sigma0"}
    if r0.get("V2_ll") is None or r0.get("T_ll") is None:
        return {"status": "left_out", "why": "index 0 has no V′ or T"}
    inc = entry["incumbent"]
    if not is_int(inc) or not 0 <= inc < len(recs):
        raise Refused(f"loop {loop_id}: the read's incumbent is not an attempt of the loop")
    rK = recs[inc]
    if rK.get("V2_ll") is None:
        raise Refused(f"loop {loop_id}: the incumbent's record has no V2_ll")
    if not is_num(r0["V2_ll"]) or not is_num(rK["V2_ll"]):
        raise Refused(f"loop {loop_id}: a V2_ll is not a number")
    t0, why0 = load_t_ll(folder, r0, loop_id, inputs)
    tK, whyK = (t0, why0) if inc == 0 else load_t_ll(folder, rK, loop_id, inputs)
    if why0 is not None or whyK is not None:
        whys = sorted({w for w in (why0, whyK) if w})
        return {"status": "arrays_missing", "why": f"arrays.npz {'/'.join(whys)}"}
    T0 = common_mean(t0, M, loop_id, 0)
    TK = T0 if inc == 0 else common_mean(tK, M, loop_id, inc)
    V2_0, V2_K = float(r0["V2_ll"]), float(rK["V2_ll"])
    op = (V2_0 - T0) - (V2_K - TK)
    su = float(sigma0) / math.sqrt(float(n))
    row = {"run_id": line["run_id"], "loop_id": loop_id, "namespace": line.get("namespace"),
           "instance_id": line.get("instance_id"), "draw": line.get("draw"), "n_val": n, "arm": line.get("arm"),
           "disclosure": line.get("disclosure"), "loop_K": line.get("K"),
           "proposer_label": line.get("proposer_label"), "su": su, "K_read": entry.get("K_read"),
           "truncated": entry.get("truncated"), "incumbent": inc, "Op_SU": op / su,
           "pool_rows": pool, "M_common": M, "n_over_M": n / M, "T0_common": T0, "TK_common": TK,
           "V2_0": V2_0, "V2_K": V2_K, "Op": op}
    return {"status": "ok", "row": row}


def read_exclusions(path: Path, inputs: Inputs) -> list[tuple[str, str]] | None:
    """One run_id/loop_id per line; text after # is a comment; blank lines skipped; other than one '/' refused."""
    data = inputs.read(path, "exclusion list")
    if data is None:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{show(path)} is not UTF-8 text") from None
    out = []
    for i, raw in enumerate(text.splitlines(), 1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        if body.count("/") != 1:
            raise Refused(f"{show(path)} line {i}: not exactly one '/' (want run_id/loop_id)")
        run, loop = (s.strip() for s in body.split("/"))
        out.append((run, loop))
    return out


def real_path(lines: list[dict] | None, *, raw_root: Path, committed_root: Path, exclusions_path: Path,
              inputs: Inputs) -> dict:
    res = {"run_id": REAL_RUN, "complete": False, "reason": None, "rows": [], "left_out": [], "lines": 0,
           "selected": 0, "online_check": None, "exclusions": None, "science_hashes": [],
           "science_hash_expected": SCIENCE_HASH_EXPECTED, "arrays_missing": [], "records_missing": [],
           "other_arm_labels": 0, "coverage": None}
    reasons = []
    # m3-real-online holds the gated arms only (sheet 4.5).
    online_ids = partition_loops(committed_root, REAL_ONLINE_RUN, inputs)
    if online_ids is None:
        res["online_check"] = {"passed": False, "why": "partition.json missing or without `loops`"}
        reasons.append(f"the {REAL_ONLINE_RUN} check cannot run (its partition.json is missing)")
    else:
        hits = [i for i in online_ids if i.endswith(ARM_ID_SUFFIX)]
        res["online_check"] = {"passed": not hits, "arm_loop_ids_found": len(hits)}
        if hits:
            reasons.append(f"{REAL_ONLINE_RUN} lists {len(hits)} loop ids of {ARM_LABEL}, which this program does "
                           f"not read")
    if lines is None:
        res["reason"] = "; ".join(reasons + ["the loop reader's output is missing"])
        return res
    rlines = [ln for ln in lines if ln.get("run_id") == REAL_RUN]
    res["lines"] = len(rlines)
    if not rlines:
        res["reason"] = "; ".join(reasons + [f"no {REAL_RUN} lines in the loop reader's output"])
        return res
    bad_ns = [ln["loop_id"] for ln in rlines if ln.get("namespace") != REAL_NAMESPACE]
    if bad_ns:
        raise Refused(f"{len(bad_ns)} lines of run {REAL_RUN} are not in namespace {REAL_NAMESPACE!r} "
                      f"(first: {bad_ns[0]})")
    excl = read_exclusions(exclusions_path, inputs)
    if excl is None:
        res["exclusions"] = {"file": show(exclusions_path), "present": False}
        res["reason"] = "; ".join(reasons + [f"the exclusion list {show(exclusions_path)} is missing"])
        return res
    started = {(ln["run_id"], ln["loop_id"]) for ln in rlines}
    for key in excl:
        if key not in started:
            raise Refused(f"the exclusion list names {key[0]}/{key[1]}, which is not among the started loops of "
                          f"{REAL_RUN}")
    excluded = set(excl)
    res["exclusions"] = {"file": show(exclusions_path), "present": True, "entries": len(excl)}
    selected = []
    for ln in rlines:
        if (ln["run_id"], ln["loop_id"]) in excluded:
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"),
                                    "why": "on the exclusion list"})
        elif ln.get("done") is not True:
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "not done"})
        elif ln.get("arm") != ARM:
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": "arm is not F1"})
        else:
            selected.append(ln)
    res["selected"] = len(selected)
    # One loop per arm label and V' set (PREREG.md:1742).
    seen: dict[tuple, str] = {}
    for ln in selected:
        key = (arm_label(ln), ln.get("namespace"), ln.get("instance_id"), ln.get("draw"), ln.get("n_val"))
        if key in seen:
            raise Refused(f"two loops of one arm label on one V' set: {seen[key]} and {ln['loop_id']}")
        seen[key] = ln["loop_id"]
    res["science_hashes"] = sorted({str(ln.get("science_hash")) for ln in selected})
    res["science_hash_matches_expected"] = res["science_hashes"] == [SCIENCE_HASH_EXPECTED]
    # Per loop (4.4): row checks on every selected loop, then the read, sigma0, index 0 and the arrays.
    pending_sets = []  # the arm's loops that pass every check before the arrays (for coverage)
    for ln in selected:
        folder = raw_root / REAL_RUN / "loops" / ln["loop_id"]
        out = real_loop(ln, folder, inputs)
        luna = arm_label(ln) == ARM_LABEL
        if not luna:
            res["other_arm_labels"] += 1
        if out["status"] == "left_out":
            res["left_out"].append({"loop_id": ln["loop_id"], "n_val": ln.get("n_val"), "why": out["why"]})
            continue
        if out["status"] == "records_missing":
            res["records_missing"].append(ln["loop_id"])
            continue
        if luna:
            pending_sets.append((ln.get("namespace"), ln.get("instance_id"), ln.get("draw"), ln.get("n_val")))
        if out["status"] == "arrays_missing":
            res["arrays_missing"].append({"loop_id": ln["loop_id"], "why": out["why"]})
            continue
        if luna:
            res["rows"].append(out["row"])
    res["coverage"] = coverage(pending_sets)
    if res["records_missing"]:
        reasons.append(f"raw proposals.jsonl missing for {len(res['records_missing'])} of {len(selected)} selected "
                       f"loops (inputs only on the machine that holds the run's records)")
    if res["arrays_missing"]:
        reasons.append(f"arrays.npz missing or unreadable for {len(res['arrays_missing'])} of {len(selected)} "
                       f"selected loops (the run's arrays exist only on the 285H)")
    if reasons:
        res["reason"] = "; ".join(reasons)
        return res
    res["complete"] = True
    return res


def coverage(set_keys: list[tuple]) -> dict:
    """The arm's V' sets per (dataset, n) against the design (6 datasets x draws 0-9 x n in {200, 2,000})."""
    present = {(k[1], k[2], k[3]) for k in set_keys}
    per = {}
    missing = []
    for ds in DESIGN_DATASETS:
        for n in DESIGN_NS:
            draws = sorted(d for (i, d, nn) in present if i == ds and nn == n and d in DESIGN_DRAWS)
            per[f"{ds}/n{n}"] = len(draws)
            for d in DESIGN_DRAWS:
                if d not in draws:
                    missing.append(f"{ds}/d{d}/n{n}")
    outside = sorted(f"{i}/d{d}/n{n}" for (i, d, n) in present
                     if i not in DESIGN_DATASETS or d not in DESIGN_DRAWS or n not in DESIGN_NS)
    return {"sets_per_dataset_n": per, "design_cells": len(DESIGN_DATASETS) * len(DESIGN_DRAWS) * len(DESIGN_NS),
            "cells_with_no_set": missing, "sets_outside_the_design": outside}


# ---- git and the run -----------------------------------------------------------------------------------------------
def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    head = run("rev-parse", "HEAD")
    tracked = run("status", "--porcelain", "--untracked-files=no")
    module = run("status", "--porcelain", "--", "analysis/rederive/vprime.py")
    return {"commit": head.strip() if head else None,
            "dirty": (bool(tracked.strip()) if tracked is not None else None),
            "module_status": (module.strip() or "clean") if module is not None else None}


def load_loops_file(path: Path, inputs: Inputs) -> tuple[list[dict] | None, bool]:
    data = inputs.read(path, "loop reader output (loops.jsonl)")
    if data is None:
        return None, False
    return parse_jsonl(data, path)


def counts_by_reason(left_out: list[dict]) -> dict:
    out: dict[str, int] = {}
    for x in left_out:
        out[x["why"]] = out.get(x["why"], 0) + 1
    return out


def main(argv: list[str] | None = None) -> int:
    t_wall, t_cpu, started = time.time(), time.process_time(), utc_now()
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.vprime", description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops-file", default=None, help="default DIR/../loops/loops.jsonl")
    ap.add_argument("--replay-root", default=None, help="default DIR/../replay")
    ap.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--committed-root", default=DEFAULT_COMMITTED_ROOT)
    ap.add_argument("--exclude-loops", default=DEFAULT_EXCLUSIONS)
    ap.add_argument("--trial-pilot", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if (out / "values.json").exists():
        print(f"refused: {show(out / 'values.json')} already exists", file=sys.stderr)
        return 2
    loops_file = Path(args.loops_file) if args.loops_file else Path(os.path.normpath(out / ".." / "loops" /
                                                                                     "loops.jsonl"))
    replay_root = Path(args.replay_root) if args.replay_root else Path(os.path.normpath(out / ".." / "replay"))
    raw_root, committed_root = Path(args.raw_root), Path(args.committed_root)
    exclusions = Path(args.exclude_loops)
    inputs = Inputs()
    meta: dict = {"unit": UNIT, "sheet": SHEET, "git": git_state(),
                  "command": [Path(sys.executable).name, "-m", "analysis.rederive.vprime",
                              *(sys.argv[1:] if argv is None else argv)],
                  "started_utc": started, "python": platform.python_version(), "numpy": np.__version__,
                  "single_threaded": {"thread_env_set_to_1": True,
                                      "numpy_loaded_before_thread_settings": _NUMPY_LOADED_BEFORE_THREAD_SETTINGS},
                  "mode": "trial-pilot" if args.trial_pilot else "official",
                  "roots": {"out": show(out), "loops_file": show(loops_file), "replay_root": show(replay_root),
                            "raw_root": show(raw_root), "committed_root": show(committed_root),
                            "exclude_loops": show(exclusions)},
                  "bootstrap": {"B": B, "generator": "numpy default_rng(SeedSequence([20261016, crc32(p1), "
                                                     "crc32(p2)]))", "seed_scheme": "reproduced"}}
    values: dict = {}
    notes: dict = {}
    not_computed: dict = {}
    out_lines: list[dict] = []
    trial_obj = None
    try:
        pins = pin_check(committed_root, exclusions, inputs)
        meta["pins"] = pins
        meta["pin_mismatches"] = sum(1 for p in pins if not p["match"])
        lines, torn = load_loops_file(loops_file, inputs)
        meta["loops_file"] = {"path": show(loops_file), "present": lines is not None,
                              "lines": None if lines is None else len(lines), "torn_tail": torn}
        if args.trial_pilot:
            replay_path = replay_root / TRIAL_RUN / "replay_loops.jsonl"
            scm = scm_path(lines, replay_path, run_id=TRIAL_RUN, namespace=TRIAL_NAMESPACE,
                           partition_runs=TRIAL_PARTITION_RUNS, committed_root=committed_root, inputs=inputs)
            by_n = {}
            if scm["complete"]:
                sets = build_sets(scm["rows"])
                for n in sorted({k[3] for k in sets}):
                    rd = per_n_reading(sets, n, SCM_SEED_PART)
                    by_n[str(n)] = {"sets": rd["sets"], "instances": rd["instances"], "loops": rd["loops"],
                                    "mean": rd["mean"], "se": rd["se"], "ci95": rd["ci95"],
                                    "mdd_here": rd["mdd_here"], "truncated_reads": rd["truncated_reads"],
                                    "seed_string": rd["seed_string"], "B": B,
                                    "replicates_defined": rd["replicates_defined"],
                                    "replicates_dropped": rd["replicates_dropped"], "no_se_reason": rd["no_se_reason"]}
                out_lines = list(scm["rows"])
            trial_obj = {"unit": UNIT, "mode": "trial-pilot", "run_id": TRIAL_RUN, "arm": ARM_LABEL,
                         "complete": scm["complete"], "reason": scm["reason"], "by_n": by_n,
                         "left_out": scm["left_out"]}
            for t in ALL_TOKENS:
                not_computed[t] = "trial mode"
            meta["paths"] = {"trial": summarize_path(scm)}
        else:
            # C07, SCM
            replay_path = replay_root / REPLAY_NAME / "replay_loops.jsonl"
            scm = scm_path(lines, replay_path, run_id=SCM_RUN, namespace=SCM_NAMESPACE,
                           partition_runs=SCM_PARTITION_RUNS, committed_root=committed_root, inputs=inputs)
            if scm["complete"]:
                sets = build_sets(scm["rows"])
                extra_ns = sorted({k[3] for k in sets} - set(SCM_NS))
                for n in SCM_NS:
                    rd = per_n_reading(sets, n, SCM_SEED_PART)
                    fill_tokens(scm_token_ids(n), rd, values, not_computed, f"SCM n = {n}")
                    lo = [x for x in scm["left_out"] if x.get("n_val") == n]
                    notes[f"C07.e_{n}"] = reading_note(rd, f"SCM {ARM_LABEL}, n = {n}", lo)
                if extra_ns:
                    notes["C07.e_200"] += f"; V' sets at n outside {list(SCM_NS)}: {extra_ns} (no token)"
                out_lines.extend(scm["rows"])
            else:
                for t in C07_TOKENS:
                    not_computed[t] = f"C07 inputs incomplete: {scm['reason']}"
                notes["C07.e_200"] = (f"C07 not computed: {scm['reason']}; candidates {scm['candidates']}; "
                                      f"left out before the join {len(scm['left_out'])}")
            # C08, real
            real = real_path(lines, raw_root=raw_root, committed_root=committed_root, exclusions_path=exclusions,
                             inputs=inputs)
            cov = real.get("coverage")
            if real["complete"]:
                sets = build_sets(real["rows"])
                for n in REAL_NS:
                    rd = per_n_reading(sets, n, REAL_SEED_PART)
                    fill_tokens(real_token_ids(n), rd, values, not_computed, f"real n = {n}")
                    lo = [x for x in real["left_out"] if x.get("n_val") == n]
                    miss = [c for c in cov["cells_with_no_set"] if c.endswith(f"/n{n}")]
                    notes[f"C08.e_{n}"] = reading_note(
                        rd, f"real {ARM_LABEL}, n = {n}", lo,
                        f"design cells with no set at this n: {len(miss)}" + (f" ({', '.join(miss)})" if miss else ""))
                prd = pooled_reading(sets)
                fill_tokens(["C08.pool", "C08.pool_se"], prd, values, not_computed, "real, pooled over n")
                if prd["mean"] is not None:
                    values["C08.datasets"] = prd["datasets"]
                else:
                    not_computed["C08.datasets"] = "no cells"
                notes["C08.pool"] = reading_note(
                    prd, f"real {ARM_LABEL}, pooled over n", real["left_out"],
                    f"design cells with no set: {len(cov['cells_with_no_set'])}"
                    + (f" ({', '.join(cov['cells_with_no_set'])})" if cov["cells_with_no_set"] else "")
                    + f"; largest n / M {max(r['n_over_M'] for r in real['rows']) if real['rows'] else None}")
                notes["C08.datasets"] = "distinct instance_id values among the pooled reading's cells"
                out_lines.extend(real["rows"])
            else:
                for t in C08_TOKENS:
                    not_computed[t] = f"C08 inputs incomplete: {real['reason']}"
                cov_text = ""
                if cov is not None:
                    cov_text = (f"; coverage of the loops that passed every check before the arrays: design cells "
                                f"with no set {len(cov['cells_with_no_set'])} of {cov['design_cells']}")
                notes["C08.e_200"] = (f"C08 not computed: {real['reason']}; lines {real['lines']}, selected "
                                      f"{real['selected']}, left out {len(real['left_out'])}" + cov_text)
            meta["paths"] = {"C07": summarize_path(scm), "C08": summarize_real(real)}
    except Refused as e:
        meta["refused"] = str(e)
        meta["ended_utc"] = utc_now()
        meta["cpu_seconds"] = time.process_time() - t_cpu
        meta["wall_seconds"] = time.time() - t_wall
        meta["inputs"] = inputs.listing()
        write_bytes(out / "meta.json", dump_pretty(meta))
        print(f"refused: {e}", file=sys.stderr)
        print(f"wrote {show(out / 'meta.json')} (no values.json)")
        return 2

    missing_ids = [t for t in ALL_TOKENS if t not in values and t not in not_computed]
    if missing_ids:  # every token must be in one of the two maps
        for t in missing_ids:
            not_computed[t] = "internal: no value and no reason"
    values_obj = {"unit": UNIT, "values": {t: values[t] for t in ALL_TOKENS if t in values},
                  "notes": notes, "not_computed": {t: not_computed[t] for t in ALL_TOKENS if t in not_computed},
                  "seed_scheme": "reproduced", "se": {}}
    outputs = {}
    outputs["values.json"] = write_bytes(out / "values.json", dump_pretty(values_obj))
    outputs["loops.jsonl"] = write_bytes(out / "loops.jsonl", b"".join(dump_line(r) for r in out_lines))
    if trial_obj is not None:
        outputs["trial_pilot.json"] = write_bytes(out / "trial_pilot.json", dump_pretty(trial_obj))
    meta["outputs"] = {k: {"path": show(out / k), "sha256": v} for k, v in outputs.items()}
    meta["inputs"] = inputs.listing()
    meta["ended_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t_cpu
    meta["wall_seconds"] = time.time() - t_wall
    meta["tokens"] = {"values": len(values_obj["values"]), "not_computed": len(values_obj["not_computed"])}
    write_bytes(out / "meta.json", dump_pretty(meta))

    # Console: counts, paths and sha256s only.
    print(f"pins checked {len(meta['pins'])}, mismatches {meta['pin_mismatches']}")
    for name, p in meta["paths"].items():
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in p.items() if isinstance(v, (int, bool))))
        if p.get("reason"):
            print(f"{name}: not computed: {p['reason']}")
    print(f"tokens with a value {meta['tokens']['values']}, not computed {meta['tokens']['not_computed']}")
    print(f"inputs read {len(meta['inputs'])}")
    for k, v in outputs.items():
        print(f"wrote {show(out / k)} sha256 {v}")
    print(f"wrote {show(out / 'meta.json')}")
    return 0


def summarize_path(res: dict) -> dict:
    return {"complete": res["complete"], "reason": res["reason"], "candidates": res["candidates"],
            "used": len(res["rows"]), "left_out": len(res["left_out"]),
            "left_out_by_reason": counts_by_reason(res["left_out"]), "left_out_loops": res["left_out"],
            "partition_check": res["partition_check"], "join": res["join"], "cross_checks": res["cross_checks"],
            "replay_file": res["replay_file"]}


def summarize_real(res: dict) -> dict:
    return {"complete": res["complete"], "reason": res["reason"], "lines": res["lines"],
            "selected": res["selected"], "used": len(res["rows"]), "left_out": len(res["left_out"]),
            "left_out_by_reason": counts_by_reason(res["left_out"]), "left_out_loops": res["left_out"],
            "arrays_missing": len(res["arrays_missing"]), "arrays_missing_loops": res["arrays_missing"],
            "records_missing": len(res["records_missing"]), "other_arm_labels": res["other_arm_labels"],
            "online_check": res["online_check"], "exclusions": res["exclusions"],
            "science_hashes": res["science_hashes"], "science_hash_expected": res["science_hash_expected"],
            "science_hash_matches_expected": res.get("science_hash_matches_expected"),
            "coverage": res["coverage"]}


if __name__ == "__main__":
    sys.exit(main())
