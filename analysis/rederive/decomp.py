"""H5's decomposition of optimism and the LLM's own tailoring (group `decomp`), written blind from its sheet,
`docs/rederive/decomp.md`.

Two calls, each over the shared replay program's output (`analysis/rederive/replay.py`, `docs/rederive/replay.md`):

* **boot** (sheet 4.2-4.7), over ``--boot-replays``: per boot arm label, read K (10, 30, 100, 300) and n (each
  ``n_val`` and n = all), the mean over loops of ``A_K_SU``, ``S_K_SU`` and ``O_K_common_SU`` (and of S_K - A_K at
  K = 10 and 30), and the adaptive share sum(A_K) / sum(O_K_common), each with a percentile two-stage cluster
  bootstrap 95% interval (sheet section 6); and C2's "~ 0" check copied from the ``--c2-replay`` replay's summary,
  recomputed from its lines as a consistency check;
* **tailoring** (sheet 4.8-4.10), over ``--tailoring-replays``: the paired difference A_K(agent) - A_K(C5) on shared
  cell-ns, per (setting, agent variant, C5 variant), read K and n, with its bootstrap interval and pair counts; and the
  ratio of the C5 and agent median ``sd_dV_over_sigma0`` from the replay's paired calibration table.

Command (sheet section 8)::

    uv run python -m analysis.rederive.decomp --out DIR [--replay-out DIR_R]
        [--boot-replays NAME[,NAME...]] [--tailoring-replays NAME[,NAME...]] [--c2-replay NAME]
        [--replay-dir NAME=PATH ...] [--assume-namespace NS] [--B 2000] [--candidates valid]

Outputs: ``DIR/values.json`` (every token of sheet section 5 in exactly one of ``values`` and ``not_computed``), the
diagnostics ``DIR/boot_rows.jsonl``, ``DIR/tailoring_rows.jsonl`` and ``DIR/calibration.jsonl``, and ``DIR/meta.json``.
The console shows only counts, paths and sha256s. A refused call prints one ``refused: <reason>`` line on stderr; its
tokens are "not computed", the other call still runs, and the exit code is 2. Otherwise the exit code is 0.
"""

from __future__ import annotations

import os

# single-threaded (sheet section 8): set before numpy loads
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "decomp"
MODULE_PATH = "analysis/rederive/decomp.py"

# settings (sheet 3.1, 4.2, 6.2, 6.4)
BASE_SEED = 20261016
LEVEL = 0.95
BOOT_READ_KS = (10, 30, 100, 300)
SMA_READ_KS = (10, 30)
SE_REL_FLOOR = 1e-12
AGREE_TOL = 1e-9
CANDIDATE_SETS = ("valid", "valid+impure", "valid+completion", "all_scored")
GATED_RUNS = ("m3-online-confirmation", "m3-real-online")
GATED_ARMS = ("F1-fresh-seed", "F1-train-cv")
FEEDBACK_ARMS = ("F1", "F0", "F3")
AGENT_KINDS = ("llm", "scripted")
C5_KIND = "c5"

DEFAULT_BOOT_REPLAYS = "f1-controls,c3r-2k-20k,f0f3,k300,d2,glm"
DEFAULT_TAILORING_REPLAYS = "f1-controls,f0f3"
DEFAULT_C2_REPLAY = "f1-controls"

LINES_NAME = "replay_loops.jsonl"
SUMMARY_NAME = "replay_summary.json"
OUTPUT_NAMES = ("values.json", "boot_rows.jsonl", "tailoring_rows.jsonl", "calibration.jsonl", "meta.json")

# the original's inputs (sheet 3.3): never opened, recorded beside the sha256 of the file read in their place
ORIGINAL_PINS: dict[str, dict[str, str]] = {
    "f1-controls": {"replay_loops.jsonl": "f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636",
                    "replay.json": "9870ccba8a6612903fe990a289e1d633c7b7a3c5af4976b124d9cc21ed78dc9b"},
    "c3r-2k-20k": {"replay_loops.jsonl": "46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc",
                   "replay.json": "a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d"},
    "f0f3": {"replay_loops.jsonl": "5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da",
             "replay.json": "711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6"},
    "k300": {"replay_loops.jsonl": "9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a",
             "replay.json": "02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44"},
    "d2": {"replay_loops.jsonl": "3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86",
           "replay.json": "36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e"},
    "glm": {"replay_loops.jsonl": "dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193",
            "replay.json": "3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97"},
}
ORIGINAL_RECORD = {
    "runs": ["m4-decomp-boot-20261129", "m4-tailoring-20261129"],
    "git_commit": "64463eac4b76cb493c2d0899ac2612e42febc691",
    "prereg_sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    "python": "3.12.15", "numpy": "2.5.3", "scipy": "1.18.1",
    "module_sha256": "fe579c6d9bbfe08fb26bd2fae89ced589c81201e90e60b150c55905c265741ac",
    "original_replay_folder": "results/raw/m4-decomp/m4-decomp-20261129/<replay> (285H; never opened)",
}

# reasons for "not computed" (sheet section 8)
R_ROW_ABSENT = "row has no loops"
R_NO_POINT = "no point"
R_NO_INTERVAL = "no interval (fewer than 2 units or replicates that do not vary)"
R_INF = "interval end infinite"
R_NO_MATCH = "no matching entry"
R_RATIO = "ratio undefined"


class Refusal(Exception):
    """A refusal of one call (sheet 4.1, 4.8, 4.9): named reason, no value."""


# small helpers ---------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def show(path) -> str:
    """A path for meta.json and the console: relative to the working folder where possible, forward slashes."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def clean(obj):
    """JSON-ready copy: numpy scalars to Python, a non-finite float to null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def write_lf(path: Path, text: str) -> str:
    """Write text with LF line endings (bytes); returns the file's sha256."""
    data = text.encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


def dump_json(obj) -> str:
    return json.dumps(clean(obj), indent=1, allow_nan=False) + "\n"


def dump_line(obj) -> str:
    return json.dumps(clean(obj), separators=(",", ":"), allow_nan=False) + "\n"


def dedup(seq) -> list:
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def num(x) -> float | None:
    """A finite number as float, else None (absent, null, a bool, text or not finite read as null; sheet 4.2)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        tracked = git("status", "--porcelain", "--untracked-files=no")
        module = git("status", "--porcelain", "--", MODULE_PATH).strip()
        return {"git_commit": commit, "git_dirty": bool(tracked.strip()),
                "module_git_status": module[:2] if module else "committed, unchanged"}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None, "module_git_status": None}


# seeds and the two-stage draw (sheet 6.2-6.3; docs/g3-interface.md section 6.1-6.2) -------------------------------
def seed_string(parts) -> str:
    return "/".join([str(BASE_SEED), *[str(p) for p in parts]])


def generator(parts) -> np.random.Generator:
    words = [BASE_SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(words))


def multiplicities(unit_instances: list, B: int, gen: np.random.Generator) -> np.ndarray:
    """The (B, U) multiplicity matrix: instance groups in order of the label's first appearance among the units; per
    replicate, the groups are drawn with ``G.integers(0, I, I)`` (none when I is one), then within each drawn group
    in turn the positions with ``G.integers(0, s, s)``."""
    order: dict = {}
    for i, inst in enumerate(unit_instances):
        order.setdefault(inst, []).append(i)
    groups = [np.asarray(v, dtype=np.int64) for v in order.values()]
    sizes = [int(g.size) for g in groups]
    n_groups = len(groups)
    n_units = len(unit_instances)
    W = np.zeros((B, n_units), dtype=np.int64)
    for b in range(B):
        drawn = [0] if n_groups == 1 else gen.integers(0, n_groups, n_groups)
        picks = []
        for gi in drawn:
            gi = int(gi)
            s = sizes[gi]
            pos = gen.integers(0, s, s)
            picks.append(groups[gi][pos])
        W[b] = np.bincount(np.concatenate(picks), minlength=n_units)
    return W


def units_of(keys_cell: list, instances: list, by: str) -> tuple[np.ndarray, list]:
    """Unit index per kept row (or pair) and each unit's instance, units numbered in order of first appearance."""
    if by == "loop":
        return np.arange(len(instances), dtype=np.int64), list(instances)
    index: dict = {}
    unit_inst: list = []
    unit_of = []
    for key, inst in zip(keys_cell, instances):
        if key not in index:
            index[key] = len(index)
            unit_inst.append(inst)
        unit_of.append(index[key])
    return np.asarray(unit_of, dtype=np.int64), unit_inst


def quantile_inf(values: np.ndarray, q: float) -> float:
    """numpy's linear quantile on sorted values, with infinities kept as docs/g3-interface.md section 6.4 says."""
    s = np.sort(values)
    n = s.size
    h = (n - 1) * q
    i = int(math.floor(h))
    f = h - i
    if i + 1 >= n:
        return float(s[n - 1])
    a, b = float(s[i]), float(s[i + 1])
    if f == 0 or a == b:
        return a
    if math.isinf(a):
        return a
    if math.isinf(b):
        return b
    return a + f * (b - a)


def se_and_interval(defined: np.ndarray, n_undefined: int, n_units: int, scale: float, rule: str):
    """Sheet 4.6 and 6.4: SE (ddof 1) of the defined replicates when it exists, then the percentile interval."""
    if n_units < 2 or defined.size < 2:
        return None, None, None
    sd = float(np.std(defined, ddof=1))
    if not (sd > SE_REL_FLOOR * max(1.0, scale)):
        return None, None, None
    q = (1.0 - LEVEL) / 2.0
    if rule == "drop" or n_undefined == 0:
        lo = float(np.quantile(defined, q))
        hi = float(np.quantile(defined, 1.0 - q))
    else:  # "against": an undefined replicate is -inf for the low end and +inf for the high end, N = B
        lo = quantile_inf(np.concatenate([defined, np.full(n_undefined, -np.inf)]), q)
        hi = quantile_inf(np.concatenate([defined, np.full(n_undefined, np.inf)]), 1.0 - q)
    return sd, lo, hi


def empty_reading(parts) -> dict:
    return {"point": None, "lo": None, "hi": None, "se": None, "undefined": None, "kept": 0, "units": 0,
            "seed_string": seed_string(parts), "replicates_drawn": False}


def mean_reading(values: list, cells: list, instances: list, by: str, parts, B: int, rule: str = "drop") -> dict:
    """A weighted-mean reading (sheet 4.4 and 4.9): point = plain mean; replicate b = sum w v / sum w."""
    if not values:
        return empty_reading(parts)
    v = np.asarray(values, dtype=np.float64)
    point = math.fsum(values) / len(values)
    unit_of, unit_inst = units_of(cells, instances, by)
    W = multiplicities(unit_inst, B, generator(parts))
    Wr = W[:, unit_of].astype(np.float64)
    den = Wr.sum(axis=1)
    numer = Wr @ v
    ok = den > 0
    reps = np.full(B, np.nan)
    reps[ok] = numer[ok] / den[ok]
    defined = reps[ok]
    n_undef = int(B - defined.size)
    scale = max(abs(x) for x in values)
    se, lo, hi = se_and_interval(defined, n_undef, len(unit_inst), scale, rule)
    return {"point": point, "lo": lo, "hi": hi, "se": se, "undefined": n_undef, "kept": len(values),
            "units": len(unit_inst), "seed_string": seed_string(parts), "replicates_drawn": True}


def share_reading(nums: list, dens: list, cells: list, instances: list, by: str, parts, B: int) -> dict:
    """The adaptive share (sheet 4.5): ratio of sums; replicate undefined when sum w den <= 0 (rule "drop")."""
    if not nums:
        return empty_reading(parts)
    sden = math.fsum(dens)
    point = math.fsum(nums) / sden if sden > 0 else None
    a = np.asarray(nums, dtype=np.float64)
    o = np.asarray(dens, dtype=np.float64)
    unit_of, unit_inst = units_of(cells, instances, by)
    W = multiplicities(unit_inst, B, generator(parts))
    Wr = W[:, unit_of].astype(np.float64)
    rn = Wr @ a
    rd = Wr @ o
    ok = rd > 0
    defined = rn[ok] / rd[ok]
    n_undef = int(B - defined.size)
    scale = 0.0
    if point is not None:
        scale = abs(point)
    if defined.size:
        scale = max(scale, float(np.max(np.abs(defined))))
    se, lo, hi = se_and_interval(defined, n_undef, len(unit_inst), scale, "drop")
    return {"point": point, "lo": lo, "hi": hi, "se": se, "undefined": n_undef, "kept": len(nums),
            "units": len(unit_inst), "seed_string": seed_string(parts), "replicates_drawn": True}


# reading the replay program's output (sheet 3.1-3.2, 4.1) --------------------------------------------------------
class ReplayMeta:
    """The replay program's DIR_R/meta.json: its git commit, each replay's completeness, each output's sha256."""

    def __init__(self, dir_r: Path):
        self.path = dir_r / "meta.json"
        self.present = self.path.is_file()
        self.sha256 = None
        self.data: dict = {}
        self.outputs: dict[str, str] = {}
        if self.present:
            raw = self.path.read_bytes()
            self.sha256 = sha256_bytes(raw)
            try:
                self.data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.data = {"_damaged": True}
            for key, sha in (self.data.get("outputs") or {}).items():
                for base in (Path.cwd(), REPO_ROOT):
                    p = Path(key)
                    p = p if p.is_absolute() else base / p
                    self.outputs.setdefault(str(p.resolve()).lower() if os.name == "nt" else str(p.resolve()), sha)

    def info(self) -> dict:
        return {"path": show(self.path), "present": self.present, "sha256": self.sha256,
                "git_commit": self.data.get("git_commit"), "git_dirty": self.data.get("git_dirty"),
                "unit": self.data.get("unit"), "damaged": bool(self.data.get("_damaged"))}

    def listed_sha(self, path: Path) -> str | None:
        key = str(path.resolve())
        return self.outputs.get(key.lower() if os.name == "nt" else key)

    def replay_entry(self, name: str) -> dict | None:
        reps = self.data.get("replays")
        if isinstance(reps, dict) and isinstance(reps.get(name), dict):
            return reps[name]
        return None


class Inputs:
    """Loads each named replay once (lines, summary, namespace, file checks); a refusal is kept and re-raised for every
    call that names the replay."""

    def __init__(self, args, rmeta: ReplayMeta):
        self.args = args
        self.rmeta = rmeta
        self.dir_r = Path(args.replay_out)
        self.overrides: dict[str, Path] = dict(args.replay_dir_map)
        self.cache: dict[str, dict | Refusal] = {}
        self.records: dict[str, dict] = {}

    def folder(self, name: str) -> Path:
        return self.overrides.get(name, self.dir_r / name)

    def _file_record(self, name: str, path: Path, kind: str) -> dict:
        raw = path.read_bytes()
        sha = sha256_bytes(raw)
        lines = raw.count(b"\n") + (0 if raw.endswith(b"\n") or not raw else 1)
        listed = self.rmeta.listed_sha(path)
        check = "unlisted" if listed is None else ("ok" if listed == sha else "differs")
        pin_name = "replay_loops.jsonl" if kind == "lines" else "replay.json"
        return {"path": show(path), "sha256": sha, "lines": lines, "replay_meta_check": check,
                "original_pin": {"file": pin_name, "sha256": ORIGINAL_PINS.get(name, {}).get(pin_name)},
                "_raw": raw}

    def load(self, name: str) -> dict:
        if name in self.cache:
            hit = self.cache[name]
            if isinstance(hit, Refusal):
                raise hit
            return hit
        try:
            data = self._load(name)
        except Refusal as exc:
            self.cache[name] = exc
            raise
        self.cache[name] = data
        return data

    def _load(self, name: str) -> dict:
        folder = self.folder(name)
        overridden = name in self.overrides
        rec: dict = {"name": name, "folder": show(folder), "replay_dir_override": overridden, "files": {}}
        self.records[name] = rec
        entry = self.rmeta.replay_entry(name)
        if overridden:
            rec["replay_meta_complete"] = "not applied (--replay-dir)"
        elif entry is None:
            rec["replay_meta_complete"] = "not in replay meta" if self.rmeta.present else "no replay meta"
        else:
            rec["replay_meta_complete"] = bool(entry.get("complete") is True)
            if entry.get("complete") is not True:
                rec["refusal"] = "marked incomplete in the replay program's meta.json"
                raise Refusal(f"replay {name}: marked incomplete in {show(self.rmeta.path)}")
        lines_path = folder / LINES_NAME
        if not lines_path.is_file():
            rec["refusal"] = "replay_loops.jsonl missing"
            raise Refusal(f"replay {name}: {show(lines_path)} missing")
        lrec = self._file_record(name, lines_path, "lines")
        raw = lrec.pop("_raw")
        rec["files"]["lines"] = lrec
        if lrec["replay_meta_check"] == "differs":
            rec["refusal"] = "replay_loops.jsonl sha256 differs from the replay program's meta"
            raise Refusal(f"replay {name}: {show(lines_path)} sha256 differs from the replay program's meta.json")
        loops = []
        for i, text in enumerate(raw.decode("utf-8").split("\n")):
            if not text.strip():
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                rec["refusal"] = f"damaged line {i + 1}"
                raise Refusal(f"replay {name}: damaged line {i + 1} in {show(lines_path)}") from None
            if not isinstance(obj, dict):
                rec["refusal"] = f"damaged line {i + 1}"
                raise Refusal(f"replay {name}: line {i + 1} of {show(lines_path)} is not an object")
            loops.append(obj)
        rec["loops"] = len(loops)
        summary_path = folder / SUMMARY_NAME
        summary = None
        if summary_path.is_file():
            srec = self._file_record(name, summary_path, "summary")
            sraw = srec.pop("_raw")
            rec["files"]["summary"] = srec
            if srec["replay_meta_check"] == "differs":
                rec["refusal"] = "replay_summary.json sha256 differs from the replay program's meta"
                raise Refusal(f"replay {name}: {show(summary_path)} sha256 differs from the replay program's meta.json")
            try:
                summary = json.loads(sraw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                rec["refusal"] = "damaged summary"
                raise Refusal(f"replay {name}: {show(summary_path)} is damaged") from None
            if not isinstance(summary, dict):
                rec["refusal"] = "damaged summary"
                raise Refusal(f"replay {name}: {show(summary_path)} is not an object")
            namespaces = summary.get("namespaces")
            if not isinstance(namespaces, list) or len(namespaces) != 1:
                count = len(namespaces) if isinstance(namespaces, list) else 0
                rec["refusal"] = f"summary names {count} namespaces (exactly one needed)"
                raise Refusal(f"replay {name}: its summary names {count} namespaces; exactly one is needed")
            namespace = str(namespaces[0])
            run_ids = summary.get("run_ids") or []
            gated = sorted(set(str(r) for r in run_ids) & set(GATED_RUNS))
            if gated:
                rec["refusal"] = "gated run in run_ids"
                raise Refusal(f"replay {name}: its run_ids include the gated run(s) {', '.join(gated)}")
            rec["namespace_source"] = "summary"
        elif self.args.assume_namespace is not None:
            namespace = str(self.args.assume_namespace)
            rec["namespace_source"] = "--assume-namespace (no replay summary)"
            rec["files"]["summary"] = None
        else:
            rec["refusal"] = "replay_summary.json missing"
            raise Refusal(f"replay {name}: {show(summary_path)} missing (and no --assume-namespace)")
        rec["namespace"] = namespace
        return {"name": name, "loops": loops, "summary": summary, "namespace": namespace}


def check_loops(call: str, replays: list[dict], cand: str) -> list[tuple[dict, str, dict]]:
    """Sheet 4.1's line refusals over one call's loops; returns (replay, namespace, line) in file order."""
    seen: dict = {}
    out = []
    for rp in replays:
        for line in rp["loops"]:
            key = (line.get("run_id"), line.get("loop_id"))
            if not isinstance(key[0], str) or not isinstance(key[1], str):
                raise Refusal(f"call {call}: replay {rp['name']}: a line without a run_id or loop_id")
            if key in seen:
                raise Refusal(f"call {call}: loop {key[0]}/{key[1]} occurs in replays {seen[key]} and {rp['name']}")
            seen[key] = rp["name"]
            if key[0] in GATED_RUNS:
                raise Refusal(f"call {call}: loop {key[0]}/{key[1]} is from a gated run")
            arm = line.get("arm")
            if arm in GATED_ARMS or arm not in FEEDBACK_ARMS:
                raise Refusal(f"call {call}: loop {key[0]}/{key[1]} has the arm {arm!r} (gated or not F1, F0, F3)")
            reads = line.get("reads")
            if not isinstance(reads, dict) or not isinstance(reads.get(cand), list):
                raise Refusal(f"call {call}: loop {key[0]}/{key[1]} has no reads.{cand}")
            for k in ("instance_id",):
                if not isinstance(line.get(k), str):
                    raise Refusal(f"call {call}: loop {key[0]}/{key[1]} has no {k}")
            for k in ("draw", "n_val", "K"):
                v = line.get(k)
                if isinstance(v, bool) or not isinstance(v, int):
                    raise Refusal(f"call {call}: loop {key[0]}/{key[1]} has no integer {k}")
            out.append((rp, rp["namespace"], line))
    return out


def row_key(r: dict) -> tuple:
    """Sheet 4.2's row order: namespace, instance_id (text), draw, n_val (integers), run_id, loop_id (text)."""
    return (r["namespace"], r["instance_id"], int(r["draw"]), int(r["n_val"]), r["run_id"], r["loop_id"])


def npart(n) -> str:
    return "nall" if n == "all" else f"n{n}"


def n_order(n) -> tuple:
    return (1, 0) if n == "all" else (0, int(n))


# the boot call (sheet 4.2-4.7) -----------------------------------------------------------------------------------
BOOT_QUANTITIES = ("A_K_SU", "S_K_SU", "O_K_common_SU")


def boot_label(line: dict) -> str:
    return f"{line.get('arm')}/{line.get('experiment')}/K{int(line['K'])}/{line.get('proposer_label')}"


def build_boot_rows(loops: list, cand: str) -> list[dict]:
    rows = []
    for _rp, ns, line in loops:
        label = boot_label(line)
        for e in line["reads"][cand]:
            if not isinstance(e, dict) or e.get("incumbent") is None:
                continue
            k = e.get("K")
            if isinstance(k, bool) or not isinstance(k, (int, float)) or k not in BOOT_READ_KS:
                continue
            rows.append({
                "label": label, "K": int(k), "namespace": ns, "instance_id": line["instance_id"],
                "draw": int(line["draw"]), "n_val": int(line["n_val"]), "run_id": line["run_id"],
                "loop_id": line["loop_id"], "setting_id": line.get("setting_id"), "variant_id": line.get("variant_id"),
                "A_K_SU": num(e.get("A_K_SU")), "S_K_SU": num(e.get("S_K_SU")),
                "O_K_common_SU": num(e.get("O_K_common_SU")),
            })
    rows.sort(key=row_key)
    return rows


def boot_group_readings(label: str, K: int, n, rows: list, B: int) -> dict:
    """All readings of one boot group (arm label, read K, n), rows in row order."""
    by = "cell" if n == "all" else "loop"
    out: dict = {}

    def cols(sel):
        return ([(r["namespace"], r["instance_id"], r["draw"]) for r in sel], [r["instance_id"] for r in sel])

    for q in BOOT_QUANTITIES:
        kept = [r for r in rows if r[q] is not None]
        cells, insts = cols(kept)
        out[q] = mean_reading([r[q] for r in kept], cells, insts, by, ["m4-decomp", label, npart(n), f"K{K}", q], B)
    if K in SMA_READ_KS:
        kept = [r for r in rows if r["S_K_SU"] is not None and r["A_K_SU"] is not None]
        cells, insts = cols(kept)
        out["S_minus_A"] = mean_reading([r["S_K_SU"] - r["A_K_SU"] for r in kept], cells, insts, by,
                                        ["m4-decomp", label, npart(n), f"K{K}", "S_minus_A"], B)
    kept = [r for r in rows if r["A_K_SU"] is not None and r["O_K_common_SU"] is not None]
    cells, insts = cols(kept)
    out["adaptive_share"] = share_reading([r["A_K_SU"] for r in kept], [r["O_K_common_SU"] for r in kept], cells,
                                          insts, by, ["m4-decomp", label, npart(n), f"K{K}", "adaptive_share"], B)
    return out


def run_boot(loops: list, cand: str, B: int) -> tuple[dict, list[dict], int]:
    rows = build_boot_rows(loops, cand)
    by_lk: dict = {}
    for r in rows:
        by_lk.setdefault((r["label"], r["K"]), []).append(r)
    groups: dict = {}
    diag = []
    for (label, K) in sorted(by_lk, key=lambda t: (t[0], t[1])):
        lk_rows = by_lk[(label, K)]
        ns = sorted(set(r["n_val"] for r in lk_rows))
        for n in [*ns, "all"]:
            sel = lk_rows if n == "all" else [r for r in lk_rows if r["n_val"] == n]
            readings = boot_group_readings(label, K, n, sel, B)
            groups[(label, n, K)] = {"rows": sel, "readings": readings}
            line = {
                "arm_label": label, "n_val": n, "K": K, "subset": "all", "loops": len(sel),
                "instances": len(set(r["instance_id"] for r in sel)),
                "cells": len(set((r["namespace"], r["instance_id"], r["draw"]) for r in sel)),
                "unit": "cell" if n == "all" else "loop",
                "setting_ids": sorted(set(str(r["setting_id"]) for r in sel)),
                "variant_ids": sorted(set(str(r["variant_id"]) for r in sel)),
            }
            for qname, rd in readings.items():
                line[qname] = {"point": rd["point"], "ci95": [rd["lo"], rd["hi"]], "se": rd["se"],
                               "undefined": rd["undefined"], "kept": rd["kept"], "units": rd["units"],
                               "seed_string": rd["seed_string"]}
            diag.append(line)
    diag.sort(key=lambda d: (d["arm_label"], n_order(d["n_val"]), d["K"]))
    return groups, diag, len(rows)


# C2's "~ 0" check (sheet 4.7) ------------------------------------------------------------------------------------
def check_values(values: list) -> dict:
    vals = [v for v in (num(x) for x in values) if v is not None]
    m = len(vals)
    mean = math.fsum(vals) / m if m else None
    sd = float(np.std(np.asarray(vals), ddof=1)) if m >= 2 else None
    se = sd / math.sqrt(m) if sd is not None else None
    z = mean / se if (se is not None and se != 0) else None
    flag = bool(z is not None and abs(z) > 3)
    return {"n": m, "mean": mean, "sd": sd, "se": se, "z": z, "flag": flag}


def recompute_c2(lines: list, cand: str) -> list[dict]:
    groups: dict = {}
    for line in lines:
        groups.setdefault((str(line.get("setting_id")), str(line.get("variant_id"))), []).append(line)
    out = []
    for key in sorted(groups):
        members = groups[key]
        first = members[0]
        if first.get("proposer_kind") != "c2":
            continue
        vals = []
        for line in members:
            own_k = line.get("K")
            for e in (line.get("reads") or {}).get(cand) or []:
                if isinstance(e, dict) and e.get("K") == own_k and e.get("incumbent") is not None:
                    vals.append(e.get("A_K_SU"))
                    break
        out.append({"setting_id": key[0], "variant_id": key[1], "proposer_label": first.get("proposer_label"),
                    "K": first.get("K"), "loops": len(vals), "A_K": check_values(vals)})
    return out


def agrees(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if a is None or b is None:
        return a is None and b is None
    fa, fb = num(a), num(b)
    if fa is None or fb is None:
        return False
    return abs(fa - fb) <= AGREE_TOL * max(1.0, abs(fb))


def c2_check(rp: dict, cand: str) -> dict:
    """Returns {"tokens": {id: value}, "not_computed": {id: reason}, "notes": {...}, "meta": {...}}."""
    ids = ("C37.check_mean", "C37.check_se", "C37.check_z", "C37.check_flag")
    res: dict = {"tokens": {}, "not_computed": {}, "notes": {}, "meta": {"replay": rp["name"]}}
    recomputed = recompute_c2(rp["loops"], cand)
    res["meta"]["recomputed_groups"] = len(recomputed)
    summary = rp["summary"]
    if summary is not None:
        entries = [e for e in (summary.get("c2_check") or [])
                   if isinstance(e, dict) and e.get("proposer_label") == "c2" and e.get("K") == 100
                   and e.get("candidates") == cand and e.get("subset") == "all"]
        res["meta"]["source"] = "replay summary c2_check"
        res["meta"]["selection_count"] = len(entries)
        if len(entries) != 1:
            reason = R_NO_MATCH if not entries else f"{len(entries)} matching entries"
            for t in ids:
                res["not_computed"][t] = reason
            return res
        entry = entries[0]
        ak = entry.get("A_K") if isinstance(entry.get("A_K"), dict) else {}
        match = [g for g in recomputed if g["setting_id"] == str(entry.get("setting_id"))
                 and g["variant_id"] == str(entry.get("variant_id"))]
        agree: dict = {}
        if len(match) == 1:
            rk = match[0]["A_K"]
            for f in ("mean", "se", "z", "flag"):
                agree[f] = agrees(ak.get(f), rk.get(f))
        else:
            for f in ("mean", "se", "z", "flag"):
                agree[f] = None
        res["meta"]["recomputed_matches"] = len(match)
        res["meta"]["recomputation_agrees"] = agree
        source_note = ""
    else:
        entries = [g for g in recomputed if g.get("proposer_label") == "c2" and g.get("K") == 100]
        res["meta"]["source"] = "recomputed from lines (no replay summary)"
        res["meta"]["selection_count"] = len(entries)
        if len(entries) != 1:
            reason = R_NO_MATCH if not entries else f"{len(entries)} matching entries"
            for t in ids:
                res["not_computed"][t] = reason
            return res
        ak = entries[0]["A_K"]
        agree = {f: None for f in ("mean", "se", "z", "flag")}
        res["meta"]["recomputation_agrees"] = "not applicable (the recomputed entry stands in)"
        source_note = "recomputed from lines; no replay summary"
    for t, f in (("C37.check_mean", "mean"), ("C37.check_se", "se"), ("C37.check_z", "z")):
        v = num(ak.get(f))
        if v is None:
            res["not_computed"][t] = f"{R_NO_POINT} (A_K.{f} null in the selected entry)"
        else:
            res["tokens"][t] = v
    flag = ak.get("flag")
    if isinstance(flag, bool):
        res["tokens"]["C37.check_flag"] = "yes" if flag else "no"
    else:
        res["not_computed"]["C37.check_flag"] = f"{R_NO_POINT} (A_K.flag absent in the selected entry)"
    for t, f in (("C37.check_mean", "mean"), ("C37.check_se", "se"), ("C37.check_z", "z"),
                 ("C37.check_flag", "flag")):
        if source_note:
            res["notes"][t] = source_note
        else:
            a = agree.get(f)
            res["notes"][t] = ("recomputation from lines agrees" if a is True else
                               "recomputation from lines DISAGREES" if a is False else
                               "recomputation from lines not matched to the entry")
    return res


# the tailoring call (sheet 4.8-4.10) -----------------------------------------------------------------------------
def tailoring_label(line: dict) -> str:
    return f"{line.get('arm')}/K{int(line['K'])}/{line.get('proposer_label')}"


def build_tailoring_rows(loops: list, cand: str) -> list[dict]:
    rows = []
    for _rp, ns, line in loops:
        kind = line.get("proposer_kind")
        side = "agent" if kind in AGENT_KINDS else ("c5" if kind == C5_KIND else None)
        if side is None:
            continue
        for k in ("setting_id", "variant_id"):
            if not isinstance(line.get(k), str):
                raise Refusal(f"call tailoring: loop {line['run_id']}/{line['loop_id']} has no {k}")
        label = tailoring_label(line)
        for e in line["reads"][cand]:
            if not isinstance(e, dict) or e.get("incumbent") is None:
                continue
            a = num(e.get("A_K_SU"))
            rk = e.get("K")
            if a is None or isinstance(rk, bool) or not isinstance(rk, int):
                continue
            rows.append({
                "namespace": ns, "instance_id": line["instance_id"], "draw": int(line["draw"]),
                "n_val": int(line["n_val"]), "arm": line.get("arm"), "proposer_label": line.get("proposer_label"),
                "loop_K": int(line["K"]), "K": rk, "side": side, "setting_id": line["setting_id"],
                "variant_id": line["variant_id"], "c5_mix": line.get("c5_mix"), "run_id": line["run_id"],
                "loop_id": line["loop_id"], "A_K_SU": a, "label": label,
            })
    rows.sort(key=row_key)
    return rows


def paired_reading(ag_rows: list, c5_rows: list, parts, B: int) -> dict:
    def index(rows, side):
        idx: dict = {}
        for r in rows:
            key = (r["namespace"], r["instance_id"], r["draw"], r["n_val"])
            if key in idx:
                raise Refusal(f"call tailoring: two {side} rows in one cell-n ({side} variant {r['variant_id']}, "
                              f"read K {r['K']})")
            idx[key] = r
        return idx

    ia = index(ag_rows, "agent")
    ic = index(c5_rows, "c5")
    shared = [k for k in ia if k in ic]
    res = {"pairs": len(shared), "only_agent": len(ia) - len(shared), "only_c5": len(ic) - len(shared),
           "instances": len(set(k[1] for k in shared)), "cells": len(set(k[:3] for k in shared))}
    d = [ia[k]["A_K_SU"] - 1.0 * ic[k]["A_K_SU"] for k in shared]
    if not d:
        res.update(empty_reading(parts))
        return res
    rd = mean_reading(d, [k[:3] for k in shared], [k[1] for k in shared], "cell", parts, B, rule="against")
    res.update(rd)
    return res


def run_tailoring(loops: list, cand: str, B: int) -> dict:
    rows = build_tailoring_rows(loops, cand)
    # refusal: two different loops with the same (setting, variant, namespace, instance, draw, n)
    owner: dict = {}
    for r in rows:
        key = (r["setting_id"], r["variant_id"], r["namespace"], r["instance_id"], r["draw"], r["n_val"])
        lk = (r["run_id"], r["loop_id"])
        if owner.setdefault(key, lk) != lk:
            raise Refusal(f"call tailoring: two loops share setting {key[0]}, variant {key[1]} and one cell-n")
    # refusal: a (setting, variant) whose rows carry more than one tailoring label
    labels: dict = {}
    for r in rows:
        labels.setdefault((r["setting_id"], r["variant_id"]), set()).add(r["label"])
    for (s, v), labs in labels.items():
        if len(labs) > 1:
            raise Refusal(f"call tailoring: setting {s}, variant {v} carries {len(labs)} tailoring labels")
    sv_label = {k: next(iter(v)) for k, v in labels.items()}
    pairings = []
    unpaired = []
    for s in sorted(set(r["setting_id"] for r in rows)):
        av = sorted(set(r["variant_id"] for r in rows if r["setting_id"] == s and r["side"] == "agent"))
        cv = sorted(set(r["variant_id"] for r in rows if r["setting_id"] == s and r["side"] == "c5"))
        if not av or not cv:
            for side, vs in (("agent", av), ("c5", cv)):
                for v in vs:
                    unpaired.append({"unpaired": True, "setting_id": s, "side": side, "variant_id": v,
                                     "label": sv_label[(s, v)],
                                     "loops": len(set((r["run_id"], r["loop_id"]) for r in rows
                                                      if r["setting_id"] == s and r["variant_id"] == v))})
            continue
        for a in av:
            for c in cv:
                pairings.append((s, a, c, sv_label[(s, a)], sv_label[(s, c)]))
    # refusal: one (agent label, C5 label) from two different pairings
    by_labels: dict = {}
    for s, a, c, la, lc in pairings:
        by_labels.setdefault((la, lc), set()).add((s, a, c))
    for (la, lc), ps in by_labels.items():
        if len(ps) > 1:
            raise Refusal(f"call tailoring: the label pair {la} and {lc} arises from {len(ps)} pairings")
    readings: dict = {}
    diag = []
    for s, a, c, la, lc in pairings:
        ag = [r for r in rows if r["setting_id"] == s and r["variant_id"] == a]
        c5 = [r for r in rows if r["setting_id"] == s and r["variant_id"] == c]
        for K in sorted(set(r["K"] for r in ag) | set(r["K"] for r in c5)):
            agk = [r for r in ag if r["K"] == K]
            c5k = [r for r in c5 if r["K"] == K]
            ns = sorted(set(r["n_val"] for r in agk) | set(r["n_val"] for r in c5k))
            for n in [*ns, "all"]:
                agn = agk if n == "all" else [r for r in agk if r["n_val"] == n]
                c5n = c5k if n == "all" else [r for r in c5k if r["n_val"] == n]
                parts = ["inference", "paired", "A_K_SU", 1.0, "m4-tailoring", la, lc, npart(n), f"K{K}"]
                rd = paired_reading(agn, c5n, parts, B)
                readings[(la, lc, n, K)] = rd
                diag.append({
                    "setting_id": s, "agent_label": la, "c5_label": lc, "agent_variant": a, "c5_variant": c,
                    "n_val": n, "K": K, "subset": "all", "agent_rows": len(agn), "c5_rows": len(c5n),
                    "pairs": rd["pairs"], "instances": rd["instances"], "cells": rd["cells"],
                    "only_agent": rd["only_agent"], "only_c5": rd["only_c5"],
                    "c5_mix": sorted(set(str(r["c5_mix"]) for r in c5n)),
                    "diff_SU": {"point": rd["point"], "ci95": [rd["lo"], rd["hi"]], "se": rd["se"],
                                "undefined": rd["undefined"], "units": rd["units"]},
                    "seed_string": rd["seed_string"],
                })
    return {"rows": len(rows), "pairings": pairings, "readings": readings, "diag": diag + unpaired,
            "unpaired": len(unpaired)}


def calibration_entries(replays: list[dict]) -> list[dict]:
    out = []
    for rp in replays:
        summary = rp["summary"]
        if summary is None:
            continue
        for e in summary.get("calibration_paired") or []:
            if not isinstance(e, dict):
                continue

            def med(side, field):
                s = e.get(side)
                if not isinstance(s, dict) or not isinstance(s.get(field), dict):
                    return None
                return num(s[field].get("median"))

            def edits(side):
                s = e.get(side)
                return s.get("edits") if isinstance(s, dict) else None

            a = med("agent", "sd_dV_over_sigma0")
            c = med("c5", "sd_dV_over_sigma0")
            ratio = c / a if (a is not None and c is not None and a > 0) else None
            out.append({
                "replay": rp["name"], "setting_id": e.get("setting_id"), "n_val": e.get("n_val"),
                "agent_variant": e.get("agent_variant"), "c5_variant": e.get("c5_variant"),
                "agent_label": e.get("agent_label"), "c5_label": e.get("c5_label"), "c5_mix": e.get("c5_mix"),
                "subset": e.get("subset"), "cells": e.get("cells"),
                "agent_sd_dV_over_sigma0_median": a, "c5_sd_dV_over_sigma0_median": c,
                "agent_corr_v_parent_median": med("agent", "corr_v_parent"),
                "c5_corr_v_parent_median": med("c5", "corr_v_parent"),
                "agent_edits": edits("agent"), "c5_edits": edits("c5"),
                "sd_dV_ratio_c5_over_agent": ratio,
            })
    return out


# the tokens (sheet section 5, hard-coded) ------------------------------------------------------------------------
L = "F1/m2-f1-grid/K100/luna-flex"
L3 = "F1/m2-k300/K300/luna-flex"
LC = "F1/m2-controls/K100/c2"
AG = "F1/K100/luna-flex"
AG3 = "F3/K100/luna-flex"
CD = "F1/K100/c5"
C5G = "F1/K100/c5-global"
C5L = "F1/K100/c5-local"
C53 = "F3/K100/c5"


def boot_token_specs() -> list[tuple]:
    """(token id, arm label, n, read K, quantity, part) with part one of pt, lo, hi, undef."""
    specs = []

    def add(tid, label, n, K, q, with_ends=True, undef=False):
        specs.append((tid, label, n, K, q, "pt"))
        if with_ends:
            specs.append((tid + "_hi", label, n, K, q, "hi"))
            specs.append((tid + "_lo", label, n, K, q, "lo"))
        if undef:
            specs.append((tid + "_undef", label, n, K, q, "undef"))

    for q, pre in (("A_K_SU", "a"), ("O_K_common_SU", "ocom"), ("S_K_SU", "s")):
        add(f"C34.{pre}_k300", L3, 200, 300, q)
        for n in (200, 2000, 20000):
            add(f"C34.{pre}_n{n}", L, n, 100, q)
        add(f"C34.{pre}_n200_k10", L, 200, 10, q)
        add(f"C34.{pre}_n200_k30", L, 200, 30, q)
        add(f"C34.{pre}_pooled", L, "all", 100, q)
    for K in (10, 30, 100):
        add(f"C35.share_k{K}", L, "all", K, "adaptive_share", undef=True)
    for K in (10, 30):
        for n in (200, 2000, 20000):
            add(f"C35.sma_k{K}_n{n}", L, n, K, "S_minus_A")
        add(f"C35.sma_k{K}_pooled", L, "all", K, "S_minus_A")
    for n in (200, 2000, 20000):
        add(f"C37.a_n{n}", LC, n, 100, "A_K_SU")
    add("C37.a_pooled", LC, "all", 100, "A_K_SU")
    return specs


def tailoring_token_specs() -> list[tuple]:
    """(token id, agent label, C5 label, n, read K, part) with part one of pt, lo, hi, pairs."""
    specs = []

    def add(tid, ag, c5, n, pairs=False):
        specs.append((tid, ag, c5, n, 100, "pt"))
        specs.append((tid + "_hi", ag, c5, n, 100, "hi"))
        specs.append((tid + "_lo", ag, c5, n, 100, "lo"))
        if pairs:
            specs.append((tid + "_pairs", ag, c5, n, 100, "pairs"))

    add("C36.d_n200", AG, CD, 200, pairs=True)
    add("C36.d_n2000", AG, CD, 2000)
    add("C36.d_n20000", AG, CD, 20000)
    add("C36.d_pooled", AG, CD, "all", pairs=True)
    add("C36.f3", AG3, C53, 200)
    add("C36.global", AG, C5G, 200, pairs=True)
    add("C36.local", AG, C5L, 200)
    return specs


# (token id, selector kind, selector, c5 label, n)
CAL_TOKENS = (
    ("C36.sd_ratio_f3", "setting", "f4a9600b933f", "c5", 200),
    ("C36.sd_ratio_global", "setting", "d9c37ff70ec8", "c5-global", 200),
    ("C36.sd_ratio_hi", "replay", "f1-controls", "c5", 200),
    ("C36.sd_ratio_lo", "replay", "f1-controls", "c5", 2000),
    ("C36.sd_ratio_local", "setting", "d9c37ff70ec8", "c5-local", 200),
)
C2_TOKENS = ("C37.check_mean", "C37.check_se", "C37.check_z", "C37.check_flag")


def all_token_ids() -> list[str]:
    ids = [s[0] for s in boot_token_specs()] + [s[0] for s in tailoring_token_specs()]
    ids += [t[0] for t in CAL_TOKENS] + list(C2_TOKENS) + ["C35.B"]
    return sorted(ids)


def b_token_seed(spec_kind: str, spec: tuple) -> str:
    if spec_kind == "boot":
        _tid, label, n, K, q, _part = spec
        return seed_string(["m4-decomp", label, npart(n), f"K{K}", q])
    _tid, ag, c5, n, K, _part = spec
    return seed_string(["inference", "paired", "A_K_SU", 1.0, "m4-tailoring", ag, c5, npart(n), f"K{K}"])


def put_reading_token(tid: str, part: str, rd: dict, B: int, values: dict, not_computed: dict) -> None:
    if part == "pt":
        if rd["point"] is None:
            not_computed[tid] = R_NO_POINT
        else:
            values[tid] = float(rd["point"])
    elif part in ("lo", "hi"):
        end = rd[part]
        if rd["kept"] == 0 or rd["se"] is None:
            not_computed[tid] = R_NO_INTERVAL
        elif end is None or not math.isfinite(end):
            not_computed[tid] = R_INF
        else:
            values[tid] = float(end)
    elif part == "undef":
        if not rd.get("replicates_drawn"):
            not_computed[tid] = R_NO_POINT
        else:
            values[tid] = int(rd["undefined"])
    elif part == "pairs":
        values[tid] = int(rd["pairs"])


# main ------------------------------------------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.decomp", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder DIR")
    ap.add_argument("--replay-out", default=None, help="the replay program's --out (default: DIR's sibling 'replay')")
    ap.add_argument("--boot-replays", default=DEFAULT_BOOT_REPLAYS)
    ap.add_argument("--tailoring-replays", default=DEFAULT_TAILORING_REPLAYS)
    ap.add_argument("--c2-replay", default=DEFAULT_C2_REPLAY)
    ap.add_argument("--replay-dir", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--assume-namespace", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--candidates", default="valid", choices=CANDIDATE_SETS)
    args = ap.parse_args(argv)
    if args.replay_out is None:
        args.replay_out = str(Path(args.out).parent / "replay")
    mp = {}
    for item in args.replay_dir:
        if "=" not in item:
            ap.error(f"--replay-dir needs NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        mp[name.strip()] = Path(path.strip())
    args.replay_dir_map = mp
    args.boot_list = dedup([x.strip() for x in args.boot_replays.split(",") if x.strip()])
    args.tailoring_list = dedup([x.strip() for x in args.tailoring_replays.split(",") if x.strip()])
    return args


def main(argv: list[str] | None = None) -> int:
    t_cpu = time.process_time()
    start = utc_now()
    args = parse_args(argv)
    command = ["python", "-m", "analysis.rederive.decomp", *(sys.argv[1:] if argv is None else argv)]
    out = Path(args.out)
    if args.B < 2:
        print("refused: --B below 2", file=sys.stderr)
        return 2
    if out.exists() and any((out / f).exists() for f in OUTPUT_NAMES):
        print(f"refused: {show(out)} already holds an output of this program", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    B = args.B
    cand = args.candidates
    rmeta = ReplayMeta(Path(args.replay_out))
    inputs = Inputs(args, rmeta)
    refusals: list[str] = []
    values: dict = {}
    notes: dict = {}
    not_computed: dict = {}
    token_seeds: dict = {}
    call_meta: dict = {}

    # ---- boot call
    boot_specs = boot_token_specs()
    boot_ids = [s[0] for s in boot_specs] + list(C2_TOKENS)
    boot_result = None
    boot_reason = None
    boot_loaded: dict = {}
    cm = {"replays": args.boot_list, "status": None}
    try:
        if not args.boot_list:
            raise Refusal("call boot: no replays named")
        for name in args.boot_list:
            try:
                boot_loaded[name] = inputs.load(name)
            except Refusal as exc:
                boot_reason = f"call boot not run (replay {name} missing, incomplete or refused)"
                raise Refusal(f"call boot: {exc}") from None
        loops = check_loops("boot", [boot_loaded[n] for n in args.boot_list], cand)
        groups, boot_diag, n_rows = run_boot(loops, cand, B)
        boot_result = {"groups": groups, "diag": boot_diag}
        cm.update({"status": "run", "loops": len(loops), "boot_rows": n_rows, "boot_groups": len(groups)})
    except Refusal as exc:
        refusals.append(str(exc))
        print(f"refused: {exc}", file=sys.stderr)
        if boot_reason is None:
            boot_reason = f"call boot not run (refused: {exc})"
        cm.update({"status": "refused", "refusal": str(exc)})
    call_meta["boot"] = cm

    if boot_result is None:
        for t in boot_ids:
            not_computed[t] = boot_reason
    else:
        groups = boot_result["groups"]
        for spec in boot_specs:
            tid, label, n, K, q, part = spec
            g = groups.get((label, n, K))
            if g is None or not g["rows"]:
                not_computed[tid] = R_ROW_ABSENT
                continue
            rd = g["readings"][q]
            put_reading_token(tid, part, rd, B, values, not_computed)
        # C2's check
        if args.c2_replay not in boot_loaded:
            for t in C2_TOKENS:
                not_computed[t] = f"replay {args.c2_replay} not in the boot call"
            cm["c2_check"] = {"replay": args.c2_replay, "in_boot_call": False}
        else:
            c2 = c2_check(boot_loaded[args.c2_replay], cand)
            values.update(c2["tokens"])
            not_computed.update(c2["not_computed"])
            notes.update(c2["notes"])
            cm["c2_check"] = {"in_boot_call": True, **c2["meta"]}
    for spec in boot_specs:
        tid, _label, _n, _K, q, part = spec
        token_seeds[tid] = b_token_seed("boot", spec)
        if part in ("lo", "hi", "undef"):
            s = token_seeds[tid]
            note = f"seed {s}; seed scheme reproduced; B {B}"
            if q == "adaptive_share":
                g = boot_result["groups"].get((spec[1], spec[2], spec[3])) if boot_result else None
                if g is not None and g["rows"] and g["readings"][q].get("replicates_drawn"):
                    note += f"; undefined replicates {g['readings'][q]['undefined']} of {B}"
            notes[tid] = note
        elif q == "adaptive_share" and boot_result is not None:
            g = boot_result["groups"].get((spec[1], spec[2], spec[3]))
            if g is not None and g["rows"] and g["readings"][q].get("replicates_drawn"):
                notes[tid] = f"undefined replicates {g['readings'][q]['undefined']} of {B}"
    values["C35.B"] = int(B)
    notes["C35.B"] = "the run's --B (sheet 4.11)"

    # ---- tailoring call
    tail_specs = tailoring_token_specs()
    tail_ids = [s[0] for s in tail_specs] + [t[0] for t in CAL_TOKENS]
    tail_result = None
    tail_reason = None
    tail_loaded: dict = {}
    cal_lines: list = []
    tm = {"replays": args.tailoring_list, "status": None}
    try:
        if not args.tailoring_list:
            raise Refusal("call tailoring: no replays named")
        for name in args.tailoring_list:
            try:
                tail_loaded[name] = inputs.load(name)
            except Refusal as exc:
                tail_reason = f"call tailoring not run (replay {name} missing, incomplete or refused)"
                raise Refusal(f"call tailoring: {exc}") from None
        tloops = check_loops("tailoring", [tail_loaded[n] for n in args.tailoring_list], cand)
        tail_result = run_tailoring(tloops, cand, B)
        cal_lines = calibration_entries([tail_loaded[n] for n in args.tailoring_list])
        tm.update({"status": "run", "loops": len(tloops), "tailoring_rows": tail_result["rows"],
                   "pairings": len(tail_result["pairings"]), "paired_readings": len(tail_result["readings"]),
                   "unpaired_variants": tail_result["unpaired"], "calibration_entries": len(cal_lines)})
    except Refusal as exc:
        refusals.append(str(exc))
        print(f"refused: {exc}", file=sys.stderr)
        if tail_reason is None:
            tail_reason = f"call tailoring not run (refused: {exc})"
        tm.update({"status": "refused", "refusal": str(exc)})
        tail_result = None
    call_meta["tailoring"] = tm

    if tail_result is None:
        for t in tail_ids:
            not_computed[t] = tail_reason
    else:
        for spec in tail_specs:
            tid, ag, c5, n, K, part = spec
            rd = tail_result["readings"].get((ag, c5, n, K))
            if rd is None:
                not_computed[tid] = R_ROW_ABSENT
                continue
            put_reading_token(tid, part, rd, B, values, not_computed)
        sel_meta = {}
        for tid, kind, sel, c5_label, n in CAL_TOKENS:
            matches = [e for e in cal_lines
                       if (e["setting_id"] == sel if kind == "setting" else e["replay"] == sel)
                       and e["c5_label"] == c5_label and e["n_val"] == n and e["subset"] == "all"]
            sel_meta[tid] = {"selector": f"{kind} {sel}", "c5_label": c5_label, "n_val": n,
                             "matches": len(matches)}
            if len(matches) != 1:
                not_computed[tid] = R_NO_MATCH if not matches else f"{len(matches)} matching entries"
                continue
            e = matches[0]
            notes[tid] = (f"entry: replay {e['replay']}, setting {e['setting_id']}, agent label {e['agent_label']}, "
                          f"c5 label {e['c5_label']}, n {e['n_val']}, subset {e['subset']}, cells {e['cells']}")
            if e["sd_dV_ratio_c5_over_agent"] is None:
                not_computed[tid] = R_RATIO
            else:
                values[tid] = float(e["sd_dV_ratio_c5_over_agent"])
        tm["calibration_selection"] = sel_meta
    for spec in tail_specs:
        tid, *_rest, part = spec
        token_seeds[tid] = b_token_seed("tailoring", spec)
        if part in ("lo", "hi"):
            notes[tid] = f"seed {token_seeds[tid]}; seed scheme reproduced; B {B}"

    # ---- every token in exactly one place
    ids = all_token_ids()
    for t in ids:
        if t not in values and t not in not_computed:
            not_computed[t] = "not computed (no rule reached it)"
        if t in values and t in not_computed:
            del not_computed[t]
    values_out = {t: values[t] for t in ids if t in values}
    nc_out = {t: not_computed[t] for t in ids if t not in values}
    notes_out = {t: notes[t] for t in ids if t in notes}

    # ---- write outputs
    shas: dict = {}
    vj = {"unit": UNIT, "values": values_out, "notes": notes_out, "not_computed": nc_out,
          "seed_scheme": "reproduced", "se": {}}
    shas["values.json"] = write_lf(out / "values.json", dump_json(vj))
    shas["boot_rows.jsonl"] = write_lf(out / "boot_rows.jsonl",
                                       "".join(dump_line(d) for d in (boot_result["diag"] if boot_result else [])))
    shas["tailoring_rows.jsonl"] = write_lf(out / "tailoring_rows.jsonl",
                                            "".join(dump_line(d) for d in (tail_result["diag"] if tail_result else [])))
    shas["calibration.jsonl"] = write_lf(out / "calibration.jsonl", "".join(dump_line(d) for d in cal_lines))

    prereg = REPO_ROOT / "PREREG.md"
    gs = git_state()
    for name, rec in inputs.records.items():
        rec["in_calls"] = [c for c, lst in (("boot", args.boot_list), ("tailoring", args.tailoring_list))
                           if name in lst]
    meta = {
        "unit": UNIT,
        **gs,
        "command": command,
        "start_utc": start,
        "end_utc": utc_now(),
        "cpu_seconds": time.process_time() - t_cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "prereg_sha256": sha256_bytes(prereg.read_bytes()) if prereg.is_file() else None,
        "replay_program": {"out": show(Path(args.replay_out)), "meta": rmeta.info()},
        "replays": inputs.records,
        "calls": call_meta,
        "refusals": refusals,
        "bootstrap": {
            "B": B, "base_seed": BASE_SEED, "level": LEVEL, "candidates": cand, "subset": "all",
            "generator": "numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p1), ...]))",
            "boot_parts": "['m4-decomp', ARM, NPART, KPART, QUANTITY]",
            "paired_parts": "['inference', 'paired', 'A_K_SU', 1.0, 'm4-tailoring', AGENT, C5, NPART, KPART]",
            "draws": "per replicate: G.integers(0, I, I) over instance groups (none when I is 1), then "
                     "G.integers(0, s, s) within each drawn group in turn",
            "quantile": "numpy.quantile default (linear) at q = (1 - 0.95) / 2 and 1 - q",
            "undefined_rule": {"boot means and share": "drop", "paired": "against"},
            "seed_scheme": "reproduced",
        },
        "token_seed_strings": {t: token_seeds[t] for t in sorted(token_seeds)},
        "original": ORIGINAL_RECORD,
        "tokens": {"total": len(ids), "computed": len(values_out), "not_computed": len(nc_out)},
        "outputs": {show(out / k): v for k, v in shas.items()},
    }
    msha = write_lf(out / "meta.json", dump_json(meta))

    # ---- console: counts, paths and sha256s only
    print(f"replay output {show(Path(args.replay_out))}; replay meta present {rmeta.present}"
          + (f", sha256 {rmeta.sha256}" if rmeta.sha256 else ""))
    for name, rec in inputs.records.items():
        files = rec.get("files", {})
        lf = files.get("lines")
        print(f"replay {name}: loops {rec.get('loops', 0)}"
              + (f", lines sha256 {lf['sha256']} ({lf['replay_meta_check']})" if lf else "")
              + (", refused" if rec.get("refusal") else ""))
    for call in ("boot", "tailoring"):
        c = call_meta[call]
        extra = {k: v for k, v in c.items() if isinstance(v, int) and not isinstance(v, bool)}
        print(f"call {call}: {c['status']}; " + ", ".join(f"{k} {v}" for k, v in extra.items()))
    print(f"tokens: {len(ids)}; computed {len(values_out)}; not computed {len(nc_out)}")
    for k, v in shas.items():
        print(f"wrote {show(out / k)} sha256 {v}")
    print(f"wrote {show(out / 'meta.json')} sha256 {msha}")
    return 2 if refusals else 0


if __name__ == "__main__":
    sys.exit(main())
