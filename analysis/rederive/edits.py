"""The edit table: the shared first stage of the re-derivation (sheet ``docs/rederive/edits.md``).

Written blind to the original code, from the sheet alone. For each gate evaluation the paper reads (the sheet's D0
tables), one row per edit the gate analyses score: every edit (D1) of a done F1 loop in the table's scope (D2), set
against its logged parent, with its label and resolved flag (D4, D5), the row-level gate inputs rebuilt from the
attempts' ``arrays.npz`` (D8), every score-only gate's score and own-rule decision (D9, D10), the stored gates' rows
joined by (loop_id, a) (D11), the loop sample and Occam's subsample (D12), and the clock flags (D14). Beside the rows:
one line per evaluated loop, and per table the strata's edit counts and edit-set sha256s (D13), the loop states and
the loop sample.

Run as ``uv run python -m analysis.rederive.edits --out DIR [...]`` (section 8 of the sheet). Each table is written
into a temporary folder and renamed when complete; a rerun skips a table whose folder exists. A refusal prints one
line ``refused: <reason>`` on stderr, exits 2 and writes nothing for the table being built. The console shows only
counts, paths and sha256s.
"""

from __future__ import annotations

import os
import sys

# Single-threaded: set before numpy loads (section 8). If numpy was loaded before this module (it is not, through the
# package's own imports), the process re-runs itself once with the variables set (``main``).
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")
_NUMPY_PRELOADED = "numpy" in sys.modules and any(os.environ.get(v) != "1" for v in _THREAD_VARS)
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from bottomless import draws as bdraws  # noqa: E402
from bottomless.risk import CLIP_EPS, ROW_SUM_TOL  # noqa: E402
from harness import rules  # noqa: E402
from harness.config import REAL_NAMESPACES, load_config  # noqa: E402
from harness.extract import executed_text  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "edits"

# --- section 3.2: the stored gate results, in read order, with their pinned sha256 ------------------------------
SCM_STORED = (
    ("m2-judge", "m2-eval-scm/inputs/m2-judge/results.jsonl",
     "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2"),
    ("m2-occam", "m2-eval-scm/inputs/m2-occam/results.jsonl",
     "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb"),
    ("m2-fresh-seed", "m2-eval-scm/inputs/m2-fresh-seed/results.jsonl",
     "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66"),
    ("m2-train-cv", "m2-eval-scm/inputs/m2-train-cv/results.jsonl",
     "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c"),
)
REAL_STORED = (
    ("m3-real-judge", "m3-eval-real/inputs/m3-real-judge/results.jsonl",
     "b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758"),
    ("m3-real-occam", "m3-eval-real/inputs/m3-real-occam/results.jsonl",
     "41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71"),
    ("m3-real-fresh-seed", "m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl",
     "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba"),
    ("m3-real-train-cv", "m3-eval-real/inputs/m3-real-train-cv/results.jsonl",
     "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61"),
)
STORED_FIELDS = ("gate", "loop_id", "a", "score", "accept", "extra_fits", "extra_llm_calls", "extra_usd",
                 "extra_cpu_seconds")
STORED_REQUIRED = ("gate", "loop_id", "a", "score", "accept")
COST_FIELDS = ("extra_fits", "extra_llm_calls", "extra_usd", "extra_cpu_seconds")
DECISION_FIELDS = {"fresh_seed": ("pairs_used", "failed_pairs", "dV_mean", "why"), "train_cv": ("gain", "why")}

# --- section 3.3: design configs and seed strings ----------------------------------------------------------------
SCM_DESIGN = ("harness/configs/m2-f1-grid.json", "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353",
              "bottomless-gates-loop-sample-v1")
REAL_DESIGN = ("harness/configs/m3-real-greedy.json",
               "e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9",
               "bottomless-gates-loop-sample-real-v1")
SUBSAMPLE_SEED = "bottomless-occam-subsample-v1"
SUBSAMPLE_PROBABILITY = 0.0826

# --- D0: the tables ----------------------------------------------------------------------------------------------
TABLES: dict[str, dict] = {
    "scm": {"runs": ("m2-f1-grid",), "flag": "accepted", "scope": "grid", "kind": "scm", "stored": SCM_STORED,
            "design": SCM_DESIGN, "subsample": True},
    "scm-would-accept": {"runs": ("m2-f1-grid",), "flag": "would_accept", "scope": "grid", "kind": "scm",
                         "stored": SCM_STORED, "design": SCM_DESIGN, "subsample": True},
    "real": {"runs": ("m3-real-greedy",), "flag": "accepted", "scope": "grid", "kind": "real", "stored": REAL_STORED,
             "design": REAL_DESIGN, "subsample": False},
    "nongrid-m2-d2": {"runs": ("m2-d2",), "flag": "accepted", "scope": "nongrid", "kind": "scm", "stored": (),
                      "design": None, "subsample": False},
    "nongrid-m2-k300": {"runs": ("m2-k300",), "flag": "accepted", "scope": "nongrid", "kind": "scm", "stored": (),
                        "design": None, "subsample": False},
    "nongrid-m3-second-proposer": {"runs": ("m3-second-proposer",), "flag": "accepted", "scope": "nongrid",
                                   "kind": "scm", "stored": (), "design": None, "subsample": False},
}
TABLE_ORDER = tuple(TABLES)

# --- D2: the grid rule's scope fields, in order ------------------------------------------------------------------
GRID_SCOPE = (("arm", "F1"), ("proposer_kind", "llm"), ("disclosure", "D1"), ("K", 100),
              ("proposer_model", "gpt-6-luna"))
SCM_NAMESPACES = tuple(bdraws.NAMESPACES)

# --- D9: the score-only gates, in the evaluator's order ----------------------------------------------------------
SCORE_ONLY_GATES = ("greedy", "effect_size_k0.5", "effect_size_k1", "effect_size_k2", "split_validation",
                    "thresholdout", "reuse", "reuse_sign", "bonferroni", "bonferroni_mcnemar")
EFFECT_KS = (("effect_size_k0.5", 0.5), ("effect_size_k1", 1.0), ("effect_size_k2", 2.0))
REFERENCE_GATE = "effect_size_k1"
ARRAY_GATES = ("split_validation", "thresholdout", "reuse", "reuse_sign", "bonferroni_mcnemar")
ARRAY_FIELDS = ("dV_rows", "sd_rows", "dV_A", "dV_B", "n_plus", "n_minus", "dTR")
PAIR = ("occam_B32", "fresh_seed")
ALPHA = 0.05
DV_TOL = 1e-9
REUSE_SCORE_RANGE = 13.816513055295863
REUSE_RANGE_TOL = 1e-12
THRESHOLDOUT_SEED = 20261016
THRESHOLDOUT_T, THRESHOLDOUT_SIGMA = 4.0, 1.0
BISECTION_STEPS = 200
SCORE_ONLY_COSTS = {"extra_fits": 0.0, "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": None}

# --- D14 ---------------------------------------------------------------------------------------------------------
CLOCK_RE = re.compile(r"\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b")
OUTSIDE = "<outside the repository>"


class Refusal(Exception):
    """A refusal: one stderr line, exit code 2, nothing written for the table being built."""


def refuse(reason: str):
    raise Refusal(reason)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


# =================================================================================================================
# File reading: every file read is hashed, pin-checked and listed (inputs.jsonl)
# =================================================================================================================
class Pins:
    """(repository-relative path -> sha256) from the ``--pins`` files (section 3.4)."""

    def __init__(self, paths: list[str]):
        self.map: dict[str, str] = {}
        self.files: list[dict] = []
        for p in paths:
            pp = Path(p)
            try:
                raw = pp.read_bytes()
                obj = json.loads(raw.decode("utf-8-sig"))
            except (OSError, UnicodeDecodeError, ValueError):
                refuse(f"pin file {pp.as_posix()} is unreadable")
            entries, ignored = 0, 0
            inputs = obj.get("inputs") if isinstance(obj, dict) else None
            pairs: list[tuple[str, str]] = []
            if isinstance(inputs, list):  # shape (a)
                for e in inputs:
                    if isinstance(e, dict) and isinstance(e.get("path"), str) and isinstance(e.get("sha256"), str):
                        pairs.append((e["path"], e["sha256"]))
                    else:
                        ignored += 1
            elif isinstance(inputs, dict) and isinstance(inputs.get("loops"), list):  # shape (b)
                for e in inputs["loops"]:
                    if not (isinstance(e, dict) and isinstance(e.get("path"), str) and isinstance(e.get("files"),
                                                                                                    dict)):
                        ignored += 1
                        continue
                    base = e["path"].replace("\\", "/").rstrip("/")
                    for name, sha in e["files"].items():
                        if isinstance(name, str) and isinstance(sha, str):
                            pairs.append((f"{base}/{name.replace(chr(92), '/')}", sha))
                        else:
                            ignored += 1
            else:
                refuse(f"pin file {pp.as_posix()} has neither shape of section 3.4")
            for path, sha in pairs:
                if path.startswith(OUTSIDE):
                    ignored += 1
                    continue
                key = path.replace("\\", "/")
                while key.startswith("./"):
                    key = key[2:]
                sha = sha.lower()
                if key in self.map and self.map[key] != sha:
                    refuse(f"pin files give two sha256s for {key}")
                self.map[key] = sha
                entries += 1
            self.files.append({"path": pp.as_posix(), "sha256": sha256_bytes(raw), "entries": entries,
                               "ignored": ignored})


class Reader:
    """Reads files as bytes, hashes them, checks pins and records one line per file read (per table)."""

    def __init__(self, pins: Pins, roots: dict[str, Path], sha_cache: dict[str, str]):
        self.pins, self.roots, self.sha_cache = pins, roots, sha_cache
        self.lines: dict[str, dict] = {}
        self.pins_checked = 0
        self.pins_matched = 0

    def rel(self, path: Path) -> tuple[str, str]:
        p = Path(path).resolve()
        try:
            return "repo", p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            pass
        for name, root in self.roots.items():
            try:
                return name, p.relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                continue
        return "absolute", p.as_posix()

    def read(self, path: Path) -> bytes:
        path = Path(path)
        try:
            b = path.read_bytes()
        except OSError:
            refuse(f"cannot read {self.rel(path)[1]}")
        h = sha256_bytes(b)
        where, rel = self.rel(path)
        key = f"{where}:{rel}"
        if key in self.lines:
            if self.lines[key]["sha256"] != h:
                refuse(f"{rel} changed while it was read")
            return b
        if where == "repo" and rel in self.pins.map:
            self.pins_checked += 1
            if self.pins.map[rel] != h:
                refuse(f"{rel}: sha256 differs from its pin")
            self.pins_matched += 1
        self.lines[key] = {"path": rel, "sha256": h} if where == "repo" else {"path": rel, "sha256": h,
                                                                              "root": where}
        self.sha_cache[str(path.resolve())] = h
        return b

    def read_json(self, path: Path):
        b = self.read(path)
        try:
            return json.loads(b.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            refuse(f"{self.rel(path)[1]} is not valid JSON")

    def read_jsonl_records(self, path: Path) -> list[dict]:
        """``harness.records.read_jsonl``'s reading: committed (newline-terminated) lines only; a damaged
        committed line refuses."""
        data = self.read(path)
        out = []
        for i, line in enumerate(data[:data.rfind(b"\n") + 1].split(b"\n")[:-1]):
            try:
                rec = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                refuse(f"{self.rel(path)[1]}: line {i + 1} is damaged")
            if not isinstance(rec, dict):
                refuse(f"{self.rel(path)[1]}: line {i + 1} is not a JSON object")
            out.append(rec)
        return out

    def read_text_default_newlines(self, path: Path) -> str:
        """UTF-8 text with Python's default newline handling (universal newlines)."""
        b = self.read(path)
        try:
            return io.TextIOWrapper(io.BytesIO(b), encoding="utf-8").read()
        except UnicodeDecodeError:
            refuse(f"{self.rel(path)[1]} is not UTF-8 text")


# =================================================================================================================
# Scope (D2)
# =================================================================================================================
def scope_fields(spec: dict) -> dict:
    p = spec.get("proposer") if isinstance(spec.get("proposer"), dict) else {}
    return {"arm": spec.get("arm"), "proposer_kind": p.get("kind"), "disclosure": spec.get("disclosure"),
            "K": spec.get("K"), "proposer_model": p.get("model")}


def grid_miss(fields: dict) -> str | None:
    """The grid rule's first failing field as ``"<field> <value>"``, or None for a grid loop."""
    for name, want in GRID_SCOPE:
        v = fields[name]
        if name == "K":
            ok = is_int(v) and v == want
        else:
            ok = isinstance(v, str) and v == want
        if not ok:
            return f"{name} {v}"
    return None


def kind_of_namespace(ns) -> str | None:
    if ns in SCM_NAMESPACES:
        return "scm"
    if ns in REAL_NAMESPACES:
        return "real"
    return None


# =================================================================================================================
# The gates' arithmetic (D9, D10)
# =================================================================================================================
def z_score(dV: float, se: float) -> float:
    if se > 0:
        return dV / se
    if dV > 0:
        return math.inf
    if dV < 0:
        return -math.inf
    return 0.0


def upper_tail(z: float) -> float:
    """1 - Phi(z)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def log_delta_tp(t: int, p: int) -> float:
    """ln delta_{t,p} = ln 0.05 - ln t - ln(t + 1) - ln(p + 1) - ln(p + 2) - ln C(t - 1, p)."""
    c = math.comb(t - 1, p)
    if c <= 0:
        refuse(f"REUSE's round budget is undefined at t {t}, p {p}")
    return (math.log(ALPHA) - math.log(t) - math.log(t + 1) - math.log(p + 1) - math.log(p + 2)
            - math.log(c))


def kl_bernoulli(a: float, b: float) -> float:
    out = 0.0
    if a > 0.0:
        out += a * math.log(a / b)
    if a < 1.0:
        out += (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return out


def s_plus(m2: float, n: int, L: float) -> float:
    """The largest q in [m2, 1] with n kl(m2 || q) <= L: bisection on [m2, 1] keeping the upper end."""
    if m2 >= 1.0:
        return 1.0
    lo, hi = m2, 1.0
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2.0
        if mid == lo or mid == hi:
            break
        if n * kl_bernoulli(m2, mid) <= L:
            lo = mid
        else:
            hi = mid
    return hi


def reuse_bounded(d: np.ndarray, R: float, log_delta: float) -> float:
    n = int(d.size)
    Z = d / R
    m2 = float(np.mean(Z * Z))
    m2 = min(max(m2, 0.0), 1.0)
    L = math.log(2.0) - log_delta
    sp = s_plus(m2, n, L)
    c = 2.0 * L / (3.0 * n)
    eps = c + math.sqrt(c * c + 2.0 * sp * L / n)
    return (float(np.mean(Z)) - eps) * R


def log_binom_upper_half(k: int, M: int) -> float:
    """ln P(Bin(M, 1/2) >= k), exactly in log space: the logarithm of the exact integer sum of C(M, j) over j >= k
    (or 2^M minus the lower sum), minus M ln 2, capped at 0; 0 when M = 0 or k = 0."""
    if M == 0 or k == 0:
        return 0.0
    if k > M:
        return -math.inf
    if M - k + 1 <= k:  # the upper tail has fewer terms
        S, c = 0, math.comb(M, k)
        for j in range(k, M + 1):
            S += c
            c = c * (M - j) // (j + 1)
    else:  # 2^M minus the lower tail
        S, c = 1 << M, 1
        for j in range(0, k):
            S -= c
            c = c * (M - j) // (j + 1)
    if S <= 0:
        return -math.inf
    return min(math.log(S) - M * math.log(2.0), 0.0)


def thresholdout_rng(loop_id: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [THRESHOLDOUT_SEED, zlib.crc32(loop_id.encode("utf-8")), zlib.crc32("thresholdout".encode("utf-8"))]))


def reuse_range() -> float:
    R = -math.log(CLIP_EPS) + math.log(1.0 + ROW_SUM_TOL + 3.0 * CLIP_EPS)
    if not abs(R - REUSE_SCORE_RANGE) <= REUSE_RANGE_TOL:
        refuse("REUSE's score range from the library constants differs from the recorded reuse_score_range")
    return R


# =================================================================================================================
# Loop sample, subsample, edit-set hashes (D12, D13)
# =================================================================================================================
def edit_set_sha256(keys) -> str:
    lines = sorted(f"{lid}\t{int(a)}" for lid, a in keys)
    return sha256_bytes("".join(line + "\n" for line in lines).encode("utf-8"))


def subsample_fraction(loop_id: str, a: int) -> float:
    h = sha256_bytes(f"{SUBSAMPLE_SEED}|{loop_id}|{int(a)}".encode("utf-8"))
    return int(h[:16], 16) / 2.0 ** 64


def loop_sample(grid: list, seed: str) -> tuple[set, dict]:
    """The taken (instance, n, draw) triples and the per-cell draws, from the design grid's loops."""
    cells: dict[tuple, set] = {}
    for s in grid:
        cells.setdefault((s.instance_id, int(s.n_val)), set()).add(int(s.draw))
    taken: set = set()
    out: dict[str, dict] = {}
    for (iid, n), dset in sorted(cells.items()):
        D = len(dset)
        ranked = sorted(dset, key=lambda d: sha256_bytes(f"{seed}|{iid}|{n}|{d}".encode("utf-8")))
        m = D // 2
        if D % 2 == 1 and int(sha256_bytes(f"{seed}|cell|{iid}|{n}".encode("utf-8"))[-1], 16) % 2 == 1:
            m += 1
        chosen = ranked[:m]
        for d in chosen:
            taken.add((iid, n, d))
        out[f"{iid}/n={n}"] = {"draws": sorted(dset), "sampled_draws": sorted(chosen)}
    return taken, out


# =================================================================================================================
# Output helpers
# =================================================================================================================
def _check_no_nan(obj, where: str):
    if isinstance(obj, float):
        if math.isnan(obj):
            refuse(f"a NaN would be written in {where}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_no_nan(v, where)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_no_nan(v, where)


def dumps_line(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


def write_bytes(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def write_json(path: Path, obj, where: str) -> bytes:
    _check_no_nan(obj, where)
    b = (json.dumps(obj, indent=1) + "\n").encode("utf-8")
    write_bytes(path, b)
    return b


def write_jsonl(path: Path, rows: list, where: str) -> bytes:
    for r in rows:
        _check_no_nan(r, where)
    b = "".join(dumps_line(r) + "\n" for r in rows).encode("utf-8")
    write_bytes(path, b)
    return b


def share(num: int, den: int):
    return (num / den) if den else None


# =================================================================================================================
# One table
# =================================================================================================================
class Ctx:
    def __init__(self, args, pins: Pins):
        self.args = args
        self.pins = pins
        self.raw_root = Path(args.raw_root)
        self.gates_root = Path(args.gates_eval_root)
        self.sha_cache: dict[str, str] = {}
        self.results_over: dict[tuple[str, str], str] = {}
        self.decisions: dict[str, list[tuple[str, str]]] = {}


def parse_table_spec(text: str, opt: str) -> tuple[str, str, str]:
    table, sep, rest = text.partition(":")
    run, sep2, path = rest.partition("=")
    if not sep or not sep2 or not table or not run or not path:
        refuse(f"{opt} takes TABLE:GATE_RUN=PATH")
    return table, run, path


def table_def(tid: str) -> dict:
    if tid in TABLES:
        return dict(TABLES[tid], id=tid, try_=False)
    if tid.startswith("try-"):
        run = tid[4:]
        return {"id": tid, "runs": (run,), "flag": "accepted", "scope": "try", "kind": "scm", "stored": (),
                "design": None, "subsample": False, "try_": True}
    refuse(f"unknown table {tid}")


def build_table(td: dict, ctx: Ctx) -> dict:
    """Builds every output of one table in memory; refuses on any failed check."""
    args = ctx.args
    tid, kind, scope_rule, flag = td["id"], td["kind"], td["scope"], td["flag"]
    records_only = bool(args.records_only)
    official = not records_only and not td["try_"]
    mode = "try" if td["try_"] else ("records-only" if records_only else "official")
    reader = Reader(ctx.pins, {"raw-root": ctx.raw_root, "gates-eval-root": ctx.gates_root}, ctx.sha_cache)
    not_computed: dict[str, str] = {}
    if records_only:
        for f in ARRAY_FIELDS + ("starter_sd",):
            not_computed[f] = "records-only"
        for g in ARRAY_GATES:
            not_computed[g] = "records-only"
    if args.no_clock:
        not_computed["child_reads_clock"] = "--no-clock"
        not_computed["parent_reads_clock"] = "--no-clock"
    R = reuse_range() if not records_only else None

    # ---- design config, loop sample (D12) -------------------------------------------------------------------
    design = td["design"]
    grid_specs: list = []
    taken: set | None = None
    sample_cells: dict = {}
    design_info = None
    if design is not None and scope_rule == "grid":
        dpath, dpin, seed = design
        dfull = REPO_ROOT / dpath
        b = reader.read(dfull)
        dsha = sha256_bytes(b)
        if dsha != dpin:
            refuse(f"{dpath}: sha256 differs from its pin")
        try:
            cfg = load_config(dfull)
        except Exception as e:  # noqa: BLE001
            refuse(f"{dpath} does not load ({type(e).__name__})")
        for s in cfg.loops:
            f = {"arm": s.arm, "proposer_kind": s.proposer.kind, "disclosure": s.disclosure, "K": s.K,
                 "proposer_model": s.proposer.model}
            if grid_miss(f) is None:
                grid_specs.append(s)
        kinds = {kind_of_namespace(s.namespace) for s in grid_specs}
        if kinds != {kind}:
            refuse(f"{dpath}: the design grid's data kind is not the table's ({kind}); a seed string serves one kind")
        n_draws = bdraws.N_DRAWS if kind == "scm" else _real_n_draws()
        cellsets: dict[tuple, set] = {}
        for s in grid_specs:
            cellsets.setdefault((s.namespace, s.instance_id, int(s.n_val)), set()).add(int(s.draw))
        for (ns, iid, n), dset in cellsets.items():
            if dset != set(range(n_draws[ns])):
                refuse(f"{dpath}: the design cell {iid} n={n} does not hold every draw of namespace {ns}")
        taken, sample_cells = loop_sample(grid_specs, seed)
        design_info = {"path": dpath, "sha256": dsha, "pinned_sha256": dpin, "seed": seed}

    # ---- stored results (section 3.2, D11) ------------------------------------------------------------------
    stored_rows: list[tuple[str, str, list[dict]]] = []
    stored_settings: list[dict] = []
    not_read: list[dict] = []
    seen_keys: set = set()
    for run, rel, pin in td["stored"]:
        over = ctx.results_over.get((tid, run))
        path = Path(over) if over is not None else ctx.gates_root / rel
        entry = {"run": run, "path": reader.rel(path)[1], "sha256": None, "pinned_sha256": pin, "read": False}
        if not path.is_file():
            if official:
                refuse(f"stored result file missing: {entry['path']}")
            not_read.append({"run": run, "path": entry["path"], "reason": "file not present"})
            stored_settings.append(entry)
            continue
        b = reader.read(path)
        h = sha256_bytes(b)
        entry["sha256"] = h
        if h != pin:
            refuse(f"{entry['path']}: sha256 differs from the pinned {run} results")
        rows = []
        for i, line in enumerate(b.decode("utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                refuse(f"{entry['path']}: line {i + 1} is not JSON")
            if not isinstance(r, dict):
                refuse(f"{entry['path']}: line {i + 1} is not an object")
            extra = sorted(set(r) - set(STORED_FIELDS))
            missing = [k for k in STORED_REQUIRED if k not in r]
            if extra or missing:
                refuse(f"{entry['path']}: line {i + 1} has fields outside section 3.2 or lacks a required one")
            g = r["gate"]
            if not isinstance(g, str) or not isinstance(r["loop_id"], str) or not is_int(r["a"]):
                refuse(f"{entry['path']}: line {i + 1} has a malformed key")
            if g in SCORE_ONLY_GATES:
                refuse(f"{entry['path']}: a stored row names the score-only gate {g}")
            if not isinstance(r["accept"], bool):
                refuse(f"{entry['path']}: line {i + 1}: accept is not a boolean")
            sc = r["score"]
            if sc is not None and (not isinstance(sc, (int, float)) or isinstance(sc, bool) or math.isnan(sc)):
                refuse(f"{entry['path']}: line {i + 1}: score is not a number or null")
            key = (g, r["loop_id"], r["a"])
            if key in seen_keys:
                refuse(f"{entry['path']}: a repeated (gate, loop_id, a) for gate {g}")
            seen_keys.add(key)
            rows.append(r)
        entry["read"] = True
        stored_settings.append(entry)
        stored_rows.append((run, entry["path"], rows))

    # ---- decisions (optional) -------------------------------------------------------------------------------
    decision_rows: dict[tuple[str, int], dict] = {}
    decision_files = []
    for run, p in ctx.decisions.get(tid, []):
        path = Path(p)
        b = reader.read(path)
        n_rows = 0
        for i, line in enumerate(b.decode("utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                refuse(f"{reader.rel(path)[1]}: line {i + 1} is not JSON")
            g = r.get("gate")
            if not isinstance(r.get("loop_id"), str) or not is_int(r.get("a")) or not isinstance(g, str):
                refuse(f"{reader.rel(path)[1]}: line {i + 1} has a malformed key")
            fields = DECISION_FIELDS.get(g)
            if fields is None:
                refuse(f"{reader.rel(path)[1]}: decisions of gate {g} have no fields to copy")
            slot = decision_rows.setdefault((r["loop_id"], r["a"]), {})
            if g in slot:
                refuse(f"{reader.rel(path)[1]}: a repeated (loop_id, a) for gate {g}")
            slot[g] = {k: r.get(k) for k in fields}
            n_rows += 1
        decision_files.append({"run": run, "path": reader.rel(path)[1], "sha256": sha256_bytes(b), "rows": n_rows})

    # ---- loops (D2, D3) -------------------------------------------------------------------------------------
    skipped: dict[str, int] = {}
    outside_grid: dict[str, int] = {}
    state: dict[str, list] = {}  # loop_id -> [(run, started, done)]
    evaluated: list[dict] = []  # {run, loop_id, dir, spec, lj}
    started_all: list[tuple[str, str, Path, dict]] = []
    for run in td["runs"]:
        run_dir = ctx.raw_root / run / "loops"
        if not run_dir.is_dir():
            refuse(f"input run folder missing: {reader.rel(run_dir)[1]}")
        for name in sorted(os.listdir(run_dir)):
            ldir = run_dir / name
            if not ldir.is_dir():
                continue
            if not (ldir / "spec.json").is_file():
                skipped["not started"] = skipped.get("not started", 0) + 1
                state.setdefault(name, []).append((run, False, False))
                continue
            spec = reader.read_json(ldir / "spec.json")
            if not isinstance(spec, dict):
                refuse(f"{reader.rel(ldir / 'spec.json')[1]} is not an object")
            started_all.append((run, name, ldir, spec))

    if scope_rule == "nongrid":  # every started loop is checked first; the whole table refuses on a bad one
        for run, name, ldir, spec in started_all:
            f = scope_fields(spec)
            arm = f["arm"]
            if isinstance(arm, str) and rules.is_gated(arm):
                refuse(f"non-grid run {run}: loop {name} is of a gated arm")
            if arm != "F1":
                refuse(f"non-grid run {run}: loop {name} is of an arm other than F1")
            if f["proposer_kind"] != "llm":
                refuse(f"non-grid run {run}: loop {name} has a proposer kind other than llm")
            miss = grid_miss(f)
            if miss is None:
                refuse(f"non-grid run {run}: loop {name} is a grid loop")
            outside_grid[miss] = outside_grid.get(miss, 0) + 1

    for run, name, ldir, spec in started_all:
        f = scope_fields(spec)
        if scope_rule == "grid":
            miss = grid_miss(f)
            if miss is not None:
                skipped[miss] = skipped.get(miss, 0) + 1
                state.setdefault(name, []).append((run, True, False))
                continue
        elif scope_rule == "try":
            if f["arm"] != "F1":
                miss = f"arm {f['arm']}"
                skipped[miss] = skipped.get(miss, 0) + 1
                state.setdefault(name, []).append((run, True, False))
                continue
        lj = None
        if (ldir / "loop.json").is_file():
            lj = reader.read_json(ldir / "loop.json")
            if not isinstance(lj, dict):
                refuse(f"{reader.rel(ldir / 'loop.json')[1]} is not an object")
        done = bool(lj is not None and lj.get("done") is True)
        state.setdefault(name, []).append((run, True, done))
        if not done:
            skipped["not done"] = skipped.get("not done", 0) + 1
            continue
        lk = kind_of_namespace(spec.get("namespace"))
        if lk != kind:
            refuse(f"loop {name} of run {run} is not of the table's data kind ({kind})")
        evaluated.append({"run": run, "loop_id": name, "dir": ldir, "spec": spec, "lj": lj})

    namespaces = sorted({e["spec"].get("namespace") for e in evaluated})
    if kind == "scm" and len(namespaces) > 1:
        refuse("two data namespaces in one SCM table")
    seen_ids: set = set()
    for e in evaluated:
        if e["loop_id"] in seen_ids:
            refuse(f"loop {e['loop_id']} is met twice in one table")
        seen_ids.add(e["loop_id"])

    # ---- per loop: records, edits, arrays, gates --------------------------------------------------------------
    edit_rows: list[dict] = []
    loop_rows: list[dict] = []
    label_check_failures = 0
    delta_rules: dict[str, int] = {}
    for e in evaluated:
        rows, lrow, lcf = build_loop(e, td, ctx, reader, R, taken, delta_rules)
        label_check_failures += lcf
        edit_rows.extend(rows)
        loop_rows.append(lrow)

    # ---- stored gates joined (D11) --------------------------------------------------------------------------
    index = {(r["loop_id"], r["a"]): r for r in edit_rows}
    gates = list(SCORE_ONLY_GATES)
    external: dict[str, dict] = {}
    unmatched_total = 0
    for run, path, rows in stored_rows:
        unmatched = 0
        for r in rows:
            row = index.get((r["loop_id"], r["a"]))
            if row is None:
                unmatched += 1
                continue
            g = r["gate"]
            if g not in gates:
                gates.append(g)
            sc = r["score"]
            row["scores"][g] = float(sc) if sc is not None else None
            row["accepts"][g] = bool(r["accept"])
            row["costs"][g] = {k: (float(r[k]) if isinstance(r.get(k), (int, float)) and
                                   not isinstance(r.get(k), bool) else None) for k in COST_FIELDS}
        external[run] = {"path": path, "rows": len(rows), "unmatched": unmatched}
        unmatched_total += unmatched
    for (lid, a), dec in decision_rows.items():
        row = index.get((lid, a))
        if row is not None:
            row["decision"] = dec
    decisions_unmatched = sum(1 for k in decision_rows if k not in index)

    # gate-keyed objects in the gate order
    for row in edit_rows:
        row["scores"] = {g: row["scores"][g] for g in gates if g in row["scores"]}
        row["accepts"] = {g: row["accepts"][g] for g in gates if g in row["accepts"]}
        row["costs"] = {g: row["costs"][g] for g in gates if g in row["costs"]}

    # ---- strata (D13) ---------------------------------------------------------------------------------------
    strata = build_strata(edit_rows, gates, kind, td)
    cells_all = {(e["spec"].get("instance_id"), e["spec"].get("namespace"), e["spec"].get("draw"))
                 for e in evaluated}
    per_cell_n: dict[tuple, int] = {}
    for e in evaluated:
        s = e["spec"]
        k = (s.get("instance_id"), s.get("namespace"), s.get("draw"), s.get("n_val"))
        per_cell_n[k] = per_cell_n.get(k, 0) + 1

    # ---- loop states (D12, B6 form) ------------------------------------------------------------------------
    loop_states_sha = None
    if design is not None and scope_rule == "grid":
        lines = []
        for s in sorted(grid_specs, key=lambda s: s.loop_id):
            lid = s.loop_id
            hist = state.get(lid, [])
            done_runs = [r for r, st, dn in hist if dn]
            started_runs = [r for r, st, dn in hist if st]
            if len(done_runs) > 1:
                refuse(f"loop {lid} is done in two runs")
            if done_runs:
                st_name, run_id = "done", done_runs[0]
            elif started_runs:
                st_name, run_id = "not done", started_runs[-1]
            else:
                st_name, run_id = "not started", None
            obj = {"loop_id": lid, "run_id": run_id, "instance_id": s.instance_id, "namespace": s.namespace,
                   "draw": int(s.draw), "n": int(s.n_val), "in_sample": (s.instance_id, int(s.n_val), int(s.draw))
                   in taken, "state": st_name}
            lines.append(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
        loop_states_sha = sha256_bytes("".join(lines).encode("utf-8"))

    sample_json = None
    if design is not None and scope_rule == "grid":
        sampled_ids = sorted(s.loop_id for s in grid_specs
                             if (s.instance_id, int(s.n_val), int(s.draw)) in taken)
        sample_json = {"seed": design[2], "design_sha256": [design_info["sha256"]], "grid_loops": len(grid_specs),
                       "sampled_loops": len(sampled_ids), "cells": dict(sorted(sample_cells.items())),
                       "loops": sampled_ids}

    stored_gates = [g for g in gates if g not in SCORE_ONLY_GATES]
    table = {
        "table": tid,
        "mode": mode,
        "settings": {
            "input_runs": list(td["runs"]), "edit_flag": flag, "scope_rule": scope_rule, "data_kind": kind,
            "stored_files": stored_settings,
            "design_config": ({"path": design_info["path"], "sha256": design_info["sha256"],
                               "pinned_sha256": design_info["pinned_sha256"]} if design_info else None),
            "seed_strings": ({"loop_sample": design[2], "occam_subsample": SUBSAMPLE_SEED if td["subsample"] else None}
                             if design_info else None),
            "subsample_probability": SUBSAMPLE_PROBABILITY if (design_info and td["subsample"]) else None,
            "read_k": int(args.read_k),
            "records_only": records_only,
            "clock_flags": not args.no_clock,
            "reuse_score_range": R,
            "thresholdout": {"seed": THRESHOLDOUT_SEED, "threshold": THRESHOLDOUT_T, "noise": THRESHOLDOUT_SIGMA},
            "decisions_files": decision_files,
        },
        "loops": {"evaluated": [e["loop_id"] for e in evaluated], "n_evaluated": len(evaluated),
                  "skipped": dict(sorted(skipped.items())),
                  **({"outside_grid": dict(sorted(outside_grid.items()))} if scope_rule == "nongrid" else {})},
        "delta_rules": dict(sorted(delta_rules.items())) if kind == "real" else None,
        "label_check_failures": label_check_failures if kind == "scm" else None,
        "external": {"files": external, "external_rows_unmatched": unmatched_total},
        "gates": gates,
        "stored_gates": stored_gates,
        "table_edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in edit_rows),
        "n_edits": len(edit_rows),
        "n_cells": len(cells_all),
        "max_loops_per_cell_and_n": max(per_cell_n.values()) if per_cell_n else 0,
        "strata": strata,
        "loop_states_sha256": loop_states_sha,
        "not_read": not_read,
        "not_computed": not_computed,
        "notes": {
            "label_check": "this program's own SCM check (D4): delta = max(delta_headroom, 5 se_dT_ll) and label = "
                           "dT_ll > delta; counted, never refused",
            "decisions_rows_unmatched": decisions_unmatched,
            "costs": "score-only gates carry fits 0, LLM calls 0, dollars 0, CPU seconds null (D9)",
            "unresolved": "an unresolved edit's label is read as false and its dT as missing (D4)",
            "numpy": np.__version__,
        },
    }
    return {"edits": edit_rows, "loops": loop_rows, "table": table, "sample": sample_json,
            "inputs": list(reader.lines.values()), "pins_checked": reader.pins_checked,
            "pins_matched": reader.pins_matched, "stored": stored_settings,
            "design": design_info}


def _real_n_draws() -> dict:
    try:
        from harness import realdata
    except Exception as e:  # noqa: BLE001
        refuse(f"harness.realdata does not import ({type(e).__name__})")
    return realdata.N_DRAWS


def _prefix_rows_for(pool: int, n: int) -> int:
    try:
        from harness import realdata
    except Exception as e:  # noqa: BLE001
        refuse(f"harness.realdata does not import ({type(e).__name__})")
    return realdata.prefix_rows_for(pool, n)


def _delta_real(term, se) -> dict | None:
    """delta_real from the spec's headroom term (or None) and an SE (D5)."""
    if not finite(se):
        return None
    if term is None:
        ds = rules.DELTA_SE_MULT * float(se)
        return {"delta_headroom": None, "delta_se": ds, "delta": ds, "delta_binding": "se"}
    return rules.delta(float(term), float(se), rules.DELTA_SE_MULT)


def _check_real_edit(rec: dict, spec: dict, rec0: dict, n: int, lid: str) -> None:
    """D5's checks of one resolved real edit; refuses the table on any failure."""
    a = rec["a"]
    where = f"real loop {lid} edit a={a}"
    label_rows, T_rows = rec.get("label_rows"), rec.get("T_rows")
    if not is_int(label_rows) or label_rows != T_rows:
        refuse(f"{where}: label_rows is not the record's T_rows (D5 i)")
    pool = rec0.get("T_rows")
    if not is_int(pool):
        refuse(f"{where}: index 0 has no T_rows (D5 ii)")
    prefix_rows, shadow_R = spec.get("prefix_rows"), spec.get("shadow_R")
    if not is_int(prefix_rows) or not is_int(shadow_R):
        refuse(f"{where}: the spec lacks prefix_rows or shadow_R")
    m_A = max(prefix_rows, shadow_R * n)
    prefix_scored = spec.get("full_scoring") != "all"
    if prefix_scored:
        if label_rows not in (m_A, pool):
            refuse(f"{where}: label_rows is neither m_A nor the pool (D5 ii)")
    elif label_rows != pool:
        refuse(f"{where}: label_rows is not the pool (D5 ii)")
    if prefix_rows != _prefix_rows_for(pool, n):
        refuse(f"{where}: the spec's prefix_rows is not prefix_rows_for(pool, n) (D5 iii)")
    term = spec.get("delta_headroom")
    dr = _delta_real(term, rec.get("se_dT_ll"))
    if dr is None:
        refuse(f"{where}: no paired SE for delta_real (D5 iv)")
    for k in ("delta_headroom", "delta_se", "delta", "delta_binding"):
        rv = rec.get(k)
        if dr[k] is None:
            ok = rv is None
        elif isinstance(dr[k], str):
            ok = rv == dr[k]
        else:
            ok = finite(rv) and float(rv) == dr[k]
        if not ok:
            refuse(f"{where}: the record's {k} is not delta_real's (D5 iv)")
    dT = rec.get("dT_ll")
    if not finite(dT) or rec.get("label") is not rules.label(float(dT), dr["delta"]):
        refuse(f"{where}: the label is not dT_ll > delta (D5 iv)")
    relabelled = prefix_scored and label_rows != m_A
    if relabelled:
        dTp, sep = rec.get("dT_ll_prefix"), rec.get("se_dT_ll_prefix")
        drp = _delta_real(term, sep)
        if drp is None or not finite(dTp):
            refuse(f"{where}: no prefix values for the near-delta flag (D5 v)")
        want = rules.near_delta(float(dTp), drp["delta"], float(sep), rules.NEAR_DELTA_SE_MULT)
    else:
        want = rules.near_delta(float(dT), dr["delta"], float(rec["se_dT_ll"]), rules.NEAR_DELTA_SE_MULT)
    if rec.get("near_delta") is not want:
        refuse(f"{where}: the near-delta flag does not follow the rule (D5 v)")


def build_loop(e: dict, td: dict, ctx: Ctx, reader: Reader, R, taken, delta_rules: dict):
    args = ctx.args
    tid, kind, flag = td["id"], td["kind"], td["flag"]
    run, lid, ldir, spec, lj = e["run"], e["loop_id"], e["dir"], e["spec"], e["lj"]
    records_only = bool(args.records_only)
    n = spec.get("n_val")
    if not is_int(n) or n < 1:
        refuse(f"loop {lid}: the spec's n_val is not a positive integer")
    K = spec.get("K")
    if not is_int(K) or K < 1:
        refuse(f"loop {lid}: the spec's K is not a positive integer")
    prop = spec.get("proposer") if isinstance(spec.get("proposer"), dict) else {}
    recs = reader.read_jsonl_records(ldir / "proposals.jsonl")
    for r in recs:
        if not is_int(r.get("a")):
            refuse(f"loop {lid}: a record has no integer attempt index")
        if r.get("loop_id") != lid:
            refuse(f"loop {lid}: a record's loop_id is not the folder name")
    recs.sort(key=lambda r: r["a"])
    if not recs or recs[0]["a"] != 0:
        refuse(f"loop {lid}: the records do not start with a = 0")
    by_a: dict[int, dict] = {}
    for r in recs:
        if r["a"] in by_a:
            refuse(f"loop {lid}: attempt a={r['a']} is recorded twice")
        by_a[r["a"]] = r
    k_last = recs[-1].get("k")
    edits = [r for r in recs if r["a"] > 0 and r.get("status") == "valid" and r.get(flag) is True]
    for r in edits:
        pa = r.get("parent_attempt")
        if not is_int(pa) or pa not in by_a:
            refuse(f"loop {lid} edit a={r['a']}: its parent record is missing")
    sigma0 = lj.get("sigma0_ll")
    su = (float(sigma0) / math.sqrt(n)) if finite(sigma0) else None
    in_sample = None
    if taken is not None:
        in_sample = (spec.get("instance_id"), n, spec.get("draw")) in taken

    # arrays (D8)
    A: dict[int, dict] = {}
    starter_sd = None
    if not records_only:
        need = sorted({0} | {r["a"] for r in edits} | {r["parent_attempt"] for r in edits})
        for a in need:
            ap = by_a[a].get("arrays_path")
            if not isinstance(ap, str) or not ap:
                refuse(f"loop {lid} attempt a={a}: no arrays_path")
            b = reader.read(ldir / ap)
            try:
                with np.load(io.BytesIO(b), allow_pickle=False) as z:
                    A[a] = {k: np.asarray(z[k], dtype=np.float64) for k in ("v_ll", "v_err", "tr_ll")}
            except KeyError:
                refuse(f"loop {lid} attempt a={a}: arrays.npz lacks v_ll, v_err or tr_ll")
            except Exception as ex:  # noqa: BLE001
                refuse(f"loop {lid} attempt a={a}: arrays.npz does not load ({type(ex).__name__})")
        v0 = A[0]["v_ll"]
        if v0.ndim == 1 and v0.size >= n and n > 1:
            starter_sd = float(np.std(v0[:n], ddof=1))

    # clock texts (D14)
    clock_cache: dict[int, bool | None] = {}

    def reads_clock(a: int):
        if args.no_clock:
            return None
        if a in clock_cache:
            return clock_cache[a]
        rec = by_a[a]
        cp, sha = rec.get("code_path"), rec.get("executed_sha256")
        if not cp or not sha:
            clock_cache[a] = None
            return None
        text = reader.read_text_default_newlines(ldir / cp)
        ex = text if a == 0 else executed_text(text, bool(spec.get("epilogue", True)))
        if sha256_bytes(ex.encode("utf-8")) != sha:
            refuse(f"loop {lid} attempt a={a}: the executed text's sha256 is not the record's executed_sha256")
        clock_cache[a] = bool(CLOCK_RE.search(ex))
        return clock_cache[a]

    rows = []
    label_check_failures = 0
    read_k = int(args.read_k)
    rec0 = by_a[0]
    for rec in edits:
        a, pa = rec["a"], rec["parent_attempt"]
        dV = rec.get("dV")
        if not finite(dV):
            refuse(f"loop {lid} edit a={a}: the record's dV is missing or not finite")
        dV = float(dV)
        status = rec.get("label_status")
        dT_ll = rec.get("dT_ll")
        resolved = bool(status == "resolved" and rec.get("label") is not None and dT_ll is not None)
        label = bool(rec.get("label")) if resolved else False
        dT = float(dT_ll) if resolved else None
        # D4: SCM label check (counted, never refused)
        label_check = None
        if kind == "scm" and resolved:
            dh, se = rec.get("delta_headroom"), rec.get("se_dT_ll")
            ok = False
            if finite(dh) and finite(se) and finite(rec.get("delta")) and finite(dT_ll):
                d = rules.delta(float(dh), float(se), rules.DELTA_SE_MULT)
                ok = (float(rec["delta"]) == d["delta"] and rec.get("label") is
                      rules.label(float(dT_ll), float(rec["delta"])))
            label_check = ok
            if not ok:
                label_check_failures += 1
        # D5
        delta_rule = None
        if kind == "real" and resolved:
            delta_rule = "definition5" if spec.get("delta_headroom") is not None else "se_only_fallback"
            delta_rules[delta_rule] = delta_rules.get(delta_rule, 0) + 1
            _check_real_edit(rec, spec, rec0, n, lid)
        k = rec.get("k")
        in_read_k = bool((is_int(k_last) and read_k > k_last) or (is_int(k) and k <= read_k))
        # D8
        dV_rows = sd_rows = dV_A = dV_B = dTR = None
        n_plus = n_minus = None
        d = None
        if not records_only:
            P, C = A[pa], A[a]
            if P["v_ll"].shape != C["v_ll"].shape or P["v_ll"].ndim != 1:
                refuse(f"loop {lid} edit a={a}: child and parent v_ll differ in shape")
            d = P["v_ll"] - C["v_ll"]
            if d.size != n:
                refuse(f"loop {lid} edit a={a}: the per-row differences do not have n values")
            dV_rows = float(np.mean(d))
            if not abs(dV_rows - dV) <= DV_TOL * max(1.0, abs(dV)):
                refuse(f"loop {lid} edit a={a}: the arrays' mean difference is not the record's dV")
            sd_rows = float(np.std(d, ddof=1)) if n > 1 else None
            if P["v_err"].shape != (n,) or C["v_err"].shape != (n,):
                refuse(f"loop {lid} edit a={a}: v_err does not have n values")
            ee = np.rint(P["v_err"] - C["v_err"])
            n_plus, n_minus = int(np.count_nonzero(ee > 0)), int(np.count_nonzero(ee < 0))
            if P["tr_ll"].shape != C["tr_ll"].shape or P["tr_ll"].ndim != 1 or P["tr_ll"].size < 1:
                refuse(f"loop {lid} edit a={a}: child and parent tr_ll differ in shape")
            dTR = float(np.mean(P["tr_ll"] - C["tr_ll"]))
            dV_A, dV_B = float(np.mean(d[0::2])), float(np.mean(d[1::2]))
        # D9's SE
        sd_rec = rec.get("sd_dV")
        sd = float(sd_rec) if finite(sd_rec) else sd_rows
        scores: dict = {}
        accepts: dict = {}
        costs: dict = {}
        scores["greedy"], accepts["greedy"] = dV, bool(dV > 0)
        if sd is None or not math.isfinite(sd):
            refuse(f"loop {lid} edit a={a}: no finite sd_dV for the effect-size gates")
        SE = sd / math.sqrt(n)
        z = z_score(dV, SE)
        for g, kk in EFFECT_KS:
            scores[g], accepts[g] = z, bool(dV > kk * SE)
        if not records_only:
            scores["split_validation"], accepts["split_validation"] = min(dV_A, dV_B), bool(dV_A > 0 and dV_B > 0)
        level = ALPHA / K
        scores["bonferroni"], accepts["bonferroni"] = z, bool(upper_tail(z) <= level)
        if not records_only:
            m = n_plus + n_minus
            if m == 0:
                scores["bonferroni_mcnemar"], accepts["bonferroni_mcnemar"] = 0.0, False
            else:
                zm = (n_plus - n_minus) / math.sqrt(m)
                scores["bonferroni_mcnemar"], accepts["bonferroni_mcnemar"] = zm, bool(upper_tail(zm) <= level)
        for g in scores:
            costs[g] = dict(SCORE_ONLY_COSTS)
        row = {
            "table": tid, "run": run, "loop_id": lid, "a": a, "parent_a": pa,
            "instance_id": spec.get("instance_id"), "namespace": spec.get("namespace"), "draw": spec.get("draw"),
            "n": n, "K": K, "arm": spec.get("arm"), "disclosure": spec.get("disclosure"),
            "proposer_kind": prop.get("kind"), "proposer_model": prop.get("model"),
            "t": rec.get("t"), "k": k,
            "accepted": rec.get("accepted"), "would_accept": rec.get("would_accept"),
            "accept_blocked": rec.get("accept_blocked"),
            "in_read_k": in_read_k,
            "label_status": status, "resolved": resolved, "label": label,
            "dT": dT, "dT_full": rec.get("dT_full"), "se_dT_ll": rec.get("se_dT_ll"), "delta": rec.get("delta"),
            "delta_headroom": rec.get("delta_headroom"), "delta_se": rec.get("delta_se"),
            "delta_binding": rec.get("delta_binding"), "near_delta": rec.get("near_delta"),
            "label_rows": rec.get("label_rows"), "T_rows": rec.get("T_rows"),
            "label_check": label_check, "delta_rule": delta_rule,
            "su": su, "dT_su": (dT / su) if (dT is not None and su is not None and su != 0) else None,
            "dV": dV, "sd_dV": rec.get("sd_dV"),
            "dV_rows": dV_rows, "sd_rows": sd_rows, "dV_A": dV_A, "dV_B": dV_B, "n_plus": n_plus,
            "n_minus": n_minus, "dTR": dTR,
            "scores": scores, "accepts": accepts,
            "info": {"thresholdout_holdout": None, "reuse_p": None, "reuse_sign_p": None, "reuse_log_delta": None,
                     "reuse_sign_log_delta": None},
            "costs": costs,
            "in_loop_sample": in_sample,
            "subsample_fraction": None,
            "in_occam_subsample": None,
            "child_reads_clock": reads_clock(a),
            "parent_reads_clock": reads_clock(pa),
            "_d": d,
        }
        if td["subsample"] and in_sample is not None:
            if in_sample:
                frac = subsample_fraction(lid, a)
                row["subsample_fraction"] = frac
                row["in_occam_subsample"] = bool(frac < SUBSAMPLE_PROBABILITY)
            else:
                row["in_occam_subsample"] = False
        rows.append(row)

    # sequential gates (D9 5-6, D10): the table's edits in ascending a
    if not records_only and rows:
        if starter_sd is None or not starter_sd > 0:
            refuse(f"loop {lid}: no positive starter_sd for Thresholdout's unit")
        u = starter_sd / math.sqrt(n)
        sigma, T = THRESHOLDOUT_SIGMA * u, THRESHOLDOUT_T * u
        g_rng = thresholdout_rng(lid)
        gamma = float(g_rng.laplace(0.0, 2.0))
        p_reuse = p_sign = 0
        for row in rows:
            E_t, E_h = row["dTR"], row["dV"]
            eta = float(g_rng.laplace(0.0, 4.0)) * sigma
            if abs(E_h - E_t) > T + gamma * sigma + eta:
                ans = E_h + float(g_rng.laplace(0.0, 1.0)) * sigma
                used = True
                gamma = float(g_rng.laplace(0.0, 2.0))
            else:
                ans, used = E_t, False
            row["scores"]["thresholdout"], row["accepts"]["thresholdout"] = ans, bool(ans > 0)
            row["info"]["thresholdout_holdout"] = used
            t = row["t"]
            if not is_int(t) or t < 1:
                refuse(f"loop {lid} edit a={row['a']}: REUSE needs a valid-proposal index t >= 1")
            d = row["_d"]
            if np.any(np.abs(d) > R):
                refuse(f"loop {lid} edit a={row['a']}: a per-row difference exceeds REUSE's score range")
            ld = log_delta_tp(t, p_reuse)
            sc = reuse_bounded(d, R, ld)
            acc = bool(sc > 0)
            row["scores"]["reuse"], row["accepts"]["reuse"] = sc, acc
            row["info"]["reuse_p"], row["info"]["reuse_log_delta"] = p_reuse, ld
            p_reuse += int(acc)
            lds = log_delta_tp(t, p_sign)
            lnpi = log_binom_upper_half(row["n_plus"], row["n_plus"] + row["n_minus"])
            lev = math.log(0.5) + lds
            acc_s = bool(lnpi <= lev)
            row["scores"]["reuse_sign"], row["accepts"]["reuse_sign"] = lev - lnpi, acc_s
            row["info"]["reuse_sign_p"], row["info"]["reuse_sign_log_delta"] = p_sign, lds
            p_sign += int(acc_s)
            for g in ("thresholdout", "reuse", "reuse_sign"):
                row["costs"][g] = dict(SCORE_ONLY_COSTS)
    for row in rows:
        for g in SCORE_ONLY_GATES:
            if g in row["scores"]:
                s = row["scores"][g]
                if isinstance(s, float) and math.isnan(s):
                    refuse(f"loop {lid} edit a={row['a']}: gate {g} gives a NaN score")
            elif records_only and g in ARRAY_GATES:
                row["scores"][g] = None
                row["accepts"][g] = None
        # score-only gates first, in their order (stored gates are appended by the join)
        row["scores"] = {g: row["scores"][g] for g in SCORE_ONLY_GATES if g in row["scores"]}
        row["accepts"] = {g: row["accepts"][g] for g in SCORE_ONLY_GATES if g in row["accepts"]}
        row["costs"] = {g: row["costs"][g] for g in SCORE_ONLY_GATES if g in row["costs"]}
        row.pop("_d", None)

    lrow = {
        "table": tid, "run": run, "loop_id": lid, "instance_id": spec.get("instance_id"),
        "namespace": spec.get("namespace"), "draw": spec.get("draw"), "n": n, "K": K, "arm": spec.get("arm"),
        "disclosure": spec.get("disclosure"), "proposer_kind": prop.get("kind"),
        "proposer_model": prop.get("model"), "proposer_label": prop.get("label"),
        "done": lj.get("done"), "truncated": lj.get("truncated"), "K_reached": lj.get("K_reached"),
        "exit_reason": lj.get("exit_reason"), "sigma0_ll": sigma0, "su": su, "starter_sd": starter_sd,
        "k_last": k_last, "in_loop_sample": in_sample, "n_edits": len(rows),
        "n_resolved": sum(1 for r in rows if r["resolved"]), "edits": [r["a"] for r in rows],
    }
    return rows, lrow, label_check_failures


def carries(row: dict, g: str) -> bool:
    return row["accepts"].get(g) is not None


def build_strata(rows: list[dict], gates: list[str], kind: str, td: dict) -> dict:
    ns = sorted({r["n"] for r in rows})
    strata: list[tuple[str, list]] = [(f"n={n}", [r for r in rows if r["n"] == n]) for n in ns]
    big = [n for n in ns if n >= 2000]
    if len(big) >= 2:
        strata.append(("n>=2000", [r for r in rows if r["n"] >= 2000]))
    strata.append(("pooled", list(rows)))
    has_sample = td["design"] is not None and td["scope"] == "grid"
    out = {}
    for name, srows in strata:
        res = [r for r in srows if r["resolved"]]
        st = {
            "n_edits": len(srows), "n_resolved": len(res), "n_unresolved": len(srows) - len(res),
            "n_loops": len({r["loop_id"] for r in res}),
            "n_instances": len({r["instance_id"] for r in res}),
            "n_cells": len({(r["instance_id"], r["namespace"], r["draw"]) for r in res}),
            "positive_share": share(sum(1 for r in res if r["label"]), len(res)),
            "gates": {},
            "pairs": {},
            "designed": {},
        }
        for g in gates:
            ge = [r for r in res if carries(r, g) and carries(r, REFERENCE_GATE)]
            st["gates"][g] = {
                "n_edits": len(ge), "n_loops": len({r["loop_id"] for r in ge}),
                "edit_set": "all" if len(ge) == len(res) else "subset",
                "edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in ge),
                "positive_share": share(sum(1 for r in ge if r["label"]), len(ge)),
                "native_rate": share(sum(1 for r in ge if r["accepts"][g] is True), len(ge)),
            }
        missing = [g for g in PAIR if g not in gates]
        pkey = "&".join(PAIR)
        if missing:
            st["pairs"][pkey] = {"n_edits": 0, "missing": missing}
        else:
            pe = [r for r in res if all(carries(r, g) for g in PAIR) and carries(r, REFERENCE_GATE)]
            st["pairs"][pkey] = {"n_edits": len(pe), "n_loops": len({r["loop_id"] for r in pe}),
                                 "edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in pe)}
        st["designed"]["all"] = {"n_edits": len(res),
                                 "edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in res)}
        if has_sample:
            smp = [r for r in res if r["in_loop_sample"] is True]
            st["designed"]["sample"] = {"n_edits": len(smp),
                                        "edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in smp)}
            if td["subsample"]:
                sub = [r for r in smp if r["in_occam_subsample"] is True]
                st["designed"]["subsample"] = {
                    "n_edits": len(sub), "edit_set_sha256": edit_set_sha256((r["loop_id"], r["a"]) for r in sub)}
            else:
                st["designed"]["subsample"] = None
        else:
            st["designed"]["sample"] = None
            st["designed"]["subsample"] = None
        out[name] = st
    return out


# =================================================================================================================
# Main
# =================================================================================================================
def git_state() -> dict:
    def run(*cmd):
        try:
            p = subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
            return p.stdout if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    head = run("rev-parse", "HEAD")
    tracked = run("status", "--porcelain", "--untracked-files=no")
    untracked = run("status", "--porcelain", "--untracked-files=normal")
    return {"commit": head.strip() if head else None,
            "dirty": bool(tracked.strip()) if tracked is not None else None,
            "untracked_entries": (sum(1 for x in untracked.splitlines() if x.startswith("??"))
                                  if untracked is not None else None)}


def package_versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import scipy
        out["scipy"] = scipy.__version__
    except ImportError:
        out["scipy"] = None
    return out


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="analysis.rederive.edits", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--gates-eval-root", default="results/raw/gates-eval")
    ap.add_argument("--table", nargs="+", action="extend", default=None)
    ap.add_argument("--results", nargs="+", action="extend", default=[])
    ap.add_argument("--decisions", nargs="+", action="extend", default=[])
    ap.add_argument("--pins", nargs="+", action="extend", default=[])
    ap.add_argument("--read-k", type=int, default=100)
    ap.add_argument("--records-only", action="store_true")
    ap.add_argument("--try-run", nargs="+", action="extend", default=[])
    ap.add_argument("--no-clock", action="store_true")
    return ap.parse_args(argv)


def run_main(argv) -> int:
    t0_utc, t0_cpu = utc_now(), time.process_time()
    args = parse_args(argv)
    out = Path(args.out)
    tables = []
    for t in (args.table or []):
        if t not in TABLES:
            refuse(f"unknown table {t}")
        tables.append(t)
    for r in args.try_run:
        tables.append(f"try-{r}")
    if not tables:
        tables = list(TABLE_ORDER)
    tables = list(dict.fromkeys(tables))
    pins = Pins(args.pins)
    ctx = Ctx(args, pins)
    for spec_text in args.results:
        t, run, p = parse_table_spec(spec_text, "--results")
        td = table_def(t)
        if run not in [s[0] for s in td["stored"]]:
            refuse(f"--results: {run} is not a stored run of table {t}")
        ctx.results_over[(t, run)] = p
    for spec_text in args.decisions:
        t, run, p = parse_table_spec(spec_text, "--decisions")
        table_def(t)
        ctx.decisions.setdefault(t, []).append((run, p))
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    meta.setdefault("unit", UNIT)
    meta.setdefault("tables", {})
    meta.setdefault("calls", [])
    call = {"command": ["python", "-m", "analysis.rederive.edits", *argv], "start_utc": t0_utc,
            "raw_root": Path(args.raw_root).as_posix(), "gates_eval_root": Path(args.gates_eval_root).as_posix(),
            "pins": pins.files, "built": [], "skipped_existing": []}
    status = 0
    try:
        for tid in tables:
            tdir = out / tid
            if tdir.exists():
                call["skipped_existing"].append(tid)
                print(f"table {tid}: folder exists, skipped ({tdir.as_posix()})")
                continue
            td = table_def(tid)
            tmp = out / f".tmp-{tid}-{os.getpid()}"
            if tmp.exists():
                shutil.rmtree(tmp)
            try:
                res = build_table(td, ctx)
                tmp.mkdir(parents=True)
                write_jsonl(tmp / "edits.jsonl", res["edits"], f"{tid}/edits.jsonl")
                write_jsonl(tmp / "loops.jsonl", res["loops"], f"{tid}/loops.jsonl")
                write_json(tmp / "table.json", res["table"], f"{tid}/table.json")
                if res["sample"] is not None:
                    write_json(tmp / "sample.json", res["sample"], f"{tid}/sample.json")
                ib = write_jsonl(tmp / "inputs.jsonl", res["inputs"], f"{tid}/inputs.jsonl")
                os.replace(tmp, tdir)
            except BaseException:
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
                raise
            t = res["table"]
            meta["tables"][tid] = {
                "mode": t["mode"], "inputs_jsonl_sha256": sha256_bytes(ib), "files_read": len(res["inputs"]),
                "pins_checked": res["pins_checked"], "pins_matched": res["pins_matched"],
                "stored_files": res["stored"], "design_config": res["design"], "built_utc": utc_now(),
            }
            call["built"].append(tid)
            print(f"table {tid} ({t['mode']}): loops evaluated {t['loops']['n_evaluated']}, "
                  f"edits {t['n_edits']}, files read {len(res['inputs'])}, pins checked {res['pins_checked']}; "
                  f"wrote {tdir.as_posix()}")
            print(f"  inputs.jsonl sha256 {meta['tables'][tid]['inputs_jsonl_sha256']}")
            for s in res["stored"]:
                if s["read"]:
                    print(f"  stored {s['path']} sha256 {s['sha256']}")
    except Refusal as r:
        print(f"refused: {r}", file=sys.stderr)
        status = 2
    call["end_utc"] = utc_now()
    call["cpu_seconds"] = time.process_time() - t0_cpu
    call["exit"] = status
    meta["git"] = git_state()
    meta["versions"] = package_versions()
    meta["design_configs"] = [{"path": d[0], "pinned_sha256": d[1]} for d in (SCM_DESIGN, REAL_DESIGN)]
    meta["calls"].append(call)
    meta["end_utc"] = call["end_utc"]
    write_json(meta_path, meta, "meta.json")
    nc = {}
    for tid, info in meta["tables"].items():
        tj = out / tid / "table.json"
        if tj.is_file():
            try:
                for k, v in json.loads(tj.read_text(encoding="utf-8")).get("not_computed", {}).items():
                    nc[f"{tid}:{k}"] = v
            except (OSError, ValueError):
                pass
    values = {"unit": UNIT, "values": {},
              "notes": {"tokens": "this unit has no tokens of its own (sheet docs/rederive/edits.md); its outputs are "
                                  "the per-table files edits.jsonl, loops.jsonl, table.json, sample.json and "
                                  "inputs.jsonl, checked field by field",
                        "tables": sorted(meta["tables"])},
              "not_computed": nc, "seed_scheme": "reproduced", "se": {}}
    write_json(out / "values.json", values, "values.json")
    return status


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _NUMPY_PRELOADED and os.environ.get("_REDERIVE_EDITS_REEXEC") != "1":
        env = dict(os.environ, _REDERIVE_EDITS_REEXEC="1")
        return subprocess.run([sys.executable, "-m", "analysis.rederive.edits", *argv], env=env).returncode
    try:
        return run_main(argv)
    except Refusal as r:
        print(f"refused: {r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
