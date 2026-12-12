"""The gate evaluation's numbers: the second stage of the re-derivation (sheet ``docs/rederive/gates.md``).

Written blind to the original code, from the sheet alone. It reads the shared edit program's tables (the sheet's
section 3.1; ``analysis/rederive/edits.py``), never rebuilds a score, and computes per evaluation (D0), stratum (D2)
and gate (D3): the stratum counts (D4), the matched-acceptance share, the FPRs at matched acceptance and their
difference against effect-size k = 1, the weighted AUC (D5), the Occam/fresh-seed AUC pair (D6), each with the
descriptive 95% percentile interval (D8) of the joint two-stage cluster bootstrap (D7; ``docs/g3-interface.md``
sections 6.1-6.3); the Occam B sweep's copied rows (D9), figure 4's Kendall tau-b (D10), the climb-type rank
statistic (D11) and the non-grid readings (D12).

Run as ``uv run python -m analysis.rederive.gates --out DIR [...]`` (section 8 of the sheet). Everything is computed
in memory first; a refusal prints one line ``refused: <reason>`` on stderr, exits 2 and writes nothing. The console
shows only the number of tables read, of token values written and of tokens not computed, and each file written with
its sha256: never a value, a count of edits, a share, an interval end, an AUC or a rank.
"""

from __future__ import annotations

import os
import sys

# Single-threaded: set before numpy loads (section 8). If numpy was already loaded by an import before this module
# with other settings, ``main`` re-runs the module once in a fresh process with the variables set.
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
import subprocess  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "gates"

# --- settings the source runs recorded (section 3.3) ---------------------------------------------------------------
SEED = 20261016
B_OFFICIAL = 2000
CI = 0.95
REF = "effect_size_k1"
PAIR = ("occam_B32", "fresh_seed")
PAIR_KEY = "&".join(PAIR)
CHUNK = 100  # replicate rows per block; changes no value
TOL_SHARE = 1e-12  # D4's cross-check of positive_share

# --- section 3.1 / D0: the tables, their seed namespaces and edit flags ---------------------------------------------
TABLES = ("scm", "scm-would-accept", "real", "nongrid-m2-d2", "nongrid-m2-k300", "nongrid-m3-second-proposer")
TABLE_NS = {"scm": "scm", "scm-would-accept": "scm", "real": "real", "nongrid-m2-d2": "scm",
            "nongrid-m2-k300": "scm", "nongrid-m3-second-proposer": "scm"}
TABLE_FLAG = {"scm": "accepted", "scm-would-accept": "would_accept", "real": "accepted", "nongrid-m2-d2": "accepted",
              "nongrid-m2-k300": "accepted", "nongrid-m3-second-proposer": "accepted"}
EVAL_TABLE = {"GS": "scm", "GW": "scm-would-accept", "GR": "real", "NG-d2": "nongrid-m2-d2",
              "NG-k300": "nongrid-m2-k300", "NG-glm": "nongrid-m3-second-proposer"}
NONGRID_NOTE = "the input run's loop records are only on the 285H"

# --- section 3.3: the stored files behind each table, in order, with their sha256 ------------------------------------
_SCM_STORED = (
    ("m2-eval-scm/inputs/m2-judge/results.jsonl", "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2"),
    ("m2-eval-scm/inputs/m2-occam/results.jsonl", "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb"),
    ("m2-eval-scm/inputs/m2-fresh-seed/results.jsonl",
     "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66"),
    ("m2-eval-scm/inputs/m2-train-cv/results.jsonl",
     "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c"),
)
_REAL_STORED = (
    ("m3-eval-real/inputs/m3-real-judge/results.jsonl",
     "b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758"),
    ("m3-eval-real/inputs/m3-real-occam/results.jsonl",
     "41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71"),
    ("m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl",
     "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba"),
    ("m3-eval-real/inputs/m3-real-train-cv/results.jsonl",
     "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61"),
)
STORED_PINS = {"scm": _SCM_STORED, "scm-would-accept": _SCM_STORED, "real": _REAL_STORED,
               "nongrid-m2-d2": (), "nongrid-m2-k300": (), "nongrid-m3-second-proposer": ()}
SCM_EDIT_SET_PIN = "489bf928ae4b25ac16e5f46cb79ec2d7c7cf6cc92fa0d06d67f42a413653a8bf"

# --- section 3.2: the climb-type strata ------------------------------------------------------------------------------
ADMISSION_DEFAULT = "results/admission/admission-20261002/meta.json"
ADMISSION_PIN = "e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b"
CLIMBS = ("two_step", "one_step")
CLIMB_SIZES = {"two_step": 7, "one_step": 5}  # PREREG.md:297

# --- D10: tau's six gates, in order ----------------------------------------------------------------------------------
TAU_GATES = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar", "llm_judge")

METRICS = ("matched_rate", "matched_fpr", "matched_fpr_ref", "matched_dfpr", "auc")


class Refusal(Exception):
    """A refusal: one stderr line, exit code 2, nothing written."""


class Absent(Exception):
    """A token's inputs are absent: ``not_computed`` in a try, a refusal in an official run (D13)."""


def refuse(reason: str):
    raise Refusal(reason)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def rel_path(p: Path) -> str:
    q = Path(p).resolve()
    try:
        return q.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return q.as_posix()


def edit_set_sha256(keys) -> str:
    """The edits sheet's D13 form: lines "<loop_id>\\t<a>", sorted as strings, each followed by LF, UTF-8."""
    lines = sorted(f"{lid}\t{int(a)}" for lid, a in keys)
    return sha256_bytes("".join(s + "\n" for s in lines).encode("utf-8"))


def fnum(x):
    """A finite float as a Python float, else None (D5: a point that is not finite is undefined)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# =================================================================================================================
# Inputs
# =================================================================================================================
class Inputs:
    """Reads files as bytes and records each one's path and sha256 (meta.json)."""

    def __init__(self):
        self.read: dict[str, str] = {}

    def bytes(self, path: Path) -> bytes:
        try:
            b = Path(path).read_bytes()
        except OSError:
            refuse(f"cannot read {rel_path(path)}")
        h = sha256_bytes(b)
        key = rel_path(path)
        if key in self.read and self.read[key] != h:
            refuse(f"{key} changed while it was read")
        self.read[key] = h
        return b

    def json(self, path: Path):
        b = self.bytes(path)
        try:
            return json.loads(b.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            refuse(f"{rel_path(path)} is not valid JSON")

    def jsonl(self, path: Path) -> list:
        b = self.bytes(path)
        out = []
        try:
            text = b.decode("utf-8")
        except UnicodeDecodeError:
            refuse(f"{rel_path(path)} is not UTF-8")
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                refuse(f"{rel_path(path)}: line {i + 1} is not JSON")
            if not isinstance(obj, dict):
                refuse(f"{rel_path(path)}: line {i + 1} is not an object")
            out.append(obj)
        return out


# =================================================================================================================
# D7: the generator and the two-stage multiplicities (docs/g3-interface.md sections 6.1-6.2)
# =================================================================================================================
def seed_string(parts) -> str:
    return "/".join([str(SEED)] + [str(p) for p in parts])


def make_generator(parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED] + [zlib.crc32(str(p).encode("utf-8"))
                                                                  for p in parts]))


def multiplicities(unit_instances: list, B: int, G: np.random.Generator) -> np.ndarray:
    """Section 6.2: the (B, U) multiplicity matrix of the units (in their order) under generator G."""
    U = len(unit_instances)
    first: dict = {}
    groups: list[list[int]] = []
    for i, inst in enumerate(unit_instances):
        if inst not in first:
            first[inst] = len(groups)
            groups.append([])
        groups[first[inst]].append(i)
    garr = [np.asarray(g, dtype=np.int64) for g in groups]
    I = len(garr)
    W = np.zeros((B, U), dtype=np.int64)
    for b in range(B):
        if I == 0:
            continue
        drawn = [0] if I == 1 else G.integers(0, I, I)
        row = W[b]
        for gi in drawn:
            grp = garr[int(gi)]
            u = len(grp)
            idx = G.integers(0, u, u)
            np.add.at(row, grp[idx], 1)
    return W.astype(np.float64)


# =================================================================================================================
# D5: a gate's quantities under weights
# =================================================================================================================
class Grouping:
    """Edits grouped by distinct score value (exact equality), groups in ascending order of value."""

    def __init__(self, s: np.ndarray):
        uniq, inv = np.unique(s, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        self.order = np.argsort(inv, kind="stable")
        sinv = inv[self.order]
        self.starts = np.flatnonzero(np.r_[True, sinv[1:] != sinv[:-1]]) if len(sinv) else np.zeros(0, np.int64)
        self.K = len(uniq)

    def sums(self, M: np.ndarray) -> np.ndarray:
        """(R, nE) weights -> (R, K) per-group sums, ascending score."""
        return np.add.reduceat(M[:, self.order], self.starts, axis=1)


def auc_from(P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """D5's AUC from per-group positive and negative weights in ascending score order."""
    cumN = np.cumsum(N, axis=1)
    below = cumN - N
    num = np.sum(P * (below + 0.5 * N), axis=1)
    den = np.sum(P, axis=1) * np.sum(N, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def matched_fpr_from(Wd: np.ndarray, Fd: np.ndarray, m: np.ndarray) -> np.ndarray:
    """D5's FPR at matched acceptance from per-group weights W_k and false-positive weights F_k, groups ordered from
    the highest score to the lowest, with target weight m per replicate."""
    R = Wd.shape[0]
    C = np.cumsum(Wd, axis=1)
    G = np.cumsum(Fd, axis=1)
    C_last = C[:, -1]
    M = np.minimum(m, C_last)
    tol = 1e-9 * np.maximum(1.0, C_last)
    j = np.argmax(C >= (M - tol)[:, None], axis=1)
    r = np.arange(R)
    Wj, Cj, Gj, Fj = Wd[r, j], C[r, j], G[r, j], Fd[r, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(Wj > 0, np.clip((M - (Cj - Wj)) / np.where(Wj > 0, Wj, 1.0), 0.0, 1.0), 0.0)
        fp = (Gj - Fj) + f * Fj
        fp = np.where(M <= tol, 0.0, fp)
        return np.where(M > 0, fp / np.where(M > 0, M, 1.0), np.nan)


def compute_set(y: np.ndarray, a: np.ndarray, cells: np.ndarray, svecs: dict, W: np.ndarray | None):
    """On one edit set: the point (all weights 1) and, when W is given, the replicates (weights W[:, cells]).
    Returns {"point": {...}, "reps": {...}} with keys "tot", "m", "rate", and per score name (auc, fpr)."""
    nE = len(y)
    names = list(svecs)

    def nan_block(R):
        out = {"rate": np.full(R, np.nan)}
        for nm in names:
            out[nm] = (np.full(R, np.nan), np.full(R, np.nan))
        return out

    if nE == 0:
        return {"point": nan_block(1), "reps": nan_block(W.shape[0]) if W is not None else None}
    groups = {nm: Grouping(np.asarray(svecs[nm], dtype=np.float64)) for nm in names}
    notneg = 1.0 - y

    def block(Wm: np.ndarray) -> dict:
        tot = Wm.sum(axis=1)
        m = (Wm * a).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(tot > 0, m / np.where(tot > 0, tot, 1.0), np.nan)
        yw = Wm * y
        nw = Wm * notneg
        out = {"rate": rate}
        for nm, gr in groups.items():
            Wg = gr.sums(Wm)
            Pg = gr.sums(yw)
            Ng = gr.sums(nw)
            out[nm] = (auc_from(Pg, Ng), matched_fpr_from(Wg[:, ::-1], Ng[:, ::-1], m))
        return out

    point = block(np.ones((1, nE), dtype=np.float64))
    reps = None
    if W is not None:
        B = W.shape[0]
        parts = []
        for c0 in range(0, B, CHUNK):
            parts.append(block(W[c0:c0 + CHUNK][:, cells]))
        reps = {"rate": np.concatenate([p["rate"] for p in parts]) if parts else np.zeros(0)}
        for nm in names:
            reps[nm] = (np.concatenate([p[nm][0] for p in parts]) if parts else np.zeros(0),
                        np.concatenate([p[nm][1] for p in parts]) if parts else np.zeros(0))
    return {"point": point, "reps": reps}


def interval(reps: np.ndarray):
    """D8: finite replicates only (the rest counted); numpy's default quantile at q and 1 - q."""
    q = (1.0 - CI) / 2.0
    kept = reps[np.isfinite(reps)]
    undefined = int(reps.size - kept.size)
    if kept.size == 0:
        return None, None, undefined
    return float(np.quantile(kept, q)), float(np.quantile(kept, 1.0 - q)), undefined


# =================================================================================================================
# One evaluation's table (section 3.1)
# =================================================================================================================
class Table:
    def __init__(self, tid: str, source: str, edits_root: Path, inputs: Inputs, official: bool):
        self.tid, self.source = tid, source
        self.dir = edits_root / source
        self.official = official
        self.checks: dict = {}
        p_e, p_l, p_t = self.dir / "edits.jsonl", self.dir / "loops.jsonl", self.dir / "table.json"
        self.present = p_e.is_file() and p_l.is_file() and p_t.is_file()
        if not self.present:
            return
        self.table = inputs.json(p_t)
        if not isinstance(self.table, dict):
            refuse(f"{rel_path(p_t)} is not an object")
        self.loops = inputs.jsonl(p_l)
        self.edits = inputs.jsonl(p_e)
        self.files = {k: rel_path(p) for k, p in (("edits.jsonl", p_e), ("loops.jsonl", p_l), ("table.json", p_t))}
        self._check_table_json()
        self._read_loops()
        self._read_edits()
        self._gate_vectors()
        self._strata()

    # ---- table.json: settings, not_computed, not_read ---------------------------------------------------------
    def _check_table_json(self):
        t = self.table
        nc = t.get("not_computed")
        if nc is None:
            nc_names = []
        elif isinstance(nc, dict):
            nc_names = list(nc)
        elif isinstance(nc, list):
            nc_names = [x for x in nc if isinstance(x, str)]
        else:
            refuse(f"table {self.tid}: not_computed has an unexpected form")
        self.not_computed = {k: (nc.get(k) if isinstance(nc, dict) else "not computed") for k in nc_names}
        nr = t.get("not_read")
        self.not_read = list(nr) if isinstance(nr, list) else ([] if nr is None else [nr])
        gates = t.get("gates")
        if not isinstance(gates, list) or not all(isinstance(g, str) for g in gates):
            refuse(f"table {self.tid}: table.json has no gate list")
        self.all_gates = list(gates)
        self.gates = [g for g in gates if g not in self.not_computed]
        settings = t.get("settings") if isinstance(t.get("settings"), dict) else {}
        # the stored files (section 3.3)
        stored = settings.get("stored_files")
        stored = stored if isinstance(stored, list) else []
        expected = STORED_PINS[self.tid]
        ok = len(stored) == len(expected)
        if ok:
            for e, (relp, pin) in zip(stored, expected):
                path = str(e.get("path", "")).replace("\\", "/") if isinstance(e, dict) else ""
                if not (isinstance(e, dict) and path.endswith(relp) and e.get("sha256") == pin
                        and e.get("read") is True):
                    ok = False
                    break
        self.checks["stored_files_match_section_3_3"] = ok
        flag = settings.get("edit_flag")
        self.checks["edit_flag"] = flag
        self.checks["edit_flag_expected"] = TABLE_FLAG[self.tid]
        if self.official:
            if self.not_computed:
                refuse(f"table {self.tid}: table.json lists not_computed entries (official run)")
            if self.not_read:
                refuse(f"table {self.tid}: table.json lists stored files not read (official run)")
            if not ok:
                refuse(f"table {self.tid}: table.json's stored files are not section 3.3's, in order, with their "
                       "sha256s")
            if flag != TABLE_FLAG[self.tid]:
                refuse(f"table {self.tid}: edit flag is not {TABLE_FLAG[self.tid]}")

    # ---- loops.jsonl: the cells (D7) ------------------------------------------------------------------------
    def _read_loops(self):
        self.loop_map: dict[str, dict] = {}
        for ln in self.loops:
            lid = ln.get("loop_id")
            if not isinstance(lid, str):
                refuse(f"table {self.tid}: a loops.jsonl line has no loop_id")
            if lid in self.loop_map:
                refuse(f"table {self.tid}: loop {lid} appears twice in loops.jsonl")
            if not is_int(ln.get("draw")):
                refuse(f"table {self.tid}: loop {lid} has no integer draw")
            if not isinstance(ln.get("instance_id"), str) or not isinstance(ln.get("namespace"), str):
                refuse(f"table {self.tid}: loop {lid} lacks instance_id or namespace")
            if not is_int(ln.get("n")):
                refuse(f"table {self.tid}: loop {lid} has no integer n")
            self.loop_map[lid] = ln
        cells = sorted({(ln["instance_id"], ln["namespace"], int(ln["draw"])) for ln in self.loops},
                       key=lambda c: (c[0], c[1], c[2]))
        self.cells = cells
        self.cell_index = {c: i for i, c in enumerate(cells)}

    # ---- edits.jsonl: rows (D1, D3) -------------------------------------------------------------------------
    def _read_edits(self):
        n = len(self.edits)
        self.y = np.zeros(n, dtype=np.float64)
        self.resolved = np.zeros(n, dtype=bool)
        self.nval = np.zeros(n, dtype=np.int64)
        self.cell = np.zeros(n, dtype=np.int64)
        self.inst: list[str] = []
        self.keys: list[tuple[str, int]] = []
        seen = set()
        known = set(self.all_gates)
        for i, r in enumerate(self.edits):
            lid, a = r.get("loop_id"), r.get("a")
            if not isinstance(lid, str) or not is_int(a):
                refuse(f"table {self.tid}: an edit has a malformed key")
            if (lid, a) in seen:
                refuse(f"table {self.tid}: edit table inconsistent (a repeated edit key)")
            seen.add((lid, a))
            if "table" in r and r["table"] != self.source:
                refuse(f"table {self.tid}: an edit names another table")
            ln = self.loop_map.get(lid)
            if ln is None:
                refuse(f"table {self.tid}: an edit's loop {lid} is not in loops.jsonl")
            for f in ("instance_id", "namespace", "draw", "n"):
                if r.get(f) != ln.get(f) or type(r.get(f)) is not type(ln.get(f)):
                    refuse(f"table {self.tid}: edit of loop {lid}: field {f} differs from its loop line")
            if not isinstance(r.get("resolved"), bool):
                refuse(f"table {self.tid}: edit of loop {lid}: resolved is not a boolean")
            lab = r.get("label")
            if lab is not None and not isinstance(lab, bool):
                refuse(f"table {self.tid}: edit of loop {lid}: label is not a boolean or null")
            for fld in ("scores", "accepts", "costs"):
                if not isinstance(r.get(fld, {}), dict):
                    refuse(f"table {self.tid}: edit of loop {lid}: {fld} is not an object")
            sc = r.get("scores", {})
            extra = [g for g in sc if g not in known]
            if extra:
                refuse(f"table {self.tid}: edit table inconsistent (a score of a gate outside table.json's gates)")
            self.resolved[i] = r["resolved"]
            self.y[i] = 1.0 if (r["resolved"] and lab is True) else 0.0
            self.nval[i] = int(r["n"])
            self.cell[i] = self.cell_index[(r["instance_id"], r["namespace"], int(r["draw"]))]
            self.inst.append(r["instance_id"])
            self.keys.append((lid, a))

    # ---- D2: strata ------------------------------------------------------------------------------------------
    def _strata(self):
        ns = sorted({int(v) for v in self.nval.tolist()})
        strata: list[tuple[str, np.ndarray]] = [(f"n={n}", np.flatnonzero(self.nval == n)) for n in ns]
        big = [n for n in ns if n >= 2000]
        if len(big) >= 2:
            strata.append(("n>=2000", np.flatnonzero(self.nval >= 2000)))
        strata.append(("pooled", np.arange(len(self.edits))))
        self.strata = dict(strata)

    # ---- D3: per gate, which rows carry it and their scores (computed once) ------------------------------------
    def _gate_vectors(self):
        n = len(self.edits)
        self.mask: dict[str, np.ndarray] = {}
        self.svec: dict[str, np.ndarray] = {}
        self.sbad: dict[str, np.ndarray] = {}
        for g in self.gates:
            m = np.zeros(n, dtype=bool)
            v = np.zeros(n, dtype=np.float64)
            bad = np.zeros(n, dtype=bool)
            for i, r in enumerate(self.edits):
                sc = r.get("scores", {})
                if g not in sc:
                    continue
                m[i] = True
                s = sc[g]
                if s is None:
                    v[i] = -math.inf  # a stored gate's "no score" ranks below every scored edit (PREREG.md:850)
                elif is_num(s) and not math.isnan(float(s)):
                    v[i] = float(s)
                else:
                    bad[i] = True  # a NaN or a non-number: refused if it enters an edit set
            self.mask[g], self.svec[g], self.sbad[g] = m, v, bad
        acc = np.full(n, -1.0)
        for i, r in enumerate(self.edits):
            x = r.get("accepts", {}).get(REF)
            if isinstance(x, bool):
                acc[i] = 1.0 if x else 0.0
        self.ref_acc = acc

    def carries(self, i: int, g: str) -> bool:
        return g in self.mask and bool(self.mask[g][i])

    def gate_edits(self, rows: np.ndarray, gates) -> np.ndarray:
        """The resolved rows of ``rows`` carrying every gate of ``gates`` and the reference, in row order."""
        sel = self.resolved[rows].copy()
        for g in list(gates) + [REF]:
            if g not in self.mask:
                return np.zeros(0, dtype=np.int64)
            sel &= self.mask[g][rows]
        return np.asarray(rows[sel], dtype=np.int64)

    def score_vec(self, E: np.ndarray, g: str) -> np.ndarray:
        if self.sbad[g][E].any():
            refuse(f"table {self.tid}: gate {g} has a NaN or non-numeric score on an edit it scores")
        return self.svec[g][E].copy()

    def ref_accepts(self, E: np.ndarray) -> np.ndarray:
        out = self.ref_acc[E]
        if (out < 0).any():
            refuse(f"table {self.tid}: the reference's own-rule decision is not a boolean")
        return out.copy()

    def absent_reason(self, g: str) -> str:
        if g in self.not_computed:
            why = self.not_computed[g]
            return (f"gate {g} not computed in table {self.source} ({why}; the attempts' arrays.npz are only on the "
                    "285H)")
        nr = ", ".join(str(x.get("run", x)) if isinstance(x, dict) else str(x) for x in self.not_read)
        if nr:
            return (f"gate {g} absent from table {self.source} (stored files not read: {nr}; inputs only on the "
                    "285H)")
        return f"gate {g} absent from table {self.source}"


# =================================================================================================================
# One evaluation: the joint draw (D7) and every stratum and gate (D3-D6, D8)
# =================================================================================================================
class Evaluation:
    def __init__(self, code: str, table: Table, ns: str, B: int):
        self.code, self.t, self.ns, self.B = code, table, ns, B
        self.parts = ("bootstrap", ns, "joint")
        self.seed_string = seed_string(self.parts)
        G = make_generator(self.parts)
        self.W = multiplicities([c[0] for c in table.cells], B, G)
        self.W_sha256 = sha256_bytes(np.ascontiguousarray(self.W).tobytes())
        self.res: dict = {}  # (stratum, gate) -> {"n_edits", point/rep per metric, "usd"}
        self.pairs: dict = {}  # stratum -> {...}
        self.counts: dict = {}  # stratum -> D4 counts
        self._run()

    def _run(self):
        t = self.t
        for s, rows in t.strata.items():
            res_rows = rows[t.resolved[rows]]
            n_res = int(res_rows.size)
            self.counts[s] = {
                "n_edits": int(rows.size),
                "n_resolved": n_res,
                "n_instances": len({t.inst[i] for i in res_rows.tolist()}),
                "positive_share": (float(t.y[res_rows].sum()) / n_res) if n_res else None,
            }
            # gates grouped by identical edit set, so the reference is computed once per set
            by_set: dict[bytes, tuple[np.ndarray, list[str]]] = {}
            for g in t.gates:
                E = t.gate_edits(rows, [g])
                if E.size == 0:
                    continue  # no resolved row of the stratum carries the gate (and the reference): absent here (D3)
                key = E.tobytes()
                by_set.setdefault(key, (E, []))[1].append(g)
            for key, (E, gl) in by_set.items():
                y, a, cells = t.y[E], t.ref_accepts(E), t.cell[E]
                svecs = {REF: t.score_vec(E, REF)}
                for g in gl:
                    if g != REF:
                        svecs[g] = t.score_vec(E, g)
                out = compute_set(y, a, cells, svecs, self.W)
                for g in gl:
                    self.res[(s, g)] = self._entry(E, g, out)
            # D6: the Occam pair
            if all(g in t.gates for g in PAIR):
                P = t.gate_edits(rows, PAIR)
                if P.size:
                    svecs = {g: t.score_vec(P, g) for g in PAIR}
                    out = compute_set(t.y[P], t.ref_accepts(P), t.cell[P], svecs, self.W)
                    pt = {g: out["point"][g][0][0] for g in PAIR}
                    rp = {g: out["reps"][g][0] for g in PAIR}
                    self.pairs[s] = {"n_edits": int(P.size), "auc_point": pt, "auc_reps": rp,
                                     "diff_point": pt[PAIR[0]] - pt[PAIR[1]],
                                     "diff_reps": rp[PAIR[0]] - rp[PAIR[1]]}

    def _entry(self, E: np.ndarray, g: str, out: dict) -> dict:
        t = self.t
        pt, rp = out["point"], out["reps"]
        e = {"n_edits": int(E.size), "point": {}, "reps": {}}
        e["point"]["matched_rate"] = float(pt["rate"][0])
        e["reps"]["matched_rate"] = rp["rate"]
        auc_p, fpr_p = pt[g]
        auc_r, fpr_r = rp[g]
        _, fref_p = pt[REF]
        _, fref_r = rp[REF]
        e["point"]["auc"] = float(auc_p[0])
        e["reps"]["auc"] = auc_r
        e["point"]["matched_fpr"] = float(fpr_p[0])
        e["reps"]["matched_fpr"] = fpr_r
        e["point"]["matched_fpr_ref"] = float(fref_p[0])
        e["reps"]["matched_fpr_ref"] = fref_r
        e["point"]["matched_dfpr"] = float(fpr_p[0] - fref_p[0])
        e["reps"]["matched_dfpr"] = fpr_r - fref_r
        # extra dollars per decision (point only): null when any edit lacks costs[g].extra_usd
        usd = []
        for i in E.tolist():
            c = t.edits[i].get("costs", {}).get(g)
            v = c.get("extra_usd") if isinstance(c, dict) else None
            if not is_num(v) or not math.isfinite(float(v)):
                usd = None
                break
            usd.append(float(v))
        e["usd"] = float(np.mean(np.asarray(usd, dtype=np.float64))) if usd else None
        return e

    # ---- lookups for tokens -----------------------------------------------------------------------------------
    def stratum(self, s: str) -> dict:
        if s not in self.counts:
            raise Absent(f"stratum {s} absent from table {self.t.source}")
        return self.counts[s]

    def gate(self, s: str, g: str) -> dict:
        self.stratum(s)
        if (s, g) not in self.res:
            if g in self.t.gates:
                raise Absent(f"gate {g} has no edit in stratum {s} of table {self.t.source}")
            raise Absent(self.t.absent_reason(g))
        return self.res[(s, g)]

    def pair(self, s: str) -> dict:
        self.stratum(s)
        if s not in self.pairs:
            for g in PAIR:
                if g not in self.t.gates:
                    raise Absent(self.t.absent_reason(g))
            raise Absent(f"no edit carries both {PAIR[0]} and {PAIR[1]} in stratum {s} of table {self.t.source}")
        return self.pairs[s]

    # ---- D4 cross-check against table.json ---------------------------------------------------------------------
    def cross_check(self) -> int:
        tj = self.t.table.get("strata")
        if not isinstance(tj, dict) or set(tj) != set(self.counts):
            refuse(f"edit table inconsistent: table {self.t.source}'s strata differ")
        n = 0
        for s, c in self.counts.items():
            ts = tj[s]
            if not isinstance(ts, dict):
                refuse(f"edit table inconsistent: table {self.t.source} stratum {s}")
            for f in ("n_edits", "n_resolved", "n_instances"):
                if not is_int(ts.get(f)) or ts.get(f) != c[f]:
                    refuse(f"edit table inconsistent: table {self.t.source} stratum {s} field {f}")
                n += 1
            a, b = ts.get("positive_share"), c["positive_share"]
            if (a is None) != (b is None) or (a is not None and abs(float(a) - b) > TOL_SHARE):
                refuse(f"edit table inconsistent: table {self.t.source} stratum {s} field positive_share")
            n += 1
            tg = ts.get("gates") if isinstance(ts.get("gates"), dict) else {}
            for g in self.t.gates:
                mine = self.res[(s, g)]["n_edits"] if (s, g) in self.res else 0
                if g not in tg or not isinstance(tg[g], dict) or tg[g].get("n_edits") != mine:
                    refuse(f"edit table inconsistent: table {self.t.source} stratum {s} gate {g} n_edits")
                n += 1
        return n

    # ---- exports ------------------------------------------------------------------------------------------------
    def export_arrays(self) -> dict:
        arrs = {}
        for (s, g), e in self.res.items():
            for mtr in METRICS:
                arrs[f"{s}/{g}/{mtr}"] = np.asarray(e["reps"][mtr], dtype=np.float64)
        for s, p in self.pairs.items():
            for g in PAIR:
                arrs[f"{s}/{PAIR_KEY}/{g}/auc"] = np.asarray(p["auc_reps"][g], dtype=np.float64)
        return arrs


# =================================================================================================================
# CG: the climb strata (section 3.2, D11)
# =================================================================================================================
def read_climb(args, inputs: Inputs) -> tuple[dict, dict]:
    p = Path(args.admission)
    b = inputs.bytes(p)
    if sha256_bytes(b) != ADMISSION_PIN:
        refuse(f"{rel_path(p)}: sha256 differs from the pin of section 3.2")
    try:
        rec = json.loads(b.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse(f"{rel_path(p)} is not valid JSON")
    adm = rec.get("admitted") if isinstance(rec, dict) else None
    if not isinstance(adm, list):
        refuse(f"{rel_path(p)} has no admitted list")
    climb_of: dict[str, str] = {}
    for e in adm:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("measured_climb"), str):
            refuse("an admission entry lacks id or measured_climb")
        if e["id"] in climb_of:
            refuse("an instance id is listed twice in the admission record")
        if e["measured_climb"] not in CLIMBS:
            refuse("an admission entry's measured_climb is neither two_step nor one_step")
        climb_of[e["id"]] = e["measured_climb"]
    cards_match = True
    for iid, c in climb_of.items():
        card = inputs.json(Path(args.instances_dir) / f"{iid}.json")
        mc = (((card or {}).get("meta") or {}).get("admission") or {}).get("measured_climb") \
            if isinstance(card, dict) else None
        if mc != c:
            cards_match = False
            refuse(f"instance card {iid}: meta.admission.measured_climb differs from the admission record")
    sizes = {c: sum(1 for v in climb_of.values() if v == c) for c in CLIMBS}
    if sizes != CLIMB_SIZES:
        refuse("the climb strata's sizes differ from PREREG.md:297")
    return climb_of, {"admission_sha256_matches_pin": True, "cards_equal_admission": cards_match,
                      "sizes_equal_prereg": True}


def climb_points(t: Table, climb_of: dict) -> dict:
    """D11: per (climb, n-stratum, gate) the unrounded matched_dfpr point (or None) and whether the gate has edits."""
    for iid in set(t.inst) | {ln["instance_id"] for ln in t.loops}:
        if iid not in climb_of:
            refuse(f"table {t.source}: instance {iid} is in no climb stratum")
    out: dict = {}
    for c in CLIMBS:
        for n in (200, 2000):
            rows = np.asarray([i for i in range(len(t.edits)) if int(t.nval[i]) == n and climb_of[t.inst[i]] == c],
                              dtype=np.int64)
            for g in t.gates:
                E = t.gate_edits(rows, [g])
                if E.size == 0:
                    out[(c, n, g)] = (None, False)
                    continue
                svecs = {REF: t.score_vec(E, REF)}
                if g != REF:
                    svecs[g] = t.score_vec(E, g)
                res = compute_set(t.y[E], t.ref_accepts(E), t.cell[E], svecs, None)
                d = float(res["point"][g][1][0] - res["point"][REF][1][0])
                out[(c, n, g)] = (fnum(d), True)
    return out


# =================================================================================================================
# The tokens (section 5)
# =================================================================================================================
AB = {"bmcn": "bonferroni_mcnemar", "far": "fresh_agent_recovery", "fseed": "fresh_seed", "judge": "llm_judge",
      "occam": "occam_B32", "rsign": "reuse_sign", "split": "split_validation", "tcv": "train_cv",
      "tout": "thresholdout"}
T6_GATES = ("bonferroni_mcnemar", "fresh_agent_recovery", "fresh_seed", "llm_judge", "occam_B32", "reuse_sign",
            "split_validation", "thresholdout", "train_cv")
SUBSET_OTHERS = ("train_cv", "fresh_agent_recovery", "occam_B32")


def token_specs() -> list[tuple[str, tuple]]:
    """Every token id of the sheet's section 5, once, with how it is computed."""
    T: list[tuple[str, tuple]] = []

    def q(tid, ev, s, g, metric, with_ci=True):
        T.append((tid, ("q", ev, s, g, metric, None)))
        if with_ci:
            T.append((tid + "_hi", ("q", ev, s, g, metric, "hi")))
            T.append((tid + "_lo", ("q", ev, s, g, metric, "lo")))

    T.append(("C43.instances", ("count", "GS", "n>=2000", "n_instances")))
    q("C47.auc", "GS", "n=200", REF, "auc")
    q("C47.fpr", "GS", "n=200", REF, "matched_fpr")
    q("C47.share", "GS", "n=200", REF, "matched_rate", with_ci=False)
    for ab, g in AB.items():
        q(f"C48.{ab}", "GS", "n=200", g, "matched_dfpr")
    T.append(("C48.subset_edits", ("gate_count", "GS", "n=200", "fresh_seed")))
    for ab, g in AB.items():
        q(f"C49.{ab}", "GS", "n>=2000", g, "matched_dfpr")
    for name, s in (("d_n200", "n=200"), ("d_n2000p", "n>=2000")):
        T.append((f"C50.{name}", ("pair", "GS", s, None)))
        T.append((f"C50.{name}_hi", ("pair", "GS", s, "hi")))
        T.append((f"C50.{name}_lo", ("pair", "GS", s, "lo")))
    T.append(("C51.share_n200", ("count", "GS", "n=200", "positive_share")))
    T.append(("C51.share_n2000p", ("count", "GS", "n>=2000", "positive_share")))
    T.append(("C52.bmcn_all", ("alias", "C48.bmcn")))
    T.append(("C52.split_all", ("alias", "C48.split")))
    for ab in ("far", "judge", "occam"):
        T.append((f"C57.{ab}", ("usd", "GS", "n=200", AB[ab])))
    for g in T6_GATES:
        q(f"T6.auc.n200.{g}", "GS", "n=200", g, "auc", with_ci=False)
    for g in T6_GATES + (REF,):
        q(f"T6.auc.n2000p.{g}", "GS", "n>=2000", g, "auc", with_ci=False)
    q("T6.ref_fpr_n2000p", "GS", "n>=2000", REF, "matched_fpr")
    q("T6.ref_share_n2000p", "GS", "n>=2000", REF, "matched_rate", with_ci=False)
    q("C52.bmcn", "GW", "n=200", "bonferroni_mcnemar", "matched_dfpr", with_ci=False)
    q("C52.split", "GW", "n=200", "split_validation", "matched_dfpr")
    for b, g in (("b0", "fresh_agent_recovery"), ("b16", "occam_B16"), ("b32", "occam_B32"),
                 ("b64", "occam_B64")):
        q(f"C53.{b}", "GS", "pooled", g, "matched_dfpr")
        T.append((f"C53.{b}_edits", ("gate_count", "GS", "pooled", g)))
    T.append(("C66.tau_n200", ("tau", "n=200")))
    T.append(("C66.tau_n2000", ("tau", "n=2000")))
    for ab, g in AB.items():
        q(f"C72.{ab}", "GR", "n=200", g, "matched_dfpr")
    T.append(("C72.subset_edits", ("gate_count", "GR", "n=200", "fresh_seed")))
    T.append(("C73.n200", ("count", "GR", "n=200", "positive_share")))
    T.append(("C73.n2000", ("count", "GR", "n=2000", "positive_share")))
    T.append(("C73.pooled", ("count", "GR", "pooled", "positive_share")))
    T.append(("C74.auc_diff", ("pair", "GR", "pooled", None)))
    T.append(("C74.auc_diff_hi", ("pair", "GR", "pooled", "hi")))
    T.append(("C74.auc_diff_lo", ("pair", "GR", "pooled", "lo")))
    for ab in ("far", "fseed", "occam", "tcv"):
        q(f"C74.{ab}", "GR", "pooled", AB[ab], "matched_dfpr")
    T.append(("R27.edits_n200", ("count", "GR", "n=200", "n_edits")))
    q("R27.ref_fpr_n200", "GR", "n=200", REF, "matched_fpr")
    q("R27.ref_share_n200", "GR", "n=200", REF, "matched_rate", with_ci=False)
    for name, c, g in (("one_cv", "one_step", "train_cv"), ("one_fresh", "one_step", "fresh_seed"),
                       ("two_cv", "two_step", "train_cv"), ("two_fresh", "two_step", "fresh_seed")):
        T.append((f"C93.{name}", ("climb", c, g)))
    q("C94.d2", "NG-d2", "n=2000", "split_validation", "matched_dfpr")
    q("C94.glm_n200", "NG-glm", "n=200", "split_validation", "matched_dfpr")
    q("C94.glm_pooled", "NG-glm", "pooled", "split_validation", "matched_dfpr")
    q("C94.k300", "NG-k300", "pooled", "split_validation", "matched_dfpr")
    return T


class Tokens:
    def __init__(self, evals: dict, climb: dict | None, climb_err: str | None, official: bool, B: int):
        self.evals, self.climb, self.climb_err = evals, climb, climb_err
        self.official, self.B = official, B
        self.values: dict = {}
        self.notes: dict = {}
        self.not_computed: dict = {}

    def ev(self, code: str):
        e = self.evals.get(code)
        if isinstance(e, str):
            raise Absent(e)
        return e

    def compute(self, tid: str, spec: tuple):
        kind = spec[0]
        if kind == "alias":
            src = spec[1]
            if src in self.not_computed:
                raise Absent(self.not_computed[src])
            if src in self.notes:
                self.notes[tid] = self.notes[src]
            return self.values[src]
        if kind == "count":
            _, code, s, field = spec
            c = self.ev(code).stratum(s)
            v = c[field]
            if v is None:
                self.notes[tid] = "undefined: the stratum has no resolved edit"
            return v
        if kind == "gate_count":
            _, code, s, g = spec
            e = self.ev(code)
            v = e.gate(s, g)["n_edits"]
            if tid.endswith("subset_edits"):
                parts = []
                for og in SUBSET_OTHERS:
                    try:
                        parts.append(f"{og} {e.gate(s, og)['n_edits']}")
                    except Absent:
                        parts.append(f"{og} absent")
                self.notes[tid] = "n_edits of the other sampled gates in the same stratum: " + ", ".join(parts)
            return v
        if kind == "q":
            _, code, s, g, metric, end = spec
            e = self.ev(code).gate(s, g)
            if end is None:
                v = fnum(e["point"][metric])
                if v is None:
                    self.notes[tid] = "undefined: a denominator is not above 0 on the full sample"
                return v
            lo, hi, und = interval(np.asarray(e["reps"][metric], dtype=np.float64))
            v = hi if end == "hi" else lo
            self.notes[tid] = f"undefined replicates left out: {und} of {self.B}"
            if v is None:
                self.notes[tid] += "; no defined replicate"
            return v
        if kind == "pair":
            _, code, s, end = spec
            p = self.ev(code).pair(s)
            if end is None:
                v = fnum(p["diff_point"])
                if v is None:
                    self.notes[tid] = "undefined: an AUC of the pair has no value on the full sample"
                return v
            lo, hi, und = interval(np.asarray(p["diff_reps"], dtype=np.float64))
            v = hi if end == "hi" else lo
            self.notes[tid] = f"undefined replicates left out: {und} of {self.B}"
            if v is None:
                self.notes[tid] += "; no defined replicate"
            return v
        if kind == "usd":
            _, code, s, g = spec
            v = self.ev(code).gate(s, g)["usd"]
            if v is None:
                self.notes[tid] = "null: an edit of the gate's set has no logged extra_usd"
            return v
        if kind == "tau":
            return self.tau(tid, spec[1])
        if kind == "climb":
            return self.climb_stat(tid, spec[1], spec[2])
        refuse(f"internal: unknown token kind {kind}")

    def tau(self, tid: str, s: str):
        import scipy.stats
        xs, ys = [], []
        for code, vec in (("GS", xs), ("GR", ys)):
            e = self.ev(code)
            for g in TAU_GATES:
                v = fnum(e.gate(s, g)["point"]["matched_dfpr"])
                if v is None:
                    if self.official:
                        refuse(f"{tid}: a point of tau's six gates is undefined")
                    raise Absent(f"a point of tau's six gates is undefined in stratum {s} (try)")
                vec.append(float(np.round(v, 12)))
        r = scipy.stats.kendalltau(np.asarray(xs), np.asarray(ys), variant="b")
        tau = fnum(r.statistic)
        note = "all twelve rounded points defined: true"
        if tau is None:
            note += "; tau-b has no value (a ranking all tied)"
        self.notes[tid] = note
        return tau

    def climb_stat(self, tid: str, c: str, g: str):
        if self.climb is None:
            raise Absent(self.climb_err or "the scm table is absent")
        if (c, 200, g) not in self.climb:
            raise Absent(self.evals["GS"].t.absent_reason(g) if not isinstance(self.evals.get("GS"), str)
                         else "the scm table is absent")
        p200, h200 = self.climb[(c, 200, g)]
        p2000, h2000 = self.climb[(c, 2000, g)]
        if p200 is None or p2000 is None:
            why = []
            if not h200 or not h2000:
                why.append("the gate has no edit in a climb n-stratum")
            else:
                why.append("a per-stratum point is undefined")
            self.notes[tid] = "both per-stratum points defined: false (" + "; ".join(why) + ")"
            return None
        self.notes[tid] = "both per-stratum points defined: true"
        return fnum(np.round((p200 + p2000) / 2, 12))

    def run(self, specs):
        for tid, spec in specs:
            try:
                v = self.compute(tid, spec)
            except Absent as a:
                if self.official:
                    refuse(f"{tid}: inputs absent ({a})")
                self.not_computed[tid] = str(a)
                self.notes.pop(tid, None)
                continue
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            self.values[tid] = v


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
    return {"commit": head.strip() if head else None,
            "dirty": bool(tracked.strip()) if tracked is not None else None}


def versions() -> dict:
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="analysis.rederive.gates", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--edits-out", default=None)
    ap.add_argument("--admission", default=ADMISSION_DEFAULT)
    ap.add_argument("--instances-dir", default="instances")
    ap.add_argument("--B", type=int, default=B_OFFICIAL)
    ap.add_argument("--exports", action="store_true")
    ap.add_argument("--try", dest="try_", action="store_true")
    ap.add_argument("--table-map", nargs="+", action="extend", default=[])
    return ap.parse_args(argv)


def dumps(obj) -> bytes:
    return (json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("utf-8")


def run_main(argv) -> int:
    t0_utc, t0_cpu = utc_now(), time.process_time()
    args = parse_args(argv)
    official = not args.try_
    out = Path(args.out)
    edits_root = Path(args.edits_out) if args.edits_out else out.parent / "edits"
    if official and args.B != B_OFFICIAL:
        refuse(f"an official run takes B = {B_OFFICIAL}")
    if args.B < 1:
        refuse("B must be at least 1")
    if official and args.table_map:
        refuse("--table-map is for tries only")
    tmap: dict[str, str] = {}
    for m in args.table_map:
        k, sep, v = m.partition("=")
        if not sep or k not in TABLES or not v:
            refuse("--table-map takes TABLE=OTHER with TABLE one of section 3.1's table ids")
        tmap[k] = v

    inputs = Inputs()
    e_meta_path = edits_root / "meta.json"
    edit_meta = {"path": rel_path(e_meta_path), "sha256": None, "git_commit": None}
    if e_meta_path.is_file():
        em = inputs.json(e_meta_path)
        edit_meta["sha256"] = inputs.read[rel_path(e_meta_path)]
        if isinstance(em, dict) and isinstance(em.get("git"), dict):
            edit_meta["git_commit"] = em["git"].get("commit")
    elif official:
        refuse(f"{rel_path(e_meta_path)} is missing")

    # ---- tables and evaluations --------------------------------------------------------------------------------
    tables: dict[str, Table] = {}
    evals: dict = {}
    table_meta: dict = {}
    for code, tid in EVAL_TABLE.items():
        src = tmap.get(tid, tid)
        t = Table(tid, src, edits_root, inputs, official)
        if not t.present:
            if official:
                refuse(f"table {tid} is missing from the edit program's output")
            why = f"table {tid} not given (no {src}/ in {rel_path(edits_root)}; try)"
            if tid.startswith("nongrid-"):
                why += f"; {NONGRID_NOTE}"
            evals[code] = why
            table_meta[tid] = {"source": src, "present": False}
            continue
        tables[tid] = t
        ev = Evaluation(code, t, TABLE_NS[tid], args.B)
        n_checks = ev.cross_check()
        evals[code] = ev
        tm = {"source": src, "present": True, "files": {k: {"path": p, "sha256": inputs.read[p]}
                                                        for k, p in t.files.items()},
              "seed_parts": list(ev.parts), "seed_string": ev.seed_string, "B": args.B, "n_cells": len(t.cells),
              "multiplicities_sha256": ev.W_sha256, "strata": list(t.strata), "gates_read": t.gates,
              "not_computed": t.not_computed, "not_read": t.not_read, "checks": dict(t.checks),
              "d4_cross_checks_passed": n_checks}
        if tid == "scm":
            rec = edit_set_sha256(t.keys)
            tj = t.table.get("table_edit_set_sha256")
            tm["checks"]["table_edit_set_sha256"] = {"recomputed": rec, "pin": SCM_EDIT_SET_PIN,
                                                     "equals_pin": rec == SCM_EDIT_SET_PIN,
                                                     "table_json": tj, "equals_table_json": rec == tj}
        table_meta[tid] = tm

    # ---- climb strata (CG) ----------------------------------------------------------------------------------
    climb = None
    climb_err = None
    climb_checks = None
    if "scm" in tables:
        climb_of, climb_checks = read_climb(args, inputs)
        climb = climb_points(tables["scm"], climb_of)
    else:
        climb_err = evals["GS"] if isinstance(evals["GS"], str) else "the scm table is absent"

    # ---- tokens -------------------------------------------------------------------------------------------------
    specs = token_specs()
    tok = Tokens(evals, climb, climb_err, official, args.B)
    tok.run(specs)
    ids = [s[0] for s in specs]
    if len(set(ids)) != len(ids):
        refuse("internal: a token id is listed twice")

    values = {"unit": UNIT, "values": tok.values, "notes": tok.notes, "not_computed": tok.not_computed,
              "seed_scheme": "reproduced", "se": {}}
    vbytes = dumps(values)

    exports: list[tuple[str, bytes]] = []
    if args.exports:
        for code, ev in evals.items():
            if isinstance(ev, str):
                continue
            arrs = ev.export_arrays()
            buf = io.BytesIO()
            np.savez(buf, **arrs)
            tid = ev.t.tid
            exports.append((f"exports/{tid}.npz", buf.getvalue()))
            exports.append((f"exports/{tid}.json", dumps({
                "table": tid, "source": ev.t.source, "seed_string": ev.seed_string, "seed_parts": list(ev.parts),
                "B": ev.B, "cells": [list(c) for c in ev.t.cells], "keys": sorted(arrs),
                "note": "one float64 array of length B per key, NaN where undefined; for the main session's "
                        "array check only"})))

    meta = {
        "unit": UNIT,
        "git": git_state(),
        "command": ["python", "-m", "analysis.rederive.gates", *argv],
        "try": bool(args.try_),
        "raw_root": Path(args.raw_root).as_posix(),
        "edits_out": rel_path(edits_root),
        "table_map": tmap,
        "edit_program": edit_meta,
        "inputs": [{"path": p, "sha256": h} for p, h in inputs.read.items()],
        "tables": table_meta,
        "climb_checks": climb_checks,
        "settings": {"reference_gate": REF, "match_within": "stratum", "ties": "fractional", "B": args.B,
                     "ci": CI, "seed": SEED, "pairs": [list(PAIR)], "chunk": CHUNK,
                     "interval": "finite replicates only, numpy.quantile default (linear) at q = (1 - ci)/2 and "
                                 "1 - q",
                     "seed_scheme": "docs/g3-interface.md sections 6.1-6.2 on the cells sorted as D7"},
        "counts": {"tokens": len(ids), "values": len(tok.values), "not_computed": len(tok.not_computed)},
        "versions": versions(),
        "start_utc": t0_utc,
    }

    # ---- write (only now; a refusal above writes nothing) ---------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    written: list[tuple[Path, bytes]] = []

    def write(path: Path, data: bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        written.append((path, data))

    write(out / "values.json", vbytes)
    for name, data in exports:
        write(out / name, data)
    meta["outputs"] = [{"path": rel_path(p), "sha256": sha256_bytes(d)} for p, d in written]
    meta["end_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    write(out / "meta.json", dumps(meta))

    print(f"tables read: {len(tables)}")
    print(f"token values written: {len(tok.values)}")
    print(f"tokens not computed: {len(tok.not_computed)}")
    for p, d in written:
        print(f"wrote {rel_path(p)}")
        print(f"sha256 {sha256_bytes(d)} {rel_path(p)}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _NUMPY_PRELOADED and os.environ.get("_REDERIVE_GATES_REEXEC") != "1":
        env = dict(os.environ, _REDERIVE_GATES_REEXEC="1")
        return subprocess.run([sys.executable, "-m", "analysis.rederive.gates", *argv], env=env).returncode
    try:
        return run_main(argv)
    except Refusal as r:
        print(f"refused: {r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
