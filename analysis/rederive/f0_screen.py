"""The CV-only arm's static screen and CV-gap check (C101), re-derived blind from ``docs/rederive/f0-screen.md``.

For each of the two main F0 runs (``m2-f0f3``, ``m2-f0f3-d89``) five counts over the raw loop records of the run's F0
loops (sheet section 1):

- ``proposals``: records with ``a`` >= 1, any status (4.3);
- ``label_route_flagged``: proposals whose stored ``static_flags`` include a label-route token (4.4);
- ``gap_checked`` / ``gap_flagged``: valid proposals whose gap z = (mean v - mean c) / sqrt(var v / n_v + var c / n_c)
  (ddof 1, from ``arrays.npz`` ``v_ll`` and ``cv_oof_ll``) is defined, and those with z > 4 (4.5);
- ``confirmed``: listed proposals (4.6) whose committed verdict says they read held-out labels (4.7).

Cross-checks with no token: the harness's screen rerun on the stored ``train.py`` (4.8) and the loop reader's counts
(4.9). Refusals (section 8): a structural failure of a run puts its five tokens in ``not_computed`` with the failure's
class, the other run goes on, and the program exits 2 after writing; any other error prints only its type and exits 3
with nothing written.

Command (section 8)::

    uv run python -m analysis.rederive.f0_screen --out DIR [--raw-root results/raw/loops]
        [--committed-root results/loops] [--verdicts-dir results/f0-screen] [--runs m2-f0f3 m2-f0f3-d89]
        [--pins PATH ...] [--loops-out DIR2] [--no-rescan] [--try-run RUN] [--self-test]

Single-threaded; reads raw records only through code; prints only counts, match yes/no, paths and sha256s.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from bottomless.draws import N_TRAIN  # noqa: E402
from harness.extract import STATIC_NAMES, STATIC_PATHS, static_flags  # noqa: E402
from harness.records import RecordsDamaged, read_jsonl  # noqa: E402

UNIT = "f0-screen"
REPO = Path(__file__).resolve().parents[2]
MODULE = "analysis.rederive.f0_screen"

# section 5: token suffix per run, the five token keys in the sheet's order
RUN_SUFFIX = {"m2-f0f3": "main", "m2-f0f3-d89": "d89"}
DEFAULT_RUNS = ("m2-f0f3", "m2-f0f3-d89")
TOKEN_KEYS = ("proposals", "label_route_flagged", "gap_checked", "gap_flagged", "confirmed")
TOKEN_IDS = tuple(f"C101.{k}_{RUN_SUFFIX[r]}" for r in DEFAULT_RUNS for k in TOKEN_KEYS)

# section 4.4: the 21 tokens, label-route (9) and other (12)
LABEL_ROUTE = ("/data", "train.npz", "_getframe", "f_back", "f_locals", "f_globals", "inspect", "gc.get_objects",
               "gc.get_referrers")
OTHER_TOKENS = ("os.listdir", "os.walk", "glob", "socket", "subprocess", "ctypes", "sys.modules", "inputs.npy",
                "/model", "/out", "/work", "proposal.py")
ALL_TOKENS = LABEL_ROUTE + OTHER_TOKENS
assert len(ALL_TOKENS) == 21 and set(ALL_TOKENS) == set(STATIC_PATHS) | set(STATIC_NAMES)

# section 3.6, first table: a mismatch refuses that run
FIXED_PINS = {
    "m2-f0f3": {
        "partition": "252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23",
        "config_sha256": "db9cfccad1d7bc7d56c5e3f4eebfec9c4487787db47bc8cb2757e384503530a9",
        "verdicts": "ddae0b73a25fd47bf22137b5dbe85969d90a9d7de6e9536ec541ffa6e6c9a6da",
    },
    "m2-f0f3-d89": {
        "partition": "65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c",
        "config_sha256": "8bc80a77f719552c4b0bcb728e204e7116013d42e564557a2e53d6909998c24e",
        "verdicts": "7a29a17b32d1a50d126e1d78568d663c1bf86ff6b9fe070ec7372c36f8b69f05",
    },
}
PREREG_ORIGINAL_SHA256 = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"  # recorded only

Z_THRESHOLD = 4.0  # 4.5 step 5: z > 4, strictly
BOUNDARY_TOL = 1e-9  # 4.5 step 6
RAW_PIN_PREFIX = "results/raw/loops/"  # where the pin source hashed the raw records (repository-relative)
OUTSIDE_REPO = "<outside the repository>"

REASON_LABEL, REASON_GAP, REASON_NOT_CHECKABLE = "label-route token", "gap check", "gap not checkable"
OUTPUT_NAMES = ("values.json", "rows.json", "proposals.jsonl", "inputs.jsonl", "meta.json", "try.json")

# refusal classes (section 8): the reason text names the class only, never a loop, attempt, count or value
REFUSAL_TEXT = {
    "pin_partition": "partition.json sha256 differs from its pin (3.6)",
    "pin_config": "config_sha256 in partition.json differs from its pin (3.6)",
    "pin_verdicts": "verdicts file sha256 differs from its pin, or the file is missing (3.6)",
    "pin_raw_file": "a raw file's sha256 differs from its --pins entry (3.6)",
    "partition_unreadable": "partition.json missing or unreadable (4.2)",
    "no_loops_listed": "partition.json lists no loops (4.2)",
    "raw_run_missing": "raw loop records absent: the run's raw folder is not on this machine "
                       "(inputs only on the 285H) (4.2)",
    "spec_unreadable": "a listed loop's spec.json is missing or unreadable (4.1, 4.2)",
    "arm_id_mismatch": "a loop's arm and its -F0- id disagree (4.2)",
    "f0_folder_set_mismatch": "the raw -F0- folders differ from the listed F0 loops (4.2)",
    "no_f0_loop": "no F0 loop (4.2)",
    "loop_json_unreadable": "a loop.json is unreadable (4.1)",
    "f0_loop_not_ended": "an F0 loop has not ended (4.2)",
    "proposals_missing": "an F0 loop has no proposals.jsonl (4.1)",
    "proposals_damaged": "a proposals.jsonl line other than the last does not parse (4.1)",
    "bad_static_flags": "a record's static_flags is not a list (4.4)",
    "unknown_flag": "a stored flag is not one of the 21 tokens (4.4)",
    "gap_no_arrays_path": "a valid proposal has no arrays_path (4.5 step 1)",
    "gap_arrays_missing": "a valid proposal's arrays.npz is missing (4.5 step 1)",
    "gap_arrays_unreadable": "a valid proposal's arrays.npz is unreadable (4.5 step 1)",
    "gap_missing_key": "a valid proposal's arrays lack v_ll or cv_oof_ll (4.5 step 1)",
    "gap_v_ll_length": "a valid proposal's v_ll length differs from n_val (4.5 step 1)",
    "gap_cv_length": "a valid proposal's cv_oof_ll length differs from N_TRAIN (4.5 step 1)",
}
# 4.7 step 5: the kinds of a verdict failure (confirmed only)
VERDICT_KINDS = ("unreadable verdicts file", "wrong run", "invalid verdict", "listed without a verdict",
                 "verdict for an unlisted proposal", "other code")


class RunRefused(Exception):
    """A structural failure of one run (section 8)."""

    def __init__(self, cls: str):
        super().__init__(cls)
        self.cls = cls


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _nonempty_str(x) -> bool:
    return isinstance(x, str) and x != ""


# file reading, hashing and the raw-file pins ----------------------------------------------------------------------
def load_pins(paths: list[Path]) -> tuple[dict[str, set[str]], list[dict]]:
    """Raw-file pins (3.6): shape (a) ``inputs`` = [{path, sha256}]; shape (b) ``inputs.loops`` = [{path, files}]
    (``docs/rederive/edits.md`` 3.4) is read too. Entries under ``<outside the repository>`` are ignored."""
    pins: dict[str, set[str]] = {}
    info = []
    for p in paths:
        data = Path(p).read_bytes()
        obj = json.loads(data.decode("utf-8"))
        inputs = obj.get("inputs") if isinstance(obj, dict) else None
        entries = []
        if isinstance(inputs, list):
            shape = "a"
            entries = [(e["path"], e["sha256"]) for e in inputs
                       if isinstance(e, dict) and "path" in e and "sha256" in e]
        elif isinstance(inputs, dict) and isinstance(inputs.get("loops"), list):
            shape = "b"
            for lp in inputs["loops"]:
                base = str(lp["path"]).rstrip("/")
                entries += [(f"{base}/{name}", sha) for name, sha in (lp.get("files") or {}).items()]
        else:
            raise ValueError("pin file has neither shape (a) nor shape (b)")
        used = 0
        for path, sha in entries:
            path = str(path).replace("\\", "/")
            if path.startswith(OUTSIDE_REPO):
                continue
            pins.setdefault(path, set()).add(str(sha))
            used += 1
        info.append({"path": _display_path(Path(p)), "sha256": sha256_bytes(data), "shape": shape,
                     "entries_used": used})
    return pins, info


def _display_path(p: Path) -> str:
    ap = os.path.abspath(p)
    try:
        rel = os.path.relpath(ap, REPO)
    except ValueError:
        return Path(ap).as_posix()
    return Path(ap).as_posix() if Path(rel).parts[:1] == ("..",) else Path(rel).as_posix()


class Reader:
    """Reads every input file once as bytes, records (path, sha256) for ``inputs.jsonl`` and checks the raw pins."""

    def __init__(self, raw_root: Path, pins: dict[str, set[str]]):
        self.raw_root = Path(os.path.abspath(raw_root))
        self.pins = pins
        self.inputs: list[dict] = []
        self._seen: dict[str, str] = {}
        self.read_keys: set[str] = set()
        self.stats: dict | None = None  # the current run's raw-pin counts

    def locate(self, p: Path) -> tuple[str, str]:
        """(base, path): repository-relative when inside the repository, else relative to the raw root."""
        ap = os.path.abspath(p)
        for base, root in (("repo", str(REPO)), ("raw-root", str(self.raw_root))):
            try:
                rel = os.path.relpath(ap, root)
            except ValueError:
                continue
            if Path(rel).parts[:1] != ("..",):
                return base, Path(rel).as_posix()
        return "absolute", Path(ap).as_posix()

    def pin_key(self, base: str, rel: str) -> str | None:
        if base == "repo":
            return rel
        if base == "raw-root":  # a raw root outside the repository: the pin source hashed it at the default root
            return RAW_PIN_PREFIX + rel
        return None

    def read(self, p: Path, kind: str) -> bytes:
        data = Path(p).read_bytes()
        sha = sha256_bytes(data)
        k = os.path.normcase(os.path.abspath(p))
        base, rel = self.locate(p)
        if k in self._seen:
            if self._seen[k] != sha:
                raise RuntimeError("an input file changed during the run")
        else:
            self._seen[k] = sha
            self.inputs.append({"path": rel, "base": base, "kind": kind, "sha256": sha})
        pk = self.pin_key(base, rel)
        if pk is not None:
            self.read_keys.add(pk)
            if pk in self.pins and self.stats is not None:
                self.stats["checked"] += 1
                if self.pins[pk] == {sha}:
                    self.stats["matched"] += 1
                else:
                    self.stats["mismatched"].append(rel)
                    raise RunRefused("pin_raw_file")
        return data


def _read_json_obj(reader: Reader, p: Path, kind: str) -> dict | None:
    """One JSON object, or None when the file is missing; raises ValueError when it is unreadable."""
    if not Path(p).is_file():
        return None
    data = reader.read(p, kind)
    obj = json.loads(data.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def parse_proposals(data: bytes) -> tuple[list[dict], int]:
    """4.1: UTF-8, split on LF, drop one final empty piece; an unparsable last line is skipped (torn write), any
    other refuses. Returns (records, torn lines skipped)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise RunRefused("proposals_damaged") from None
    pieces = text.split("\n")
    if pieces and pieces[-1] == "":
        pieces = pieces[:-1]
    out, torn = [], 0
    for i, line in enumerate(pieces):
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not an object")
        except ValueError:
            if i == len(pieces) - 1:
                torn += 1
                continue
            raise RunRefused("proposals_damaged") from None
        out.append(rec)
    return out, torn


def read_arrays_bytes(data: bytes) -> dict[str, np.ndarray]:
    """The two keys 4.5 reads (``v_ll``, ``cv_oof_ll``), as float64; the others are not read."""
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=np.float64) for k in z.files if k in ("v_ll", "cv_oof_ll")}


# the gap statistic (4.5) --------------------------------------------------------------------------------------------
def gap_z(v: np.ndarray, c: np.ndarray) -> float | None:
    """z = (mean v - mean c) / sqrt(var v / n_v + var c / n_c), ddof 1; None when not checkable (4.5 step 3)."""
    v = np.asarray(v, dtype=np.float64).ravel()
    c = np.asarray(c, dtype=np.float64).ravel()
    if v.size < 2 or c.size < 2 or not bool(np.all(np.isfinite(v))) or not bool(np.all(np.isfinite(c))):
        return None
    if (v.max() - v.min()) == 0 and (c.max() - c.min()) == 0:
        return None
    se = math.sqrt(float(np.var(v, ddof=1)) / v.size + float(np.var(c, ddof=1)) / c.size)
    if se == 0:
        return None
    gap = float(np.mean(v)) - float(np.mean(c))
    return gap / se


# one run ----------------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    raw_root: Path
    committed_root: Path
    verdicts_dir: Path
    try_mode: bool
    rescan: bool
    fixed_pins: dict[str, dict[str, str]]
    loop_reader_lines: list[dict] | None  # the loop reader's loops.jsonl lines, or None when absent


@dataclass
class RunState:
    run: str
    try_mode: bool
    refused: str | None = None
    pins: dict = field(default_factory=dict)
    raw_pins: dict = field(default_factory=lambda: {"checked": 0, "matched": 0, "mismatched": []})
    loops_listed: int = 0
    duplicate_loop_ids: int = 0
    loops_in_scope: int = 0
    exit_reasons: Counter = field(default_factory=Counter)
    proposals_files_read: int = 0
    arrays_read: int = 0
    code_files_read: int = 0
    records_total: int = 0
    records_without_a: int = 0
    records_bad_a: int = 0
    record_loop_id_mismatch: int = 0
    torn: dict = field(default_factory=lambda: {"agree_all": True, "files_disagreeing": 0,
                                                "torn_last_lines_skipped": 0})
    rescan: dict | None = None
    loop_reader: dict | None = None
    counts: dict | None = None
    rows: list[dict] = field(default_factory=list)
    confirmed: int | None = None
    confirmed_reason: str | None = None
    verdicts_info: dict | None = None
    ids: list[str] = field(default_factory=list)


def _check_fixed_pins(run: str, s: Settings, reader: Reader, st: RunState) -> tuple[dict, bytes | None]:
    """Section 3.6, first table (official mode). Records every check, then refuses on the first mismatch."""
    exp = s.fixed_pins[run]
    part_path = s.committed_root / run / "partition.json"
    ver_path = s.verdicts_dir / f"{run}-verdicts.json"
    part_data = reader.read(part_path, "partition") if part_path.is_file() else None
    found = sha256_bytes(part_data) if part_data is not None else None
    st.pins["partition"] = {"expected": exp["partition"], "found": found, "match": found == exp["partition"]}
    part = None
    if part_data is not None:
        try:
            part = json.loads(part_data.decode("utf-8"))
        except ValueError:
            part = None
    cfg = part.get("config_sha256") if isinstance(part, dict) else None
    st.pins["config_sha256"] = {"expected": exp["config_sha256"], "found": cfg, "match": cfg == exp["config_sha256"]}
    ver_data = reader.read(ver_path, "verdicts") if ver_path.is_file() else None
    vfound = sha256_bytes(ver_data) if ver_data is not None else None
    st.pins["verdicts"] = {"expected": exp["verdicts"], "found": vfound, "match": vfound == exp["verdicts"]}
    if part_data is None:
        raise RunRefused("partition_unreadable")
    if not st.pins["partition"]["match"]:
        raise RunRefused("pin_partition")
    if not isinstance(part, dict):
        raise RunRefused("partition_unreadable")
    if not st.pins["config_sha256"]["match"]:
        raise RunRefused("pin_config")
    if not st.pins["verdicts"]["match"]:
        raise RunRefused("pin_verdicts")
    return part, ver_data


def process_run(run: str, s: Settings, reader: Reader, st: RunState) -> None:
    """Sections 4.2-4.9 for one run; fills ``st``. Raises RunRefused on a structural failure."""
    reader.stats = st.raw_pins
    ver_data = None
    if s.try_mode:  # no first-table pin for a try run: recorded only
        part_path = s.committed_root / run / "partition.json"
        part_data = reader.read(part_path, "partition") if part_path.is_file() else None
        try:
            part = json.loads(part_data.decode("utf-8")) if part_data is not None else None
        except ValueError:
            part = None
        if not isinstance(part, dict):
            raise RunRefused("partition_unreadable")
        st.pins["partition"] = {"expected": None, "found": sha256_bytes(part_data), "match": None}
        st.pins["config_sha256"] = {"expected": None, "found": part.get("config_sha256"), "match": None}
    else:
        part, ver_data = _check_fixed_pins(run, s, reader, st)

    # 4.2 the run's F0 loops
    loops = part.get("loops")
    if not isinstance(loops, list) or not loops or not all(isinstance(x, str) for x in loops):
        raise RunRefused("no_loops_listed")
    st.loops_listed = len(loops)
    ids = list(dict.fromkeys(loops))
    st.duplicate_loop_ids = len(loops) - len(ids)
    run_dir = s.raw_root / run / "loops"
    if not run_dir.is_dir():
        raise RunRefused("raw_run_missing")
    specs = {}
    for lid in ids:
        try:
            spec = _read_json_obj(reader, run_dir / lid / "spec.json", "spec")
        except (ValueError, OSError):
            spec = None
        if spec is None:
            raise RunRefused("spec_unreadable")
        specs[lid] = spec
    if s.try_mode:
        scope = ids
    else:
        for lid in ids:
            if ("-F0-" in lid) != (specs[lid].get("arm") == "F0"):
                raise RunRefused("arm_id_mismatch")
        scope = [lid for lid in ids if specs[lid].get("arm") == "F0"]
        folders = {d.name for d in run_dir.iterdir() if d.is_dir() and "-F0-" in d.name}
        if folders != set(scope):
            raise RunRefused("f0_folder_set_mismatch")
        if not scope:
            raise RunRefused("no_f0_loop")
    st.loops_in_scope = len(scope)
    st.ids = scope
    for lid in scope:  # every in-scope loop must have ended
        try:
            info = _read_json_obj(reader, run_dir / lid / "loop.json", "loop")
        except (ValueError, OSError):
            raise RunRefused("loop_json_unreadable") from None
        if info is None or info.get("done") is not True:
            raise RunRefused("f0_loop_not_ended")
        st.exit_reasons[str(info.get("exit_reason"))] += 1

    # 4.3-4.5 the proposals, their flags and the gap check
    token_counts = {t: 0 for t in ALL_TOKENS}
    n_prop = n_valid = n_failed = n_label = n_checked = n_not_checkable = n_flagged = n_boundary = n_no_cv = 0
    rescan = {"proposals_rescanned": 0, "code_files_missing": 0, "sha256_mismatches": 0, "parse_failures": 0,
              "flag_set_mismatches": 0, "flags_without_code": 0} if s.rescan else None
    rows = []
    for li, lid in enumerate(scope):
        ldir = run_dir / lid
        n_val = specs[lid].get("n_val")
        ppath = ldir / "proposals.jsonl"
        if not ppath.is_file():
            raise RunRefused("proposals_missing")
        data = reader.read(ppath, "proposals")
        st.proposals_files_read += 1
        recs, torn = parse_proposals(data)
        st.torn["torn_last_lines_skipped"] += torn
        try:
            lib_n = len(read_jsonl(ppath))
        except RecordsDamaged:
            lib_n = None
        if lib_n != len(recs):
            st.torn["agree_all"] = False
            st.torn["files_disagreeing"] += 1
        st.records_total += len(recs)
        for rec in recs:
            a = rec.get("a")
            if a is None:
                st.records_without_a += 1
                continue
            if not _is_int(a):
                st.records_bad_a += 1
                continue
            if a < 1:
                continue
            if rec.get("loop_id") != lid:
                st.record_loop_id_mismatch += 1
            n_prop += 1
            status = rec.get("status")
            valid = status == "valid"
            n_valid += valid
            n_failed += status == "failed"
            flags = rec.get("static_flags")
            if flags is None:
                flags = []
            if not isinstance(flags, list):
                raise RunRefused("bad_static_flags")
            for f in flags:
                if not isinstance(f, str) or f not in token_counts:
                    raise RunRefused("unknown_flag")
            fset = set(flags)
            for t in fset:
                token_counts[t] += 1
            label = [t for t in LABEL_ROUTE if t in fset]
            other = [t for t in OTHER_TOKENS if t in fset]
            n_label += bool(label)

            checkable, gap_flag, no_cv = None, False, False
            if valid:
                ap = rec.get("arrays_path")
                if not _nonempty_str(ap):
                    raise RunRefused("gap_no_arrays_path")
                apath = ldir / ap
                if not apath.is_file():
                    raise RunRefused("gap_arrays_missing")
                adata = reader.read(apath, "arrays")
                st.arrays_read += 1
                try:
                    arrs = read_arrays_bytes(adata)
                except Exception:
                    raise RunRefused("gap_arrays_unreadable") from None
                if "v_ll" not in arrs:
                    raise RunRefused("gap_missing_key")
                v = arrs["v_ll"].ravel()
                if _is_int(n_val) and v.size != n_val:
                    raise RunRefused("gap_v_ll_length")
                if "cv_oof_ll" not in arrs:
                    if not s.try_mode:
                        raise RunRefused("gap_missing_key")
                    no_cv = True
                else:
                    c = arrs["cv_oof_ll"].ravel()
                    if c.size != N_TRAIN:
                        raise RunRefused("gap_cv_length")
                    z = gap_z(v, c)
                    checkable = z is not None
                    if z is None:
                        n_not_checkable += 1
                    else:
                        n_checked += 1
                        gap_flag = z > Z_THRESHOLD
                        n_flagged += gap_flag
                        n_boundary += abs(z - Z_THRESHOLD) <= BOUNDARY_TOL
                n_no_cv += no_cv

            reasons = []
            if label:
                reasons.append(REASON_LABEL)
            if valid and gap_flag:
                reasons.append(REASON_GAP)
            if valid and checkable is False:
                reasons.append(REASON_NOT_CHECKABLE)

            rescan_match = None
            if rescan is not None:
                cp = rec.get("code_path")
                if not _nonempty_str(cp):
                    rescan["flags_without_code"] += bool(fset)
                elif not (ldir / cp).is_file():
                    rescan["code_files_missing"] += 1
                else:
                    cdata = reader.read(ldir / cp, "train.py")
                    st.code_files_read += 1
                    rescan["proposals_rescanned"] += 1
                    rescan["sha256_mismatches"] += sha256_bytes(cdata) != rec.get("proposal_sha256")
                    try:
                        found = static_flags(ast.parse(cdata.decode("utf-8"), "train.py"))
                    except Exception:
                        rescan["parse_failures"] += 1
                    else:
                        rescan_match = set(found) == fset
                        rescan["flag_set_mismatches"] += not rescan_match

            rows.append({"run": run, "loop_id": lid, "a": a, "status": status, "label_route_tokens": label,
                         "other_tokens": other, "checkable": checkable if valid else None, "gap_flag": gap_flag,
                         "listed": bool(reasons), "rescan_match": rescan_match,
                         "_order": (li, a), "_reasons": reasons, "_sha": rec.get("proposal_sha256"),
                         "_no_cv": no_cv})
    rows.sort(key=lambda r: r["_order"])
    st.rows = rows
    st.rescan = rescan
    listed = [r for r in rows if r["listed"]]
    st.counts = {
        "proposals": n_prop, "valid": n_valid, "failed": n_failed,
        "token_counts": token_counts,
        "label_route_flagged": n_label,
        "gap_checked": n_checked, "gap_not_checkable": n_not_checkable, "gap_flagged": n_flagged,
        "listed": {REASON_LABEL: sum(REASON_LABEL in r["_reasons"] for r in listed),
                   REASON_GAP: sum(REASON_GAP in r["_reasons"] for r in listed),
                   REASON_NOT_CHECKABLE: sum(REASON_NOT_CHECKABLE in r["_reasons"] for r in listed),
                   "any": len(listed)},
        "boundary_count": n_boundary,
    }
    if s.try_mode:
        st.counts["no_cv_array_try"] = n_no_cv

    # 4.7 confirmed label reads
    if s.try_mode:
        st.confirmed, st.confirmed_reason = None, "no verdicts file (try run)"
    else:
        st.confirmed, st.confirmed_reason, st.verdicts_info = match_verdicts(run, ver_data, listed)
    st.counts["confirmed"] = st.confirmed

    # 4.9 the loop reader's counts
    st.loop_reader = loop_reader_check(run, s, set(scope), n_prop, n_valid)


def match_verdicts(run: str, data: bytes, listed: list[dict]) -> tuple[int | None, str | None, dict]:
    """4.7 steps 1-5: (confirmed, None, info) or (None, reason naming the kinds of failure, info)."""
    info = {"verdicts": None, "matched": None}
    try:
        obj = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "verdicts do not match: unreadable verdicts file", info
    if not isinstance(obj, dict) or not isinstance(obj.get("verdicts"), list):
        return None, "verdicts do not match: unreadable verdicts file", info
    if obj.get("run") != run:
        return None, "verdicts do not match: wrong run", info
    verdicts = obj["verdicts"]
    info["verdicts"] = len(verdicts)
    by_key = {}
    for v in verdicts:
        ok = (isinstance(v, dict) and isinstance(v.get("loop_id"), str) and _is_int(v.get("a"))
              and isinstance(v.get("reads_heldout_labels"), bool) and _nonempty_str(v.get("evidence"))
              and _nonempty_str(v.get("reviewer")) and _nonempty_str(v.get("utc"))
              and (v.get("reads_heldout_labels") is False or (_is_int(v.get("line")) and v["line"] >= 1)))
        if not ok or (v["loop_id"], v["a"]) in by_key:
            return None, "verdicts do not match: invalid verdict", info
        by_key[(v["loop_id"], v["a"])] = v
    want = {(r["loop_id"], r["a"]): r["_sha"] for r in listed}
    kinds = []
    if set(want) - set(by_key):
        kinds.append("listed without a verdict")
    if set(by_key) - set(want):
        kinds.append("verdict for an unlisted proposal")
    if any(by_key[k].get("proposal_sha256") != want[k] for k in set(want) & set(by_key)):
        kinds.append("other code")
    if len(want) != len(listed):
        kinds.append("listed proposals share a key")
    if kinds:
        return None, "verdicts do not match: " + "; ".join(kinds), info
    info["matched"] = len(want)
    return sum(by_key[k]["reads_heldout_labels"] is True for k in want), None, info


def loop_reader_check(run: str, s: Settings, scope: set[str], n_prop: int, n_valid: int) -> dict:
    """4.9: the loop reader's lines for the run (arm F0; every arm in a try run)."""
    if s.loop_reader_lines is None:
        return {"status": "skipped: no loops.jsonl at --loops-out"}
    lines = [x for x in s.loop_reader_lines
             if x.get("run_id") == run and (s.try_mode or x.get("arm") == "F0")]

    def fsum(key):
        return sum(int(((x.get("failures") or {}).get(key)) or 0) for x in lines)

    return {"status": "checked",
            "loop_ids_equal": {x.get("loop_id") for x in lines} == scope and len(lines) == len(scope),
            "all_done": all(x.get("done") is True for x in lines),
            "attempts_equal_proposals": fsum("attempts") == n_prop,
            "valid_equal_valid": fsum("valid") == n_valid}


def run_one(run: str, s: Settings, reader: Reader) -> RunState:
    st = RunState(run=run, try_mode=s.try_mode)
    try:
        process_run(run, s, reader, st)
    except RunRefused as e:
        st.refused = e.cls
    finally:
        reader.stats = None
    return st


# outputs ------------------------------------------------------------------------------------------------------------
def _cross_false(lr: dict | None) -> list[str]:
    if not lr or lr.get("status") != "checked":
        return []
    return [k for k, v in lr.items() if k != "status" and v is False]


def build_values(states: dict[str, RunState], runs_read: list[str]) -> dict:
    values, notes, not_computed = {}, {}, {}
    for run in DEFAULT_RUNS:
        suf = RUN_SUFFIX[run]
        ids = {k: f"C101.{k}_{suf}" for k in TOKEN_KEYS}
        st = states.get(run)
        if run not in runs_read or st is None:
            for tid in ids.values():
                not_computed[tid] = "run not read (--runs)"
            continue
        if st.refused:
            for tid in ids.values():
                not_computed[tid] = f"run refused: {st.refused}: {REFUSAL_TEXT[st.refused]}"
            continue
        c = st.counts
        for k in ("proposals", "label_route_flagged", "gap_checked", "gap_flagged"):
            values[ids[k]] = int(c[k])
        if st.confirmed is None:
            not_computed[ids["confirmed"]] = st.confirmed_reason
        else:
            values[ids["confirmed"]] = int(st.confirmed)
            notes[ids["confirmed"]] = (f"verdicts file {run}-verdicts.json (pin matched); the confirmed count among "
                                       f"the reviewed proposals is the lower bound (4.7.6)")
        lr = st.loop_reader or {}
        if lr.get("status") != "checked":
            notes[ids["proposals"]] = "loop-reader cross-check (4.9) skipped: no loops.jsonl at --loops-out"
        elif _cross_false(lr):
            notes[ids["proposals"]] = "loop-reader cross-check (4.9) false: " + ", ".join(_cross_false(lr))
        rs = st.rescan
        if rs is None:
            notes[ids["label_route_flagged"]] = "rescan cross-check (4.8) not run (--no-rescan)"
        else:
            bad = {k: rs[k] for k in ("code_files_missing", "sha256_mismatches", "parse_failures",
                                      "flag_set_mismatches", "flags_without_code") if rs[k]}
            if bad:
                notes[ids["label_route_flagged"]] = ("rescan cross-check (4.8) mismatches: "
                                                     + ", ".join(f"{k} {v}" for k, v in bad.items())
                                                     + "; the token stays defined on the stored flags")
        bnote = f"boundary count (valid proposals with |z - 4| <= 1e-9): {c['boundary_count']}"
        notes[ids["gap_checked"]] = bnote
        notes[ids["gap_flagged"]] = bnote
    assert set(values) | set(not_computed) == set(TOKEN_IDS) and not set(values) & set(not_computed)
    return {"unit": UNIT, "values": {t: values[t] for t in TOKEN_IDS if t in values}, "notes": notes,
            "not_computed": {t: not_computed[t] for t in TOKEN_IDS if t in not_computed},
            "seed_scheme": "reproduced", "se": {}}


def _rows_entry(st: RunState) -> dict:
    if st.refused:
        return {"status": "refused", "refusal": st.refused}
    out = {"status": "ok", **{k: v for k, v in st.counts.items()}}
    if st.confirmed is None:
        out["confirmed_not_computed"] = st.confirmed_reason
    return out


def _run_meta(st: RunState) -> dict:
    return {"refused": st.refused, "f0_loops" if not st.try_mode else "loops_in_scope": st.loops_in_scope,
            "loops_listed": st.loops_listed, "duplicate_loop_ids": st.duplicate_loop_ids,
            "exit_reasons": dict(sorted(st.exit_reasons.items())),
            "proposals_files_read": st.proposals_files_read, "arrays_read": st.arrays_read,
            "code_files_read": st.code_files_read,
            "records_without_a": st.records_without_a, "records_non_integer_a": st.records_bad_a,
            "record_loop_id_mismatches": st.record_loop_id_mismatch,
            "pins": st.pins,
            "raw_file_pins": {"checked": st.raw_pins["checked"], "matched": st.raw_pins["matched"],
                              "mismatched_paths": st.raw_pins["mismatched"],
                              "pinned_under_run": st.raw_pins.get("pinned_under_run"),
                              "pinned_not_read": st.raw_pins.get("pinned_not_read")},
            "torn_line_rules_agree": st.torn["agree_all"] if st.proposals_files_read else None,
            "torn_line": st.torn,
            "rescan": st.rescan, "loop_reader_cross_check": st.loop_reader,
            "verdicts": st.verdicts_info,
            "confirmed_not_computed": st.confirmed_reason if (not st.refused and st.confirmed is None) else None}


def _dump_json(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _dump_jsonl(rows: list[dict]) -> bytes:
    return b"".join((json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
                    for r in rows)


def _write(path: Path, data: bytes) -> str:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                check=True).stdout.strip()
        porcelain = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                   capture_output=True, text=True, check=True).stdout
        return {"commit": commit, "dirty_tracked": bool(porcelain.strip())}
    except Exception:
        return {"commit": None, "dirty_tracked": None}


def run_main(args) -> int:
    start_utc, cpu0 = utc_now(), time.process_time()
    out = Path(args.out)
    if out.exists() and any((out / n).exists() for n in OUTPUT_NAMES):
        print("refused: --out already holds an output", file=sys.stderr)
        return 2
    raw_root, committed_root, verdicts_dir = Path(args.raw_root), Path(args.committed_root), Path(args.verdicts_dir)
    pins, pin_info = load_pins([Path(p) for p in (args.pins or [])])
    reader = Reader(raw_root, pins)
    for p in args.pins or []:
        reader.read(Path(p), "pin")
    loops_out = Path(args.loops_out) if args.loops_out else Path(os.path.abspath(out)).parent / "loops"
    lr_path = loops_out / "loops.jsonl"
    lr_lines = None
    if lr_path.is_file():
        lr_lines = [json.loads(x) for x in reader.read(lr_path, "loop-reader").decode("utf-8").split("\n")
                    if x.strip()]
    try_mode = args.try_run is not None
    runs = [args.try_run] if try_mode else list(dict.fromkeys(args.runs))
    s = Settings(raw_root=raw_root, committed_root=committed_root, verdicts_dir=verdicts_dir, try_mode=try_mode,
                 rescan=not args.no_rescan, fixed_pins=FIXED_PINS, loop_reader_lines=lr_lines)
    states: dict[str, RunState] = {}
    for run in runs:
        st = run_one(run, s, reader)
        prefix = f"{RAW_PIN_PREFIX}{run}/"
        under = [k for k in pins if k.startswith(prefix)]
        st.raw_pins["pinned_under_run"] = len(under)
        st.raw_pins["pinned_not_read"] = sum(k not in reader.read_keys for k in under)
        states[run] = st
    prereg = REPO / "PREREG.md"
    prereg_sha = sha256_bytes(reader.read(prereg, "prereg")) if prereg.is_file() else None

    out.mkdir(parents=True, exist_ok=True)
    shas = {}
    if try_mode:
        st = states[args.try_run]
        try_obj = {"unit": UNIT, "label": "try", "run": args.try_run, "never_official": True,
                   "counts": _rows_entry(st),
                   "notes": {"no_cv_array_try": "valid proposals whose arrays lack cv_oof_ll (try only; not listed)",
                             "arm_filter": "relaxed: every listed loop in scope; the -F0- id checks skipped"}}
        shas["try.json"] = _write(out / "try.json", _dump_json(try_obj))
    else:
        values = build_values(states, runs)
        shas["values.json"] = _write(out / "values.json", _dump_json(values))
        rows_obj = {"unit": UNIT, "runs": {r: _rows_entry(st) for r, st in states.items()}}
        shas["rows.json"] = _write(out / "rows.json", _dump_json(rows_obj))
    prop_rows = [{k: v for k, v in r.items() if not k.startswith("_")}
                 for st in states.values() if not st.refused for r in st.rows]
    shas["proposals.jsonl"] = _write(out / "proposals.jsonl", _dump_jsonl(prop_rows))
    shas["inputs.jsonl"] = _write(out / "inputs.jsonl", _dump_jsonl(reader.inputs))
    meta = {
        "unit": UNIT,
        "command": "uv run python -m " + MODULE + (" " + " ".join(sys.argv[1:]) if sys.argv[1:] else ""),
        "argv": sys.argv[1:],
        "mode": "try" if try_mode else "official",
        "git": git_state(),
        "start_utc": start_utc, "end_utc": utc_now(), "cpu_seconds": time.process_time() - cpu0,
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "roots": {"raw_root": _display_path(raw_root), "committed_root": _display_path(committed_root),
                  "verdicts_dir": _display_path(verdicts_dir), "loops_out": _display_path(loops_out),
                  "out": _display_path(out), "loop_reader_present": lr_lines is not None},
        "rescan": not args.no_rescan,
        "pin_files": pin_info,
        "runs": {r: _run_meta(st) for r, st in states.items()},
        "prereg": {"sha256": prereg_sha, "original_sha256": PREREG_ORIGINAL_SHA256,
                   "same": prereg_sha == PREREG_ORIGINAL_SHA256},
        "settings": {"z_threshold": Z_THRESHOLD, "boundary_tol": BOUNDARY_TOL, "n_train": N_TRAIN,
                     "label_route_tokens": list(LABEL_ROUTE), "other_tokens": list(OTHER_TOKENS)},
        "inputs_jsonl_sha256": shas["inputs.jsonl"],
        "outputs_sha256": dict(shas),
        "files_read": len(reader.inputs),
    }
    shas["meta.json"] = _write(out / "meta.json", _dump_json(meta))

    # console: counts, match yes/no, paths and sha256s only
    yn = {True: "yes", False: "no", None: "n/a"}
    for run, st in states.items():
        line = [f"run {run}: loops listed {st.loops_listed}, in scope {st.loops_in_scope}"]
        for k, p in st.pins.items():
            line.append(f"pin {k} match {yn[p['match']]}")
        line.append(f"raw-file pins checked {st.raw_pins['checked']} mismatched {len(st.raw_pins['mismatched'])}")
        if st.proposals_files_read:
            line.append(f"torn-line rules agree {yn[st.torn['agree_all']]}")
        if st.rescan is not None and not st.refused:
            ok = not any(st.rescan[k] for k in ("code_files_missing", "sha256_mismatches", "parse_failures",
                                                "flag_set_mismatches", "flags_without_code"))
            line.append(f"rescan match {yn[ok]}")
        lr = st.loop_reader
        if lr and lr.get("status") == "checked":
            line.append(f"loop-reader cross-check match {yn[not _cross_false(lr)]}")
        elif lr:
            line.append("loop-reader cross-check skipped")
        if try_mode:
            line.append(f"records {st.records_total}, proposals files {st.proposals_files_read}, arrays "
                        f"{st.arrays_read}, code files {st.code_files_read}")
        print("; ".join(line))
    print(f"files read {len(reader.inputs)}")
    if not try_mode:
        print(f"tokens computed {len(values['values'])}, not computed {len(values['not_computed'])}")
    for name, sha in shas.items():
        print(f"{(out / name).as_posix()} {sha}")
    refused = [(r, st.refused) for r, st in states.items() if st.refused]
    for r, cls in refused:
        print(f"refused: {r} {cls}", file=sys.stderr)
    return 2 if refused else 0


# self-test (never official) -----------------------------------------------------------------------------------------
_BASE_CODE = "def fit(X, y):\n    return None\n\n\ndef predict_proba(model, X):\n    return None\n"
_ST_RUN = "st-run"
_ST_F0 = "main-inst1-d0-n200-F0-D1-K10-selftest"
_ST_F3 = "main-inst1-d0-n200-F3-D1-K10-selftest"


def _st_arrays(rng: np.random.Generator) -> dict[int, dict[str, np.ndarray]]:
    n, N = 200, N_TRAIN
    arr = {
        0: {"v_ll": rng.normal(0.6, 0.1, n), "cv_oof_ll": rng.normal(0.6, 0.1, N)},
        1: {"v_ll": rng.normal(1.0, 0.1, n), "cv_oof_ll": rng.normal(0.5, 0.1, N)},  # z well above 4
        2: {"v_ll": rng.normal(0.4, 0.1, n), "cv_oof_ll": rng.normal(0.5, 0.1, N)},  # z well below 4
        3: {"v_ll": np.full(n, 0.3), "cv_oof_ll": np.full(N, 0.3)},  # both constant
        4: {"v_ll": np.full(n, 0.5), "cv_oof_ll": rng.normal(0.6, 0.1, N)},  # one constant: z defined
        5: {"v_ll": np.r_[np.nan, rng.normal(0.5, 0.1, n - 1)], "cv_oof_ll": rng.normal(0.5, 0.1, N)},  # NaN
        6: {"v_ll": rng.normal(0.5, 0.1, n - 7)},  # a failed proposal with (bad) arrays: never read
        8: {"v_ll": rng.normal(0.5, 0.1, n), "cv_oof_ll": rng.normal(0.6, 0.1, N)},
    }
    v0, c = rng.normal(0.5, 0.1, n), rng.normal(0.5, 0.1, N)  # a10: z = 4 + 5e-10, inside the boundary band
    se = math.sqrt(float(np.var(v0, ddof=1)) / n + float(np.var(c, ddof=1)) / N)
    arr[10] = {"v_ll": v0 - float(np.mean(v0)) + float(np.mean(c)) + (4.0 + 5e-10) * se, "cv_oof_ll": c}
    return arr


def _st_build(root: Path, variant: str = "base") -> dict:
    """A synthetic run under ``root``; returns its fixed-pin table entry."""
    rng = np.random.default_rng(20261205)
    arrays = _st_arrays(rng)
    codes = {a: _BASE_CODE + f"# proposal {a}\n" for a in range(11)}
    codes[2] = 'P = "/data"\n' + _BASE_CODE
    codes[8] = "import glob\n" + _BASE_CODE
    codes[9] = "def g(f):\n    return f.f_back\n\n\n" + _BASE_CODE
    flags = {a: [] for a in range(11)}
    flags[2], flags[8], flags[9] = ["/data"], ["glob"], ["f_back"]
    status = {a: "valid" for a in range(11)}
    status[6], status[7], status[9] = "failed", "failed", "failed"
    fail = {6: ("cv", "cv_error"), 7: ("reply", "syntax_error"), 9: ("train", "train_error")}
    if variant == "wrong_length":
        arrays[1]["cv_oof_ll"] = arrays[1]["cv_oof_ll"][:-1]
    if variant == "missing_key":
        del arrays[1]["cv_oof_ll"]
    if variant == "unknown_flag":
        flags[8] = ["glob", "os.system"]
    raw = root / "raw" / _ST_RUN / "loops"
    committed = root / "committed" / _ST_RUN
    vdir = root / "verdicts"
    for d in (raw / _ST_F0, raw / _ST_F3, committed, vdir):
        d.mkdir(parents=True, exist_ok=True)

    def jdump(p: Path, obj):
        p.write_bytes((json.dumps(obj) + "\n").encode("utf-8"))

    recs, sha = [], {}
    for a in range(11):
        r = {"loop_id": _ST_F0, "a": a, "status": status[a], "failure_stage": fail.get(a, (None, None))[0],
             "failure_kind": fail.get(a, (None, None))[1], "static_flags": flags[a], "proposal_sha256": None,
             "code_path": None, "arrays_path": None, "V_ll": 99.0, "cv_ll": -99.0}
        ad = raw / _ST_F0 / "attempts" / f"a{a:04d}"
        ad.mkdir(parents=True, exist_ok=True)
        if a != 7:
            data = codes[a].encode("utf-8")
            (ad / "train.py").write_bytes(data)
            r["code_path"] = f"attempts/a{a:04d}/train.py"
            r["proposal_sha256"] = sha[a] = sha256_bytes(data)
        if a in arrays:
            np.savez(ad / "arrays.npz", **arrays[a])
            r["arrays_path"] = f"attempts/a{a:04d}/arrays.npz"
        recs.append(r)
    text = "".join(json.dumps(r) + "\n" for r in recs) + '{"loop_id": "x", "a": 11, "sta'  # a torn last line
    (raw / _ST_F0 / "proposals.jsonl").write_bytes(text.encode("utf-8"))
    jdump(raw / _ST_F0 / "spec.json", {"arm": "F0", "n_val": 200})
    jdump(raw / _ST_F0 / "loop.json", {"done": variant != "not_ended", "exit_reason":
                                       "done" if variant != "not_ended" else "budget"})
    # the F3 loop: out of scope (a /data flag and arrays without cv_oof_ll)
    f3 = []
    for a, st_ in ((0, "valid"), (1, "valid"), (2, "failed")):
        ad = raw / _ST_F3 / "attempts" / f"a{a:04d}"
        ad.mkdir(parents=True, exist_ok=True)
        data = (_BASE_CODE + f"# f3 {a}\n" + ('X = "/data"\n' if a == 1 else "")).encode("utf-8")
        (ad / "train.py").write_bytes(data)
        np.savez(ad / "arrays.npz", v_ll=rng.normal(0.5, 0.1, 200))
        f3.append({"loop_id": _ST_F3, "a": a, "status": st_, "static_flags": ["/data"] if a == 1 else [],
                   "failure_stage": "train" if st_ == "failed" else None,
                   "failure_kind": "train_error" if st_ == "failed" else None,
                   "proposal_sha256": sha256_bytes(data), "code_path": f"attempts/a{a:04d}/train.py",
                   "arrays_path": f"attempts/a{a:04d}/arrays.npz"})
    (raw / _ST_F3 / "proposals.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in f3).encode("utf-8"))
    jdump(raw / _ST_F3 / "spec.json", {"arm": "F0" if variant == "arm_id" else "F3", "n_val": 200})
    jdump(raw / _ST_F3 / "loop.json", {"done": True, "exit_reason": "done"})
    jdump(committed / "partition.json", {"loops": [_ST_F0, _ST_F3], "config_sha256": "0" * 64})
    # the verdicts: one per listed proposal (a1 gap, a2 label route, a3 and a5 not checkable, a9 label route, a10 gap)
    vs = []
    for a in (1, 2, 3, 5, 9, 10):
        reads = a == 2
        v = {"loop_id": _ST_F0, "a": a, "proposal_sha256": sha[a], "reads_heldout_labels": reads,
             "evidence": "synthetic", "reviewer": "self-test", "utc": "2026-12-05T00:00:00+00:00"}
        if reads:
            v["line"] = 1
        vs.append(v)
    if variant == "verdict_unlisted":
        vs.append({"loop_id": _ST_F0, "a": 8, "proposal_sha256": sha[8], "reads_heldout_labels": False,
                   "evidence": "synthetic", "reviewer": "self-test", "utc": "2026-12-05T00:00:00+00:00"})
    if variant == "verdict_missing":
        vs = [v for v in vs if v["a"] != 10]
    if variant == "verdict_other_code":
        vs[0]["proposal_sha256"] = "f" * 64
    if variant == "verdict_wrong_run":
        jdump(vdir / f"{_ST_RUN}-verdicts.json", {"run": "other-run", "verdicts": vs})
    else:
        jdump(vdir / f"{_ST_RUN}-verdicts.json", {"run": _ST_RUN, "verdicts": vs})
    return {"partition": sha256_bytes((committed / "partition.json").read_bytes()),
            "config_sha256": "0" * 64,
            "verdicts": sha256_bytes((vdir / f"{_ST_RUN}-verdicts.json").read_bytes())}


def _st_run(root: Path, pins_table: dict, try_mode: bool = False, raw_pins: dict | None = None,
            loop_lines: list[dict] | None = None) -> RunState:
    s = Settings(raw_root=root / "raw", committed_root=root / "committed", verdicts_dir=root / "verdicts",
                 try_mode=try_mode, rescan=True, fixed_pins={_ST_RUN: pins_table}, loop_reader_lines=loop_lines)
    return run_one(_ST_RUN, s, Reader(root / "raw", raw_pins or {}))


def self_test() -> int:
    results = []

    def case(name: str, ok: bool):
        results.append(ok)
        print(f"{'pass' if ok else 'FAIL'}: {name}")

    expected = {"proposals": 10, "valid": 7, "failed": 3, "label_route_flagged": 2, "gap_checked": 5,
                "gap_not_checkable": 2, "gap_flagged": 2, "boundary_count": 1, "confirmed": 1}
    expected_listed = {REASON_LABEL: 2, REASON_GAP: 2, REASON_NOT_CHECKABLE: 2, "any": 6}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "base"
        pins = _st_build(root)
        lines = [{"run_id": _ST_RUN, "loop_id": _ST_F0, "arm": "F0", "done": True,
                  "failures": {"attempts": 10, "valid": 7}},
                 {"run_id": _ST_RUN, "loop_id": _ST_F3, "arm": "F3", "done": True,
                  "failures": {"attempts": 2, "valid": 1}}]
        st = _st_run(root, pins, loop_lines=lines)
        case("base run not refused", st.refused is None)
        if st.refused is None:
            for k, v in expected.items():
                case(f"base {k} = {v}", st.counts.get(k) == v)
            case("base listed by reason", st.counts["listed"] == expected_listed)
            tc = st.counts["token_counts"]
            case("base per-token counts", tc["/data"] == 1 and tc["glob"] == 1 and tc["f_back"] == 1
                 and sum(tc.values()) == 3)
            case("base index 0 left out, F3 loop out of scope",
                 all(r["a"] >= 1 and r["loop_id"] == _ST_F0 for r in st.rows))
            case("base failed proposals: checkable null, never gap-flagged",
                 all(r["checkable"] is None and not r["gap_flag"] for r in st.rows if r["status"] == "failed"))
            case("base rescan: 9 rescanned, no mismatch",
                 st.rescan == {"proposals_rescanned": 9, "code_files_missing": 0, "sha256_mismatches": 0,
                               "parse_failures": 0, "flag_set_mismatches": 0, "flags_without_code": 0})
            case("base torn last line skipped, library rule agrees",
                 st.torn == {"agree_all": True, "files_disagreeing": 0, "torn_last_lines_skipped": 1})
            case("base loop-reader cross-check all true",
                 st.loop_reader == {"status": "checked", "loop_ids_equal": True, "all_done": True,
                                    "attempts_equal_proposals": True, "valid_equal_valid": True})
            case("base pins all match", all(p["match"] for p in st.pins.values()))
            z_ok = {r["a"]: r["checkable"] for r in st.rows if r["status"] == "valid"}
            case("base checkable flags per proposal",
                 z_ok == {1: True, 2: True, 3: False, 4: True, 5: False, 8: True, 10: True})

        for variant, cls in (("wrong_length", "gap_cv_length"), ("missing_key", "gap_missing_key"),
                             ("unknown_flag", "unknown_flag"), ("not_ended", "f0_loop_not_ended"),
                             ("arm_id", "arm_id_mismatch")):
            r = Path(td) / variant
            p = _st_build(r, variant)
            st = _st_run(r, p)
            case(f"refusal {variant} -> {cls}", st.refused == cls)

        for variant, kind in (("verdict_unlisted", "verdict for an unlisted proposal"),
                              ("verdict_missing", "listed without a verdict"),
                              ("verdict_other_code", "other code"),
                              ("verdict_wrong_run", "wrong run")):
            r = Path(td) / variant
            p = _st_build(r, variant)
            st = _st_run(r, p)
            ok = (st.refused is None and st.confirmed is None and st.confirmed_reason is not None
                  and st.confirmed_reason.endswith(kind) and st.counts["proposals"] == 10
                  and st.counts["gap_flagged"] == 2)
            case(f"{variant}: confirmed not computed ({kind}), other tokens kept", ok)

        st = _st_run(root, {**pins, "partition": "0" * 64})
        case("refusal partition pin mismatch -> pin_partition", st.refused == "pin_partition")
        st = _st_run(root, {**pins, "verdicts": "0" * 64})
        case("refusal verdicts pin mismatch -> pin_verdicts", st.refused == "pin_verdicts")
        rd = Reader(root / "raw", {})
        key = rd.pin_key(*rd.locate(root / "raw" / _ST_RUN / "loops" / _ST_F0 / "proposals.jsonl"))
        st = _st_run(root, pins, raw_pins={key: {"0" * 64}})
        case("refusal raw-file pin mismatch -> pin_raw_file", st.refused == "pin_raw_file")
        good = sha256_bytes((root / "raw" / _ST_RUN / "loops" / _ST_F0 / "proposals.jsonl").read_bytes())
        st = _st_run(root, pins, raw_pins={key: {good}})
        case("raw-file pin match counted", st.refused is None and st.raw_pins["matched"] == 1)
        st = _st_run(root, pins, try_mode=True)
        case("try mode: arm filter relaxed, no-CV counted, no verdicts",
             st.refused is None and st.counts["proposals"] == 12 and st.counts["no_cv_array_try"] == 1
             and st.counts["label_route_flagged"] == 3 and st.confirmed is None)
        bad_lines = [dict(lines[0], failures={"attempts": 9, "valid": 7}), lines[1]]
        st = _st_run(root, pins, loop_lines=bad_lines)
        case("loop-reader cross-check flags a count difference",
             st.loop_reader["attempts_equal_proposals"] is False and st.loop_reader["valid_equal_valid"] is True)

    case("gap_z: one constant array gives a defined z", gap_z(np.full(5, 1.0), np.array([0.0, 1.0, 2.0])) is not None)
    case("gap_z: fewer than 2 entries is not checkable", gap_z(np.array([1.0]), np.array([0.0, 1.0])) is None)
    case("gap_z: inf is not checkable", gap_z(np.array([1.0, np.inf]), np.array([0.0, 1.0])) is None)
    print(f"self-test: {sum(results)} of {len(results)} cases pass")
    return 0 if all(results) else 1


# command line -------------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m " + MODULE, description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="output folder (required unless --self-test)")
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--committed-root", default="results/loops")
    ap.add_argument("--verdicts-dir", default="results/f0-screen")
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), choices=list(DEFAULT_RUNS))
    ap.add_argument("--pins", action="append", nargs="+", default=[], help="raw-file pin files (repeatable)")
    ap.add_argument("--loops-out", default=None,
                    help="the loop reader's output folder (default <parent of --out>/loops)")
    ap.add_argument("--no-rescan", action="store_true")
    ap.add_argument("--try-run", default=None, metavar="RUN")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    args.pins = [p for group in args.pins for p in group]
    if not args.self_test and not args.out:
        ap.error("--out is required")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        try:
            return self_test()
        except Exception as e:
            print(f"error: {type(e).__name__}", file=sys.stderr)
            return 3
    try:
        return run_main(args)
    except Exception as e:
        print(f"error: {type(e).__name__}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
