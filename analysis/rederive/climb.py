"""R39 by measured climb type: optimism and the decomposition, two-step minus one-step (sheet docs/rederive/climb.md).

A second program, written blind to the original code from its sheet alone (results/decisions.md, 2026-12-05
(later)). It reads only first-stage outputs: the shared loop reader's views (``analysis.rederive.loops``) for the
optimism part and the shared replay program's folders (``analysis.rederive.replay``) for the decomposition part, plus
the admission record's ``admitted[].id`` / ``admitted[].measured_climb`` and the instance cards'
``meta.admission.measured_climb``. It opens no raw record.

For each part it builds rows (sheet 4.3, 4.4), sorts them (4.6), groups them by (label, n_val, read K) (4.5) and,
per group, stratum and quantity, computes the plain mean over loops and a two-stage cluster bootstrap (instances, then
loops within each drawn instance; sheet section 6, docs/g3-interface.md section 6), then the two-step minus one-step
difference with its percentile intervals (4.8). The tokens of sheet section 5 are read off those readings.

Outputs (sheet section 8): ``DIR/values.json``, ``DIR/readings.jsonl`` (diagnostics) and ``DIR/meta.json``. The
console shows only counts, paths and sha256s; a refusal is one stderr line ``refused: <reason>`` and exit code 2.

Usage:
    uv run python -m analysis.rederive.climb --out DIR [--loops-out DIR_L] [--replay-out DIR_R]
        [--loops-views NAME[,NAME...]|none] [--replays NAME[,NAME...]|none]
        [--admission results/admission/admission-20261002/meta.json] [--instances-dir instances] [--B 2000]
        [--loops-file VIEW=PATH ...] [--replay-dir NAME=PATH ...] [--assume-namespace NS]
"""
from __future__ import annotations

import os

# single-threaded (sheet section 8): set before numpy loads
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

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

from harness.config import REAL_NAMESPACES  # noqa: E402

UNIT = "climb"
REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = "docs/rederive/climb.md"
OUTPUT_NAMES = ("values.json", "readings.jsonl", "meta.json")

# --- settings (sheet 3.1, 3.5, 4.1, section 6) ----------------------------------------------------------------------
DEFAULT_VIEWS = ("f1-controls", "f0f3", "k300", "d2", "glm")
DEFAULT_REPLAYS = ("f1-controls", "c3r-2k-20k", "f0f3", "k300", "d2", "glm")
ADMISSION_DEFAULT = "results/admission/admission-20261002/meta.json"
ADMISSION_PIN = "e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b"
INSTANCES_DEFAULT = "instances"
B_DEFAULT = 2000
ORIGINAL_B = 2000
ORIGINAL_NUMPY = "2.5.3"
BASE_SEED = 20261016
SEED_PREFIX = ("inference", "mean", "m4-climb")
SEED_PARTS_RULE = ("[inference, mean, m4-climb, STRATUM, LABEL, n<n_val>, K<read K>]; generator "
                   "numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., crc32(p_m)])), "
                   "crc32 = zlib.crc32 of the part's UTF-8 text; one fresh generator per reading; the quantity, the "
                   "namespace and the part's name are not parts (sheet 6.2)")
LEVEL_95 = 95 / 100
LEVEL_90 = 90 / 100

STRATA = ("two_step", "one_step")
# PREREG.md:297: 7 two-step and 5 one-step instances
STRATA_SIZES = {"two_step": 7, "one_step": 5}
# PREREG.md:280-293, the "Measured climb type" column (cross-check, sheet 4.1)
PREREG_TABLE = {
    "pool-000": "two_step", "pool-002": "two_step", "pool-004": "two_step", "pool-006": "two_step",
    "pool-008": "two_step", "pool-010": "two_step", "pool-009": "two_step",
    "pool-003": "one_step", "pool-007": "one_step", "pool-013": "one_step", "pool-029": "one_step",
    "pool-035": "one_step",
}

GATED_ARMS = ("F1-fresh-seed", "F1-train-cv")  # harness/rules.py:44; PREREG.md:1644
GATED_RUNS = ("m3-online-confirmation", "m3-real-online")  # PREREG.md:1644

OPT_QUANTITIES = ("O_SU", "tgain_SU")
DEC_QUANTITIES = ("S_K_SU", "A_K_SU")

# the original's inputs (sheet 3.5), recorded beside the files read in their place
ORIGINAL_VIEW_PINS = {
    "f1-controls": ("results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl",
                    "e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307"),
    "f0f3": ("results/m4-estimands/m4-estimands-20261129/f0f3/loops.jsonl",
             "d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df"),
    "k300": ("results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl",
             "2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4"),
    "d2": ("results/m4-estimands/m4-estimands-20261129/d2/loops.jsonl",
           "3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881"),
    "glm": ("results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl",
            "6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27"),
}
ORIGINAL_REPLAY_PINS = {  # name: (replay_loops.jsonl, replay.json)
    "f1-controls": ("f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636",
                    "9870ccba8a6612903fe990a289e1d633c7b7a3c5af4976b124d9cc21ed78dc9b"),
    "c3r-2k-20k": ("46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc",
                   "a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d"),
    "f0f3": ("5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da",
             "711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6"),
    "k300": ("9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a",
             "02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44"),
    "d2": ("3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86",
           "36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e"),
    "glm": ("dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193",
            "3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97"),
}
ORIGINAL_REPLAY_ROOT = "results/raw/m4-decomp/m4-decomp-20261129"  # on the 285H
ORIGINAL_RECORD = {
    "git_commit": "64463eac4b76cb493c2d0899ac2612e42febc691",
    "prereg_sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    "python": "3.12.15", "numpy": "2.5.3", "scipy": "1.18.1", "threads": 1,
    "module_sha256": "6ab1398bcf24fa308a96efa5a79a8b5d227135e936e70832ea4160de0afe4eaf",
}

# --- the tokens (sheet section 5, hard-coded; the token file is not read) ------------------------------------------
OPT_LABEL = "F1/D1/K100/luna-flex"
DEC_LABEL = "F1/m2-f1-grid/K100/luna-flex"
READ_K = 100


def _token_map() -> list[dict]:
    toks: list[dict] = []
    for short, q in (("e1", "O_SU"), ("e2", "tgain_SU")):
        for n in (200, 2000, 20000):
            base = f"C80.{short}_n{n}"
            loc = f"optimism[{OPT_LABEL}, {n}, {READ_K}].quantities.{q}.two_step_minus_one_step"
            for suffix, field, cls, l_field in (("", "point", "E", "point"), ("_lo", "lo", "B", "ci95[0]"),
                                                ("_hi", "hi", "B", "ci95[1]")):
                toks.append({"id": base + suffix, "part": "optimism", "label": OPT_LABEL, "n": n, "K": READ_K,
                             "q": q, "field": field, "cls": cls, "locator": f"{loc}.{l_field}"})
    for short, q in (("s", "S_K_SU"), ("a", "A_K_SU")):
        base = f"C92.{short}"
        loc = f"decomposition[{DEC_LABEL}, 200, {READ_K}].quantities.{q}.two_step_minus_one_step"
        for suffix, field, cls, l_field in (("", "point", "E", "point"), ("_lo", "lo", "B", "ci95[0]"),
                                            ("_hi", "hi", "B", "ci95[1]")):
            toks.append({"id": base + suffix, "part": "decomposition", "label": DEC_LABEL, "n": 200, "K": READ_K,
                         "q": q, "field": field, "cls": cls, "locator": f"{loc}.{l_field}"})
    for tid, stratum in (("C92.loops_one", "one_step"), ("C92.loops_two", "two_step")):
        toks.append({"id": tid, "part": "decomposition", "label": DEC_LABEL, "n": 200, "K": READ_K, "q": "S_K_SU",
                     "field": "loops", "stratum": stratum, "cls": "E",
                     "locator": f"decomposition[{DEC_LABEL}, 200, {READ_K}].quantities.S_K_SU.{stratum}.loops"})
    return toks


TOKENS = _token_map()


# --- small helpers --------------------------------------------------------------------------------------------------
class Refused(Exception):
    """A refusal of a part (sheet 4.9): the part stops, its tokens are not computed."""


class StrataRefused(Exception):
    """A refusal of the strata (sheet 4.1, 4.9): both parts stop."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def show(path) -> str:
    """A path for meta.json and the console: relative to the repository root where possible (forward slashes),
    else absolute with the home folder as '~'."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        s = p.as_posix()
        home = Path.home().resolve().as_posix()
        return "~" + s[len(home):] if s.startswith(home) else s


def resolve_arg(p: str | Path) -> Path:
    """A path option: absolute as given; relative to the working folder."""
    return Path(p) if Path(p).is_absolute() else (Path.cwd() / p)


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_finite_num(x) -> bool:
    return is_num(x) and math.isfinite(float(x))


def as_int(x, what: str, key) -> int:
    if isinstance(x, bool) or x is None:
        raise Refused(f"line {key} has no integer {what}")
    if isinstance(x, int):
        return x
    if isinstance(x, float) and x.is_integer():
        return int(x)
    raise Refused(f"line {key} has no integer {what}")


def finite_or_none(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def clean(obj):
    """JSON-ready copy: numpy scalars to Python; a non-finite float to null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


def git_state() -> dict:
    def git(*a: str) -> str | None:
        try:
            r = subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    me = Path(__file__).resolve()
    mine = git("status", "--porcelain", "--", me.relative_to(REPO_ROOT).as_posix())
    return {"commit": head.strip() if head else None,
            "dirty_tracked": None if status is None else bool(status.strip()),
            "module_status": None if mine is None else (mine.strip()[:2].strip() or "committed, unchanged"),
            "module_sha256": sha256_bytes(me.read_bytes())}


def parse_jsonl(data: bytes, what: str) -> list[dict]:
    """The lines of a first-stage JSONL output, in order (empty lines ignored). A line that does not parse, or is not
    an object, refuses the part."""
    out = []
    for i, raw in enumerate(data.split(b"\n")):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise Refused(f"{what}: line {i + 1} does not parse") from None
        if not isinstance(obj, dict):
            raise Refused(f"{what}: line {i + 1} is not a JSON object")
        out.append(obj)
    return out


class Inputs:
    """Every file read, with path, sha256 and its check (meta.json ``inputs``)."""

    def __init__(self):
        self.files: list[dict] = []

    def read(self, path: Path, role: str) -> bytes:
        data = path.read_bytes()
        self.files.append({"path": show(path), "role": role, "sha256": sha256_bytes(data)})
        return data

    def set_check(self, path: Path, **kw) -> None:
        sp = show(path)
        for e in reversed(self.files):
            if e["path"] == sp:
                e.update(kw)
                return


# --- first-stage meta lookups (sheet 3.2, 3.3) ----------------------------------------------------------------------
def _listed_entries(meta: dict) -> list[tuple[str, str]]:
    """(listed path, sha256) pairs of a first-stage meta.json's ``outputs`` (a map or a list of {path, sha256})."""
    out: list[tuple[str, str]] = []
    o = meta.get("outputs") if isinstance(meta, dict) else None
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str):
                out.append((str(k), v.lower()))
            elif isinstance(v, dict) and isinstance(v.get("sha256"), str):
                out.append((str(k), v["sha256"].lower()))
    elif isinstance(o, list):
        for e in o:
            if isinstance(e, dict) and isinstance(e.get("path"), str) and isinstance(e.get("sha256"), str):
                out.append((e["path"], e["sha256"].lower()))
    return out


def _norm(p: str) -> str:
    s = p.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def listed_check(meta: dict | None, file_path: Path, base_dir: Path, found_sha: str,
                 view_name: str | None = None) -> dict:
    """The file's check against the sha256 its first-stage meta lists for it, matched by the file's path (relative
    to the first-stage folder, to the working folder, to the repository root, or absolute) or, failing that, by its
    name when exactly one listed output has that name. Returns {status: match|differs|unlisted, listed: [...]}."""
    if meta is None:
        return {"status": "unlisted", "why": "no first-stage meta.json", "listed": []}
    entries = _listed_entries(meta)
    try:
        rel = file_path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel = file_path.name
    target = file_path.resolve()
    shas: list[str] = []
    for p, sha in entries:
        np_ = _norm(p)
        hit = np_ == rel or np_.endswith("/" + rel)
        if not hit:
            for root in (Path.cwd(), REPO_ROOT, base_dir):
                cand = Path(np_) if Path(np_).is_absolute() else root / np_
                try:
                    if cand.resolve() == target:
                        hit = True
                        break
                except OSError:
                    pass
        if hit:
            shas.append(sha)
    if view_name is not None and not shas:
        vw = meta.get("views_written") if isinstance(meta, dict) else None
        if isinstance(vw, dict) and isinstance(vw.get(view_name), dict) and \
                isinstance(vw[view_name].get("sha256"), str):
            shas.append(vw[view_name]["sha256"].lower())
    if not shas:
        same_name = [sha for p, sha in entries if _norm(p).rsplit("/", 1)[-1] == file_path.name]
        if len(same_name) == 1:
            shas = same_name
    if not shas:
        return {"status": "unlisted", "listed": []}
    return {"status": "match" if found_sha in shas else "differs", "listed": sorted(set(shas))}


def first_stage_commit(meta: dict | None):
    if not isinstance(meta, dict):
        return None
    g = meta.get("git")
    if isinstance(g, dict) and g.get("commit"):
        return g.get("commit")
    return meta.get("git_commit")


def load_first_stage_meta(dir_: Path, inputs: Inputs, role: str) -> tuple[dict | None, dict]:
    p = dir_ / "meta.json"
    if not p.is_file():
        return None, {"path": show(p), "present": False}
    data = inputs.read(p, role)
    try:
        m = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        m = None
    return (m if isinstance(m, dict) else None), {"path": show(p), "present": True, "sha256": sha256_bytes(data),
                                                   "parsed": isinstance(m, dict),
                                                   "git_commit": first_stage_commit(m)}


# --- the strata (sheet 4.1) ----------------------------------------------------------------------------------------
def load_strata(admission: Path, instances_dir: Path, inputs: Inputs) -> dict:
    if not admission.is_file():
        raise StrataRefused(f"admission record missing: {show(admission)}")
    data = inputs.read(admission, "admission record")
    sha = sha256_bytes(data)
    pin_ok = sha == ADMISSION_PIN
    inputs.set_check(admission, pin=ADMISSION_PIN, pin_check="match" if pin_ok else "differs")
    if not pin_ok:
        raise StrataRefused("admission record does not match its pin")
    try:
        rec = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StrataRefused("admission record does not parse") from None
    admitted = rec.get("admitted") if isinstance(rec, dict) else None
    if not isinstance(admitted, list) or not admitted:
        raise StrataRefused("admission record has no non-empty 'admitted' list")
    measured: dict[str, str] = {}
    for i, e in enumerate(admitted):
        if not isinstance(e, dict):
            raise StrataRefused(f"admitted entry {i} is not an object")
        iid, mc = e.get("id"), e.get("measured_climb")
        if not isinstance(iid, str) or not iid:
            raise StrataRefused(f"admitted entry {i} has no id")
        if mc not in STRATA:
            raise StrataRefused(f"admitted entry {iid} has no measured_climb of two_step or one_step")
        if iid in measured:
            raise StrataRefused(f"admitted id {iid} is listed twice")
        measured[iid] = mc
    strata = {s: sorted(i for i, m in measured.items() if m == s) for s in STRATA}
    for s in STRATA:
        if len(strata[s]) != STRATA_SIZES[s]:
            raise StrataRefused(f"stratum {s} has {len(strata[s])} instances, PREREG.md:297 states "
                                f"{STRATA_SIZES[s]}")
    # cross-check (this sheet's addition): the cards and PREREG.md:280-293's table
    card_checks = {}
    for iid in sorted(measured):
        cp = instances_dir / f"{iid}.json"
        if not cp.is_file():
            raise StrataRefused(f"instance card missing for the cross-check: {show(cp)}")
        cdata = inputs.read(cp, "instance card")
        try:
            card = json.loads(cdata.decode("utf-8"))
            cm = card["meta"]["admission"]["measured_climb"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
            raise StrataRefused(f"instance card {iid} has no meta.admission.measured_climb") from None
        card_checks[iid] = "match" if cm == measured[iid] else "differs"
        if cm != measured[iid]:
            raise StrataRefused(f"instance card {iid}: measured_climb differs from the admission record")
    table = {s: sorted(i for i, m in PREREG_TABLE.items() if m == s) for s in STRATA}
    if table != strata:
        raise StrataRefused("strata differ from the table at PREREG.md:280-293")
    return {"two_step": strata["two_step"], "one_step": strata["one_step"],
            "of": {i: s for s in STRATA for i in strata[s]},
            "admission_pin_check": "match", "card_cross_check": card_checks,
            "prereg_table_check": "match", "sizes_check": "match (PREREG.md:297)"}


# --- shared row bookkeeping (sheet 3.6, 4.2, 4.6) -------------------------------------------------------------------
def check_unique_keys(lines: list[tuple[str, dict]], what: str) -> None:
    seen: dict[tuple, str] = {}
    for src, x in lines:
        key = (x.get("run_id"), x.get("loop_id"))
        if key in seen:
            raise Refused(f"the loop ({key[0]}, {key[1]}) appears twice among the {what} ({seen[key]}, {src})")
        seen[key] = src


def left_out(namespace, instance_id, strata: dict, counts: dict, named: dict) -> str | None:
    """Sheet 4.2: None when kept, else the reason; counts and names the left-out lines."""
    if namespace in REAL_NAMESPACES:
        counts["real dataset"] += 1
        return "real dataset"
    if instance_id not in strata["of"]:
        counts["instance outside the strata"] += 1
        named[str(instance_id)] = named.get(str(instance_id), 0) + 1
        return "instance outside the strata"
    return None


def row_sort_key(r: dict):
    return (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"]), str(r["run_id"]),
            str(r["loop_id"]))


def make_label(arm, middle, K, proposer_label) -> str:
    """Sheet 4.5: arm / middle / K<K> / proposer label; a null middle part or K is left out with its slash; a null
    arm or proposer label is the text 'None'."""
    parts = [str(arm)]
    if middle is not None:
        parts.append(str(middle))
    if K is not None:
        parts.append(f"K{K}")
    parts.append(str(proposer_label))
    return "/".join(parts)


# --- the optimism part (sheet 3.2, 4.3) -----------------------------------------------------------------------------
def optimism_part(names: list[str], args, strata: dict, inputs: Inputs, info: dict) -> list[dict]:
    dir_l = resolve_arg(args.loops_out) if args.loops_out else resolve_arg(args.out).parent / "loops"
    overrides = dict(args.loops_file_map)
    info["loops_out"] = show(dir_l)
    info["views"] = names
    meta_l, meta_info = (None, {"path": show(dir_l / "meta.json"), "present": False, "read": False})
    if any(v not in overrides for v in names):
        meta_l, meta_info = load_first_stage_meta(dir_l, inputs, "loop reader meta.json")
    info["first_stage_meta"] = meta_info
    info["unused_loops_file_overrides"] = sorted(v for v in overrides if v not in names)
    all_lines: list[tuple[str, dict]] = []
    info["view_files"] = []
    for v in names:
        if v in overrides:
            p = resolve_arg(overrides[v])
        else:
            p = dir_l / "views" / f"{v}.jsonl"
        if not p.is_file():
            raise Refused(f"view {v} missing: {show(p)}")
        data = inputs.read(p, f"view {v}")
        sha = sha256_bytes(data)
        entry = {"view": v, "path": show(p), "sha256": sha}
        if v in overrides:
            pin_path, pin_sha = ORIGINAL_VIEW_PINS.get(v, (None, None))
            entry["source"] = "--loops-file"
            entry["check"] = "not checked against the loop reader's meta.json (--loops-file)"
            entry["original_pin_check"] = ("no pin" if pin_sha is None else
                                           ("match" if sha == pin_sha else "differs"))
            inputs.set_check(p, first_stage_check="not checked (--loops-file)",
                             original_pin_check=entry["original_pin_check"])
        else:
            chk = listed_check(meta_l, p, dir_l, sha, view_name=v)
            entry["check"] = chk["status"]
            inputs.set_check(p, first_stage_check=chk["status"])
            if chk["status"] == "differs":
                info["view_files"].append(entry)
                raise Refused(f"view {v}: sha256 differs from the loop reader's meta.json")
        info["view_files"].append(entry)
        lines = parse_jsonl(data, f"view {v}")
        entry["lines"] = len(lines)
        all_lines.extend((v, x) for x in lines)
    info["input_lines"] = len(all_lines)
    check_unique_keys(all_lines, "views")

    counts = {"real dataset": 0, "instance outside the strata": 0}
    named: dict[str, int] = {}
    kept = []
    for v, x in all_lines:
        if left_out(x.get("namespace"), x.get("instance_id"), strata, counts, named) is None:
            kept.append(x)
    info["kept_lines"] = len(kept)
    info["left_out"] = counts
    info["left_out_instances"] = dict(sorted(named.items()))

    # the read points: every integer read K any kept line has (sheet 4.3)
    points = set()
    for x in kept:
        for e in (x.get("reads") or []):
            if isinstance(e, dict):
                k = e.get("K")
                if isinstance(k, int) and not isinstance(k, bool):
                    points.add(k)
                elif isinstance(k, float) and k.is_integer():
                    points.add(int(k))
    points = sorted(points)
    info["read_points"] = points

    skips: dict[str, dict[str, int]] = {}
    disagree = {"E1_SU": 0, "E2_SU": 0}
    rows = []
    for K in points:
        sk = {"not done": 0, "no read at K": 0, "T_K unknown": 0, "no sigma0": 0}
        for x in kept:
            key = (x.get("run_id"), x.get("loop_id"))
            if x.get("done") is not True:
                sk["not done"] += 1
                continue
            entry = None
            for e in (x.get("reads") or []):
                if isinstance(e, dict) and is_num(e.get("K")) and float(e["K"]) == K:
                    entry = e
                    break
            if entry is None:
                sk["no read at K"] += 1
                continue
            if entry.get("T_K") is None:
                sk["T_K unknown"] += 1
                continue
            s0 = x.get("sigma0_ll")
            if s0 is None or s0 == 0:
                sk["no sigma0"] += 1
                continue
            draw = as_int(x.get("draw"), "draw", key)
            n_val = as_int(x.get("n_val"), "n_val", key)
            su = float(s0) / math.sqrt(n_val)
            V0, T0, VK, TK = x.get("V_0"), x.get("T_0"), entry.get("V_K"), entry.get("T_K")
            tgain = (float(T0) - float(TK)) if is_num(T0) and is_num(TK) else None
            vgain = (float(V0) - float(VK)) if is_num(V0) and is_num(VK) else None
            o_su = ((vgain - tgain) / su) if (vgain is not None and tgain is not None) else None
            t_su = (tgain / su) if tgain is not None else None
            for name, mine in (("E1_SU", o_su), ("E2_SU", t_su)):
                theirs = entry.get(name)
                if mine is None and theirs is None:
                    continue
                if mine is None or not is_num(theirs) or \
                        abs(mine - float(theirs)) > 1e-12 * max(1.0, abs(float(theirs))):
                    disagree[name] += 1
            rows.append({
                "run_id": x.get("run_id"), "loop_id": x.get("loop_id"), "namespace": x.get("namespace"),
                "instance_id": x.get("instance_id"), "draw": draw, "n_val": n_val, "arm": x.get("arm"),
                "disclosure": x.get("disclosure"), "K": x.get("K"), "proposer_label": x.get("proposer_label"),
                "read_K": K, "truncated": bool(entry.get("truncated")),
                "O_SU": o_su, "tgain_SU": t_su,
                "stratum": strata["of"][x.get("instance_id")],
                "label": make_label(x.get("arm"), x.get("disclosure"), x.get("K"), x.get("proposer_label")),
            })
        skips[str(K)] = sk
    info["skips"] = skips
    info["E1_E2_SU_disagreements"] = disagree
    rows.sort(key=row_sort_key)
    info["rows"] = len(rows)
    return rows


# --- the decomposition part (sheet 3.3, 4.4) ------------------------------------------------------------------------
def decomposition_part(names: list[str], args, strata: dict, inputs: Inputs, info: dict) -> list[dict]:
    dir_r = resolve_arg(args.replay_out) if args.replay_out else resolve_arg(args.out).parent / "replay"
    overrides = dict(args.replay_dir_map)
    info["replay_out"] = show(dir_r)
    info["replays"] = names
    meta_r, meta_info = (None, {"path": show(dir_r / "meta.json"), "present": False, "read": False})
    if any(r not in overrides for r in names):
        meta_r, meta_info = load_first_stage_meta(dir_r, inputs, "replay program meta.json")
    info["first_stage_meta"] = meta_info
    info["unused_replay_dir_overrides"] = sorted(r for r in overrides if r not in names)
    info["replay_files"] = []
    all_lines: list[tuple[str, dict]] = []
    namespace_of: dict[str, str] = {}
    for r in names:
        overridden = r in overrides
        folder = resolve_arg(overrides[r]) if overridden else dir_r / r
        lp, sp = folder / "replay_loops.jsonl", folder / "replay_summary.json"
        entry = {"replay": r, "folder": show(folder), "source": "--replay-dir" if overridden else "replay-out"}
        info["replay_files"].append(entry)
        if not lp.is_file():
            raise Refused(f"replay {r} missing: {show(lp)}")
        if not overridden:
            reps = meta_r.get("replays") if isinstance(meta_r, dict) else None
            rentry = reps.get(r) if isinstance(reps, dict) else None
            complete = isinstance(rentry, dict) and (rentry.get("complete") is True or
                                                     rentry.get("status") == "complete")
            entry["marked_complete"] = complete
            if not complete:
                raise Refused(f"replay {r} is not marked complete in the replay program's meta.json")
        ldata = inputs.read(lp, f"replay {r} replay_loops.jsonl")
        lsha = sha256_bytes(ldata)
        entry["replay_loops"] = {"path": show(lp), "sha256": lsha}
        pins = ORIGINAL_REPLAY_PINS.get(r)
        if overridden:
            entry["replay_loops"]["check"] = "not checked against the replay program's meta.json (--replay-dir)"
            entry["replay_loops"]["original_pin_check"] = ("no pin" if pins is None else
                                                           ("match" if lsha == pins[0] else "differs"))
            inputs.set_check(lp, first_stage_check="not checked (--replay-dir)",
                             original_pin_check=entry["replay_loops"]["original_pin_check"])
        else:
            chk = listed_check(meta_r, lp, dir_r, lsha)
            entry["replay_loops"]["check"] = chk["status"]
            inputs.set_check(lp, first_stage_check=chk["status"])
            if chk["status"] == "differs":
                raise Refused(f"replay {r}: replay_loops.jsonl sha256 differs from the replay program's meta.json")
        if sp.is_file():
            sdata = inputs.read(sp, f"replay {r} replay_summary.json")
            ssha = sha256_bytes(sdata)
            entry["replay_summary"] = {"path": show(sp), "sha256": ssha}
            if overridden:
                entry["replay_summary"]["check"] = "not checked against the replay program's meta.json (--replay-dir)"
                inputs.set_check(sp, first_stage_check="not checked (--replay-dir)")
            else:
                chk = listed_check(meta_r, sp, dir_r, ssha)
                entry["replay_summary"]["check"] = chk["status"]
                inputs.set_check(sp, first_stage_check=chk["status"])
                if chk["status"] == "differs":
                    raise Refused(f"replay {r}: replay_summary.json sha256 differs from the replay program's "
                                  f"meta.json")
            try:
                summ = json.loads(sdata.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise Refused(f"replay {r}: replay_summary.json does not parse") from None
            if not isinstance(summ, dict):
                raise Refused(f"replay {r}: replay_summary.json is not an object")
            nss, run_ids = summ.get("namespaces"), summ.get("run_ids")
            if not isinstance(nss, list) or len(nss) != 1:
                raise Refused(f"replay {r}: namespaces does not hold exactly one entry")
            if isinstance(run_ids, list):
                gated = [x for x in run_ids if x in GATED_RUNS]
                if gated:
                    raise Refused(f"replay {r}: run_ids include a gated run ({', '.join(map(str, gated))})")
            entry["run_ids"] = run_ids if isinstance(run_ids, list) else None
            namespace_of[r] = nss[0]
            entry["namespace_source"] = "replay_summary.json"
        elif args.assume_namespace is not None:
            namespace_of[r] = args.assume_namespace
            entry["replay_summary"] = None
            entry["namespace_source"] = "--assume-namespace"
            entry["run_ids"] = None
            entry["gated_run_check"] = "not possible: no replay_summary.json"
        else:
            raise Refused(f"replay {r}: replay_summary.json missing and no --assume-namespace")
        if pins is not None:
            entry["original_pins"] = {
                "replay_loops.jsonl": {"original": f"{ORIGINAL_REPLAY_ROOT}/{r}/replay_loops.jsonl",
                                       "sha256": pins[0], "read_in_place": show(lp), "read_sha256": lsha},
                "replay.json": {"original": f"{ORIGINAL_REPLAY_ROOT}/{r}/replay.json", "sha256": pins[1],
                                "read_in_place": entry["replay_summary"]["path"] if entry["replay_summary"] else None,
                                "note": "the original's replay.json and this program's replay_summary.json are "
                                        "different files; recorded, not compared"},
            }
        lines = parse_jsonl(ldata, f"replay {r}")
        entry["lines"] = len(lines)
        all_lines.extend((r, x) for x in lines)
    info["input_lines"] = len(all_lines)

    for r, x in all_lines:
        key = (x.get("run_id"), x.get("loop_id"))
        if x.get("arm") in GATED_ARMS:
            raise Refused(f"replay {r}: line {key} has a gated arm")
        reads = x.get("reads")
        if not isinstance(reads, dict) or not isinstance(reads.get("valid"), list):
            raise Refused(f"replay {r}: line {key} has no reads.valid")
    check_unique_keys(all_lines, "replays")

    counts = {"real dataset": 0, "instance outside the strata": 0}
    named: dict[str, int] = {}
    rows = []
    kept = 0
    null_incumbent = 0
    for r, x in all_lines:
        ns = namespace_of[r]
        if left_out(ns, x.get("instance_id"), strata, counts, named) is not None:
            continue
        kept += 1
        key = (x.get("run_id"), x.get("loop_id"))
        draw = as_int(x.get("draw"), "draw", key)
        n_val = as_int(x.get("n_val"), "n_val", key)
        disc = x.get("disclosure")
        middle = disc if (isinstance(disc, str) and disc) else x.get("experiment")
        label = make_label(x.get("arm"), middle, x.get("K"), x.get("proposer_label"))
        for e in x["reads"]["valid"]:
            if not isinstance(e, dict) or e.get("incumbent") is None:
                null_incumbent += 1
                continue
            rows.append({
                "run_id": x.get("run_id"), "loop_id": x.get("loop_id"), "namespace": ns,
                "instance_id": x.get("instance_id"), "draw": draw, "n_val": n_val, "arm": x.get("arm"),
                "experiment": x.get("experiment"), "K": x.get("K"), "proposer_label": x.get("proposer_label"),
                "read_K": as_int(e.get("K"), "read K", key), "truncated": bool(e.get("truncated")),
                "S_K_SU": e.get("S_K_SU"), "A_K_SU": e.get("A_K_SU"),
                "stratum": strata["of"][x.get("instance_id")], "label": label,
            })
    info["kept_lines"] = kept
    info["left_out"] = counts
    info["left_out_instances"] = dict(sorted(named.items()))
    info["reads_with_null_incumbent"] = null_incumbent
    rows.sort(key=row_sort_key)
    info["rows"] = len(rows)
    return rows


# --- the bootstrap (sheet section 6; docs/g3-interface.md section 6) -----------------------------------------------
def seed_parts(stratum: str, label: str, n_val: int, read_K: int) -> list[str]:
    return [*SEED_PREFIX, stratum, label, f"n{n_val}", f"K{read_K}"]


def seed_string(parts: list[str]) -> str:
    return "/".join([str(BASE_SEED), *[str(p) for p in parts]])


def generator(parts: list[str]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [BASE_SEED, *[zlib.crc32(str(p).encode("utf-8")) for p in parts]]))


def multiplicities(parts: list[str], cluster_labels: list[str], B: int, cache: dict) -> np.ndarray:
    """The (B, U) multiplicity matrix W of sheet 6.3: clusters in order of first appearance among the units; per
    replicate, the drawn clusters (one call G.integers(0, I, I), none when I = 1), then per drawn cluster one call
    G.integers(0, s, s) of positions within its units."""
    key = (tuple(parts), tuple(cluster_labels), B)
    if key in cache:
        return cache[key]
    order: list[str] = []
    members: dict[str, list[int]] = {}
    for i, lab in enumerate(cluster_labels):
        if lab not in members:
            members[lab] = []
            order.append(lab)
        members[lab].append(i)
    clusters = [np.asarray(members[lab], dtype=np.int64) for lab in order]
    I, U = len(clusters), len(cluster_labels)
    G = generator(parts)
    W = np.zeros((B, U), dtype=np.int64)
    for b in range(B):
        drawn = [0] if I == 1 else G.integers(0, I, I)
        row = W[b]
        for c in drawn:
            m = clusters[int(c)]
            s = len(m)
            picks = G.integers(0, s, s)
            np.add.at(row, m[picks], 1)
    cache[key] = W
    return W


def quantile(values: np.ndarray, p: float) -> float:
    """numpy's default (linear) quantile; with an infinite value, the rule of sheet 6.4."""
    if bool(np.all(np.isfinite(values))):
        return float(np.quantile(values, p))
    s = np.sort(values)
    N = len(s)
    h = (N - 1) * p
    i = int(math.floor(h))
    f = h - i
    si = float(s[i])
    if f == 0 or i + 1 >= N:
        return si
    sj = float(s[i + 1])
    if si == sj or math.isinf(si):
        return si
    if math.isinf(sj):
        return sj
    return si + f * (sj - si)


def interval(reps: np.ndarray, level: float) -> list[float]:
    """Equal-tailed percentile interval with the undefined rule 'against' (sheet 6.4)."""
    q = (1.0 - level) / 2.0
    hq = 1.0 - q
    lo_v = np.where(np.isnan(reps), -np.inf, reps)
    hi_v = np.where(np.isnan(reps), np.inf, reps)
    return [quantile(lo_v, q), quantile(hi_v, hq)]


def stratum_reading(label: str, n_val: int, read_K: int, stratum: str, grows: list[dict], q: str, B: int,
                    cache: dict) -> dict | None:
    """Sheet 4.7 for one (group, stratum, quantity); None when there is no reading."""
    kept = [r for r in grows if r["stratum"] == stratum and is_finite_num(r[q])]
    if not kept:
        return None
    cells = set()
    for r in kept:
        cell = (r["label"], r["namespace"], r["instance_id"], r["draw"], r["n_val"])
        if cell in cells:
            raise Refused(f"one loop per cell: the cell ({r['label']}, {r['namespace']}, {r['instance_id']}, "
                          f"d{r['draw']}, n{r['n_val']}) counts twice in {stratum} ({q}, read K {read_K})")
        cells.add(cell)
    vals = np.asarray([float(r[q]) for r in kept], dtype=np.float64)
    point = float(np.mean(vals))
    parts = seed_parts(stratum, label, n_val, read_K)
    W = multiplicities(parts, [str(r["instance_id"]) for r in kept], B, cache)
    Wf = W.astype(np.float64)
    wsum = Wf.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (Wf @ vals) / wsum
    reps = np.where(wsum > 0, reps, np.nan)
    return {"point": point, "reps": reps, "loops": len(kept),
            "instances": len({str(r["instance_id"]) for r in kept}),
            "namespaces": sorted({str(r["namespace"]) for r in kept}),
            "truncated_reads": sum(1 for r in kept if r["truncated"]),
            "seed_string": seed_string(parts), "B": B}


def summarise(reading: dict | None, with_counts: bool) -> dict | None:
    if reading is None:
        return None
    reps = reading["reps"]
    out = {"point": reading["point"], "ci95": interval(reps, LEVEL_95), "ci90": interval(reps, LEVEL_90),
           "B": reading["B"], "undefined": int(np.isnan(reps).sum())}
    if with_counts:
        out.update({k: reading[k] for k in ("loops", "instances", "namespaces", "truncated_reads", "seed_string")})
    return out


def part_readings(part: str, rows: list[dict], quantities: tuple[str, ...], B: int, cache: dict) -> list[dict]:
    """Every (group, quantity) of the part, groups in ascending (label, n_val, read K) (sheet 4.5)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["label"], r["n_val"], r["read_K"]), []).append(r)
    out = []
    for gkey in sorted(groups, key=lambda g: (str(g[0]), int(g[1]), int(g[2]))):
        label, n_val, read_K = gkey
        grows = groups[gkey]
        for q in quantities:
            two = stratum_reading(label, n_val, read_K, "two_step", grows, q, B, cache)
            one = stratum_reading(label, n_val, read_K, "one_step", grows, q, B, cache)
            diff = None
            if two is not None and one is not None:
                diff = {"point": two["point"] - one["point"], "reps": two["reps"] - one["reps"], "B": B}
            out.append({"part": part, "label": label, "n_val": n_val, "K": read_K, "quantity": q,
                        "two_step": two, "one_step": one, "diff": diff})
    return out


def reading_line(rd: dict) -> dict:
    d = rd["diff"]
    dsum = None
    if d is not None:
        reps = d["reps"]
        dsum = {"point": d["point"], "ci95": interval(reps, LEVEL_95), "ci90": interval(reps, LEVEL_90),
                "B": d["B"], "undefined": int(np.isnan(reps).sum())}
    return {"part": rd["part"], "label": rd["label"], "n_val": rd["n_val"], "K": rd["K"], "quantity": rd["quantity"],
            "two_step": summarise(rd["two_step"], True), "one_step": summarise(rd["one_step"], True),
            "two_step_minus_one_step": dsum}


# --- the tokens (sheet section 5) ----------------------------------------------------------------------------------
def seed_status(B: int) -> tuple[bool, str]:
    reasons = []
    if B != ORIGINAL_B:
        reasons.append(f"B = {B}, not the original's {ORIGINAL_B}")
    if np.__version__ != ORIGINAL_NUMPY:
        reasons.append(f"numpy {np.__version__}, not the original's {ORIGINAL_NUMPY}: its integer stream is not "
                       f"shown identical")
    if reasons:
        return False, "; ".join(reasons)
    return True, (f"the written scheme of sheet section 6 (docs/g3-interface.md section 6.1-6.4): the parts of 6.2, "
                  f"B = {B}, units in the row order of 4.6, numpy {np.__version__} as the original's; exact "
                  f"replicates also need the first-stage comparisons to pass on the fields this unit reads")


def token_values(readings_by_key: dict, part_status: dict, part_inputs: dict, strata_reason: str | None, B: int):
    values, notes, not_computed = {}, {}, {}
    ok, why = seed_status(B)
    for t in TOKENS:
        tid, part = t["id"], t["part"]
        label, n, K, q = t["label"], t["n"], t["K"], t["q"]
        strs = [seed_string(seed_parts(s, label, n, K)) for s in STRATA]
        note = [f"part {part}", f"{'views' if part == 'optimism' else 'replays'} read: "
                                f"{','.join(part_inputs.get(part) or []) or 'none'}",
                f"reading: label {label}, n {n}, read K {K}, quantity {q}", f"original locator: {t['locator']}"]
        if t["cls"] == "B":
            note += [f"seed strings: {strs[0]} ; {strs[1]}", f"B {B}",
                     f"python {platform.python_version()}, numpy {np.__version__}",
                     f"seed scheme reproduced: {'yes' if ok else 'no'} ({why})"]
        reason = None
        rd = None
        if strata_reason is not None:
            reason = f"strata refused: {strata_reason}"
        elif part_status[part]["status"] == "not run":
            reason = f"part {part} not run (none named)"
        elif part_status[part]["status"] == "refused":
            reason = f"part {part} refused: {part_status[part]['reason']}"
        else:
            rd = readings_by_key.get((part, label, n, K, q))
            if rd is None:
                reason = f"no such group ({label}, n {n}, K {K})"
        if rd is not None:
            for s in STRATA:
                r = rd[s]
                note.append(f"{s}: " + ("no reading" if r is None else
                                        f"loops {r['loops']}, instances {r['instances']}, namespaces "
                                        f"{','.join(r['namespaces'])}"))
            if t["field"] == "loops":
                r = rd[t["stratum"]]
                if r is None:
                    reason = f"no reading in {t['stratum']}"
                else:
                    values[tid] = int(r["loops"])
            else:
                missing = [s for s in STRATA if rd[s] is None]
                if missing:
                    reason = f"no reading in {missing[0]}"
                else:
                    d = rd["diff"]
                    if t["field"] == "point":
                        v = d["point"]
                    else:
                        lo, hi = interval(d["reps"], LEVEL_95)
                        v = lo if t["field"] == "lo" else hi
                    if t["field"] in ("lo", "hi") and math.isinf(v):
                        reason = "interval end infinite"
                    elif not math.isfinite(v):
                        reason = "value not finite"
                    else:
                        values[tid] = float(v)
        if reason is not None:
            not_computed[tid] = reason
        notes[tid] = "; ".join(note)
    return values, notes, not_computed, ok, why


# --- main -----------------------------------------------------------------------------------------------------------
def parse_names(s: str) -> list[str] | None:
    """A comma list; 'none' skips the part; a name named twice counts once, at its first place (sheet 3.6)."""
    if s.strip().lower() == "none":
        return None
    out: list[str] = []
    for x in s.split(","):
        x = x.strip()
        if x and x not in out:
            out.append(x)
    return out


def parse_pairs(items: list[str] | None, opt: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{opt} takes NAME=PATH, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.climb", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops-out", default=None, help="the loop reader's --out (default: 'loops' beside --out)")
    ap.add_argument("--replay-out", default=None, help="the replay program's --out (default: 'replay' beside --out)")
    ap.add_argument("--loops-views", default=",".join(DEFAULT_VIEWS))
    ap.add_argument("--replays", default=",".join(DEFAULT_REPLAYS))
    ap.add_argument("--admission", default=None)
    ap.add_argument("--instances-dir", default=None)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--loops-file", action="append", default=None, metavar="VIEW=PATH",
                    help="main session only: read view VIEW from PATH (no first-stage meta check)")
    ap.add_argument("--replay-dir", action="append", default=None, metavar="NAME=PATH",
                    help="main session only: read replay NAME from the folder PATH")
    ap.add_argument("--assume-namespace", default=None, metavar="NS",
                    help="main session only: the namespace of a replay folder without replay_summary.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.loops_file_map = parse_pairs(args.loops_file, "--loops-file")
    args.replay_dir_map = parse_pairs(args.replay_dir, "--replay-dir")
    out = resolve_arg(args.out)
    existing = [n for n in OUTPUT_NAMES if (out / n).exists()]
    if existing:
        print(f"refused: {show(out)} already holds {', '.join(existing)}", file=sys.stderr)
        return 2
    if args.B < 2:
        print("refused: --B below 2", file=sys.stderr)
        return 2
    started = utc_now()
    t0_cpu, t0_wall = time.process_time(), time.time()
    admission = resolve_arg(args.admission) if args.admission else REPO_ROOT / ADMISSION_DEFAULT
    instances_dir = resolve_arg(args.instances_dir) if args.instances_dir else REPO_ROOT / INSTANCES_DEFAULT
    inputs = Inputs()
    refusals: list[str] = []

    # the strata
    strata, strata_reason = None, None
    try:
        strata = load_strata(admission, instances_dir, inputs)
    except StrataRefused as e:
        strata_reason = str(e)
        refusals.append(f"strata: {e}")
        print(f"refused: strata: {e}", file=sys.stderr)

    # the two parts
    names = {"optimism": parse_names(args.loops_views), "decomposition": parse_names(args.replays)}
    part_status: dict[str, dict] = {}
    part_info: dict[str, dict] = {}
    all_readings: list[dict] = []
    cache: dict = {}
    for part, fn, quantities in (("optimism", optimism_part, OPT_QUANTITIES),
                                 ("decomposition", decomposition_part, DEC_QUANTITIES)):
        info: dict = {}
        part_info[part] = info
        if names[part] is None:
            part_status[part] = {"status": "not run", "reason": "none named"}
            continue
        if strata_reason is not None:
            part_status[part] = {"status": "not run", "reason": "strata refused"}
            continue
        try:
            rows = fn(names[part], args, strata, inputs, info)
            rds = part_readings(part, rows, quantities, args.B, cache)
            info["groups"] = len({(r["label"], r["n_val"], r["K"]) for r in rds})
            info["readings"] = sum(1 for r in rds for s in STRATA if r[s] is not None)
            info["differences"] = sum(1 for r in rds if r["diff"] is not None)
            all_readings.extend(rds)
            part_status[part] = {"status": "ran"}
        except Refused as e:
            part_status[part] = {"status": "refused", "reason": str(e)}
            refusals.append(f"{part}: {e}")
            print(f"refused: {part}: {e}", file=sys.stderr)

    readings_by_key = {(r["part"], r["label"], r["n_val"], r["K"], r["quantity"]): r for r in all_readings}
    part_inputs = {p: names[p] for p in names}
    values, notes, not_computed, ok, why = token_values(readings_by_key, part_status, part_inputs, strata_reason,
                                                       args.B)

    # outputs
    out.mkdir(parents=True, exist_ok=True)
    vobj = {"unit": UNIT, "values": values, "notes": notes, "not_computed": not_computed,
            "seed_scheme": "reproduced" if ok else "own", "se": {}}
    vtext = json.dumps(clean(vobj), indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    outputs = {"values.json": write_bytes(out / "values.json", vtext.encode("utf-8"))}
    rtext = "".join(json.dumps(clean(reading_line(r)), ensure_ascii=True, allow_nan=False) + "\n"
                    for r in all_readings)
    outputs["readings.jsonl"] = write_bytes(out / "readings.jsonl", rtext.encode("utf-8"))

    prereg = REPO_ROOT / "PREREG.md"
    token_seed_strings = {}
    for n in (200, 2000, 20000):
        token_seed_strings[f"C80 n{n}"] = [seed_string(seed_parts(s, OPT_LABEL, n, READ_K)) for s in STRATA]
    token_seed_strings["C92"] = [seed_string(seed_parts(s, DEC_LABEL, 200, READ_K)) for s in STRATA]
    original_inputs = {
        "views": {v: {"original": p, "sha256": s,
                      "read_in_place": next((e for e in part_info.get("optimism", {}).get("view_files", [])
                                             if e["view"] == v), None)}
                  for v, (p, s) in ORIGINAL_VIEW_PINS.items()},
        "replays": {r: {"replay_loops.jsonl": {"original": f"{ORIGINAL_REPLAY_ROOT}/{r}/replay_loops.jsonl",
                                               "sha256": a},
                        "replay.json": {"original": f"{ORIGINAL_REPLAY_ROOT}/{r}/replay.json", "sha256": b},
                        "read_in_place": next((e for e in part_info.get("decomposition", {}).get("replay_files", [])
                                               if e["replay"] == r), None)}
                    for r, (a, b) in ORIGINAL_REPLAY_PINS.items()},
        "admission": {"path": ADMISSION_DEFAULT, "sha256": ADMISSION_PIN},
        "note": "the original's inputs are not opened by default; only --loops-file and --replay-dir files are "
                "compared with them (sheet 3.5, open point 5)",
    }
    meta = {
        "unit": UNIT,
        "sheet": SHEET,
        "sheet_sha256": sha256_bytes((REPO_ROOT / SHEET).read_bytes()) if (REPO_ROOT / SHEET).exists() else None,
        "git": git_state(),
        "command": [sys.executable.replace(str(Path.home()), "~"), "-m", "analysis.rederive.climb",
                    *(sys.argv[1:] if argv is None else argv)],
        "started_utc": started,
        "ended_utc": None,
        "cpu_seconds": None,
        "wall_seconds": None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "prereg_sha256": sha256_bytes(prereg.read_bytes()) if prereg.exists() else None,
        "options": {"out": show(out), "loops_out": part_info.get("optimism", {}).get("loops_out"),
                    "replay_out": part_info.get("decomposition", {}).get("replay_out"),
                    "loops_views": names["optimism"], "replays": names["decomposition"],
                    "admission": show(admission), "instances_dir": show(instances_dir), "B": args.B,
                    "loops_file": args.loops_file_map, "replay_dir": args.replay_dir_map,
                    "assume_namespace": args.assume_namespace},
        "strata": (None if strata is None else
                   {"two_step": strata["two_step"], "one_step": strata["one_step"],
                    "admission_pin_check": strata["admission_pin_check"],
                    "card_cross_check": strata["card_cross_check"],
                    "prereg_table_check": strata["prereg_table_check"], "sizes_check": strata["sizes_check"]}),
        "strata_refused": strata_reason,
        "parts": {p: {**part_status[p], **part_info[p]} for p in ("optimism", "decomposition")},
        "first_stage_commits": {
            "loops": part_info.get("optimism", {}).get("first_stage_meta", {}).get("git_commit"),
            "replay": part_info.get("decomposition", {}).get("first_stage_meta", {}).get("git_commit")},
        "original_inputs": original_inputs,
        "original_record": ORIGINAL_RECORD,
        "bootstrap": {"B": args.B, "base_seed": BASE_SEED, "seed_parts_rule": SEED_PARTS_RULE,
                      "unit": "the loop (a kept row of the reading); cluster: instance_id as text, in order of first "
                              "appearance among the units",
                      "levels": {"tokens": LEVEL_95, "diagnostics": LEVEL_90},
                      "undefined_rule": "against",
                      "token_seed_strings": token_seed_strings,
                      "seed_scheme_reproduced": "yes" if ok else "no", "seed_scheme_reason": why},
        "tokens": {"computed": len(values), "not_computed": len(not_computed), "total": len(TOKENS)},
        "refusals": refusals,
        "driver_choices": [
            "a missing loop reader meta.json makes every view 'unlisted' (read); a replay not marked complete in "
            "the replay program's meta.json (or with that meta.json missing) refuses the decomposition part",
            "a first-stage output is matched to its listed sha256 by path (relative to the first-stage folder, the "
            "working folder or the repository root, or absolute), then by the loop reader's views_written, then by "
            "name when exactly one listed output has that name",
            "--replay-dir folders, like --loops-file views, are not checked against the first-stage meta.json "
            "(neither completeness nor sha256); their replay_loops.jsonl is compared with the original's pin",
            "a view or replay line whose draw, n_val or read K is not an integer refuses its part",
            "E1_SU/E2_SU cross-check: the tolerance is 1e-12 x max(1, |the loop reader's value|); a null on one "
            "side only counts as a disagreement",
            "the point is numpy's mean; a replicate is (W @ q) / W.sum(axis=1) in float64; a quantile with every "
            "replicate finite is numpy.quantile's default method, else the rule of sheet 6.4",
            "when both strata lack a reading, the reason names two_step",
            "a missing instance card refuses the strata (the cross-check cannot be made)",
        ],
        "inputs": inputs.files,
        "outputs": outputs,
    }
    meta["ended_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    meta["wall_seconds"] = time.time() - t0_wall
    mtext = json.dumps(clean(meta), indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    msha = write_bytes(out / "meta.json", mtext.encode("utf-8"))

    # console: counts, paths and sha256s only
    if strata is not None:
        print(f"strata: two_step {len(strata['two_step'])} ids, one_step {len(strata['one_step'])} ids; cards "
              f"cross-check {strata['prereg_table_check']}")
    for p in ("optimism", "decomposition"):
        st, inf = part_status[p], part_info[p]
        if st["status"] == "ran":
            print(f"{p}: ran; inputs {len(names[p])}, lines {inf.get('input_lines')}, kept {inf.get('kept_lines')}, "
                  f"left out {sum(inf.get('left_out', {}).values())}, rows {inf.get('rows')}, groups "
                  f"{inf.get('groups')}, stratum readings {inf.get('readings')}, differences {inf.get('differences')}")
        else:
            print(f"{p}: {st['status']}")
    print(f"tokens computed {len(values)}, not computed {len(not_computed)} (of {len(TOKENS)})")
    for name, sha in outputs.items():
        print(f"{show(out / name)} {sha}")
    print(f"{show(out / 'meta.json')} {msha}")
    return 2 if refusals else 0


if __name__ == "__main__":
    sys.exit(main())
