"""Independent re-derivation, group `occam-projection` (sheet: docs/rederive/occam-projection.md).

For each subsample edit of the luna F1 grid that has a B = 32 projection (the reproduction the Occam decide step chose),
d = T(child) - T(projection) in nats of exact log-loss on the label rows (positive when the projection is better).
Per n: the mean of d over the scored edits, its 95% two-stage percentile bootstrap interval (instances, then loops; B11)
and the number of scored edits. B = 0, 16 and 64 are exploratory readings written to detail.json only.

Written blind from the sheet. Run as

    uv run python -m analysis.rederive.occam_projection --out DIR --edits EDITS_DIR [options]

Single-threaded; prints only file counts, pin counts, output paths and sha256s. A refusal prints one stderr line
`refused: <reason>`, exits with code 2 and writes nothing.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
import time
import zlib
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "occam-projection"

# --- settings from the sheet ------------------------------------------------------------------------------------
TOKEN_NS = (200, 2000, 20000)
B_MAIN = 32
ALLOWED_ALSO_B = (0, 16, 64)
N_REPLICATES = 2000
BASE_SEED = 20261016
SEED_PREFIX = ("inference", "occam-projection")
QUANTILES = (0.025, 0.975)
INPUT_RUN = "m2-f1-grid"
EDITS_TABLE = "scm"
LOOP_SAMPLE_SEED = "bottomless-gates-loop-sample-v1"
OCCAM_SUBSAMPLE_SEED = "bottomless-occam-subsample-v1"
SUBSAMPLE_PROBABILITY = 0.0826
DESIGN_CONFIG_SHA256 = "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353"
LOOP_LIST_SHA256 = "cd1c55f8d4775f6823132af7b5627309560b63415bfcdb3ea9a845d55580b4b4"
FROZEN_PREREG_SHA256 = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
COPY_DECISIONS = "m2-occam/decisions.jsonl"
COPY_RESULTS = "m2-occam/results.jsonl"
COPY_PINS = {
    COPY_DECISIONS: "10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd",
    COPY_RESULTS: "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb",
}
OTHER_COPY_PINS = {  # docs/rederive/edits.md section 3.2; checked if present, never read for a value
    "m2-judge/results.jsonl": "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2",
    "m2-fresh-seed/results.jsonl": "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66",
    "m2-train-cv/results.jsonl": "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c",
}
RUN_META_SHA256 = "8b86a6eef7a0f3113aad349af546c15c989f2250043aedb28832a3d878828592"
RUN_UNITS_SHA256 = "7f132be0df68bdd19519d35c4105ff974268fab83edc8983b2cbf065333bb8cc"
P3_MAIN_GATES = ("fresh_agent_recovery", "occam_B32")
RESULTS_COMPARED = ("gate", "loop_id", "a", "score", "accept")

LABELS = {
    32: "the projection (the Occam gate's, ranked gate 10), exploratory (PREREG section 7.3)",
    0: "fresh-agent recovery's projection (the reproducer gets no description); exploratory, never pooled with "
       "another B",
    16: "the projection at B = 16; exploratory, never pooled with another B",
    64: "the projection at B = 64; exploratory, never pooled with another B",
}
ROLE = "descriptive (no test; not in Holm or BH)"
UNIT_TEXT = ("T(child) − T(projection) in nats of exact log-loss on the label rows; positive when the projection "
             "is better")


class Refused(Exception):
    """A check failed: print one line, exit 2, write nothing."""


# --- small helpers ------------------------------------------------------------------------------------------------
def gate_name(B: int) -> str:
    return "fresh_agent_recovery" if B == 0 else f"occam_B{B}"


def seed_parts(n: int, B: int) -> tuple[str, ...]:
    return SEED_PREFIX + (f"n{n}", f"B{B}")


def seed_string(parts: tuple[str, ...]) -> str:
    return "/".join([str(BASE_SEED)] + [str(p) for p in parts])


def make_rng(parts: tuple[str, ...]) -> np.random.Generator:
    entropy = [BASE_SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def norm_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def dump_json(obj) -> bytes:
    return (json.dumps(obj, indent=1, allow_nan=False, ensure_ascii=True) + "\n").encode("utf-8")


# --- file reading with sha256 and pins ----------------------------------------------------------------------------
class Inputs:
    """Reads every input file as bytes, records its sha256 once, and checks it against the --pins pins."""

    def __init__(self, roots: dict[str, Path], pins: dict[str, list[str]], pins_active: bool):
        self.roots = roots
        self.pins = pins
        self.pins_active = pins_active
        self.records: dict[str, dict] = {}
        self.order: list[str] = []
        self.pins_checked = 0
        self.pins_matched = 0

    def display(self, path: Path) -> tuple[str, str]:
        p = Path(os.path.abspath(str(path)))
        try:
            return p.relative_to(REPO_ROOT).as_posix(), "repo"
        except ValueError:
            pass
        for name, root in self.roots.items():
            try:
                return p.relative_to(Path(os.path.abspath(str(root)))).as_posix(), name
            except ValueError:
                continue
        return p.as_posix(), "absolute"

    def read(self, path: Path, what: str) -> bytes:
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            raise Refused(f"cannot read {what} ({type(e).__name__}): {self.display(path)[0]}") from None
        sha = hashlib.sha256(data).hexdigest()
        key = norm_key(path)
        rec = self.records.get(key)
        if rec is not None:
            if rec["sha256"] != sha:
                raise Refused(f"{what} changed during the run: {rec['path']}")
            return data
        disp, root = self.display(path)
        self.records[key] = {"path": disp, "root": root, "sha256": sha}
        self.order.append(key)
        if self.pins_active and key in self.pins:
            self.pins_checked += 1
            if any(p != sha for p in self.pins[key]):
                raise Refused(f"{what} does not have its pinned sha256: {disp}")
            self.pins_matched += 1
        return data

    def sha(self, path: Path) -> str | None:
        rec = self.records.get(norm_key(path))
        return rec["sha256"] if rec else None

    def jsonl_bytes(self) -> bytes:
        return b"".join((json.dumps(self.records[k], sort_keys=True) + "\n").encode("utf-8") for k in self.order)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_json(data: bytes, what: str):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{what} is not valid JSON") from None


def parse_jsonl(data: bytes, what: str) -> list[dict]:
    """Committed lines only (a torn tail after the last newline is skipped), as harness.records.read_jsonl."""
    out = []
    end = data.rfind(b"\n") + 1
    for i, line in enumerate(data[:end].split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused(f"{what}: line {i + 1} does not parse") from None
        if not isinstance(rec, dict):
            raise Refused(f"{what}: line {i + 1} is not a JSON object")
        out.append(rec)
    return out


def npz_array(data: bytes, key: str, what: str) -> np.ndarray:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if key not in z.files:
                raise Refused(f"{what} has no array {key}")
            return np.asarray(z[key])
    except Refused:
        raise
    except Exception as e:  # noqa: BLE001 - any unreadable archive is a refusal
        raise Refused(f"{what} is not a readable npz ({type(e).__name__})") from None


def mean_first(arr: np.ndarray, count: int, what: str) -> float:
    a = np.asarray(arr).reshape(-1)
    if a.shape[0] < count:
        raise Refused(f"{what} has fewer values than the rows it is averaged over")
    v = float(np.mean(a[:count].astype(np.float64)))
    if not math.isfinite(v):
        raise Refused(f"{what} gives a non-finite mean")
    return v


# --- pins -----------------------------------------------------------------------------------------------------------
def load_pins(paths: list[Path], inputs: Inputs, raw_root: Path, occam_dir: Path,
              copies_root: Path) -> tuple[dict, dict]:
    pins: dict[str, list[str]] = {}
    info = {"files": [], "entries": 0, "ignored_entries": 0}

    def target(p: str) -> Path:
        p = p.replace("\\", "/")
        for prefix, root in (("results/raw/loops/", raw_root), ("results/raw/gates/m2-occam/", occam_dir),
                             ("results/raw/gates-eval/m2-eval-scm/inputs/", copies_root)):
            if p.startswith(prefix):
                return Path(root) / p[len(prefix):]
        return REPO_ROOT / p

    def add(path, sha):
        if not isinstance(path, str) or not isinstance(sha, str) or path.startswith("<"):
            info["ignored_entries"] += 1
            return
        pins.setdefault(norm_key(target(path)), []).append(sha.lower())
        info["entries"] += 1

    for pf in paths:
        obj = parse_json(inputs.read(pf, "pins file"), "pins file")
        if not isinstance(obj, dict):
            raise Refused("a pins file is not a JSON object")
        info["files"].append({"path": inputs.display(pf)[0], "sha256": inputs.sha(pf)})
        for key in ("inputs", "loop_files"):
            lst = obj.get(key)
            if lst is None:
                continue
            if isinstance(lst, list):
                for e in lst:
                    if isinstance(e, dict):
                        add(e.get("path"), e.get("sha256"))
                    else:
                        info["ignored_entries"] += 1
            elif isinstance(lst, dict) and isinstance(lst.get("loops"), list):  # edits.md shape (b), tolerated
                for lp in lst["loops"]:
                    if not isinstance(lp, dict) or not isinstance(lp.get("files"), dict) \
                            or not isinstance(lp.get("path"), str):
                        info["ignored_entries"] += 1
                        continue
                    for name, sha in lp["files"].items():
                        add(lp["path"].rstrip("/") + "/" + name, sha)
            else:
                raise Refused(f"a pins file's {key} is neither a list nor the loops form")
    return pins, info


# --- the two-stage bootstrap (P7; docs/g3-interface.md section 6.2) ------------------------------------------------
def two_stage_multiplicities(labels: list[str], B: int, rng: np.random.Generator) -> np.ndarray:
    U = len(labels)
    W = np.zeros((B, U), dtype=np.int64)
    if U == 0:
        return W
    groups: list[list[int]] = []
    where: dict[str, int] = {}
    for i, lab in enumerate(labels):
        if lab not in where:
            where[lab] = len(groups)
            groups.append([])
        groups[where[lab]].append(i)
    garr = [np.asarray(g, dtype=np.int64) for g in groups]
    I = len(garr)
    for b in range(B):
        drawn = rng.integers(0, I, I) if I > 1 else (0,)
        row = W[b]
        for gi in drawn:
            g = garr[int(gi)]
            s = g.shape[0]
            pos = rng.integers(0, s, s)
            np.add.at(row, g[pos], 1)
    return W


def bootstrap_interval(labels: list[str], S: np.ndarray, C: np.ndarray, parts: tuple[str, ...]) -> dict:
    rng = make_rng(parts)
    W = two_stage_multiplicities(labels, N_REPLICATES, rng).astype(np.float64)
    num = W @ S
    den = W @ C.astype(np.float64)
    defined = den > 0
    stats = num[defined] / den[defined]
    dropped = int(N_REPLICATES - int(defined.sum()))
    if stats.shape[0] == 0:
        lo = hi = None
    else:
        q = np.quantile(stats, list(QUANTILES))
        lo, hi = float(q[0]), float(q[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise Refused("a bootstrap interval end is not finite")
    return {"ci95": [lo, hi], "replicates": N_REPLICATES, "defined": int(defined.sum()), "dropped": dropped,
            "seed_string": seed_string(parts)}


# --- git ------------------------------------------------------------------------------------------------------------
def git_state() -> dict:
    def run(*args) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
                               check=False)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    head = run("rev-parse", "HEAD")
    tracked = run("status", "--porcelain", "--untracked-files=no")
    mod_rel = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    mod_status = run("status", "--porcelain", "--", mod_rel)
    return {"commit": head.strip() if head else None,
            "dirty": (bool(tracked.strip()) if tracked is not None else None),
            "dirty_note": "tracked files only; the module's own status is module_git_status",
            "module": mod_rel, "module_sha256": sha256_file(Path(__file__)),
            "module_git_status": (mod_status.strip() if mod_status is not None else None)}


# --- the program ----------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="analysis.rederive.occam_projection", description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--edits", required=True, type=Path, help="the edits program's --out folder")
    p.add_argument("--raw-root", type=Path, default=Path("results/raw/loops"))
    p.add_argument("--copies-root", type=Path, default=Path("results/raw/gates-eval/m2-eval-scm/inputs"))
    p.add_argument("--occam-run-dir", type=Path, default=Path("results/raw/gates/m2-occam"))
    p.add_argument("--design-config", type=Path, default=Path("harness/configs/m2-f1-grid.json"))
    p.add_argument("--pins", type=Path, action="append", default=[])
    p.add_argument("--also-B", default="0,16,64")
    p.add_argument("--try-table", default=None)
    p.add_argument("--decisions", type=Path, default=None)
    p.add_argument("--results", type=Path, default=None)
    return p


def parse_also_b(text: str) -> list[int]:
    out: list[int] = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            b = int(part)
        except ValueError:
            raise Refused("--also-B takes a comma-separated list of 0, 16 and 64") from None
        if b not in ALLOWED_ALSO_B:
            raise Refused("--also-B takes a comma-separated list of 0, 16 and 64")
        if b not in out:
            out.append(b)
    return out


def run(argv: list[str]) -> dict:
    t_start, cpu_start = utc_now(), time.process_time()
    args = build_parser().parse_args(argv)
    try_mode = args.try_table is not None
    if try_mode and (args.decisions is None or args.results is None):
        raise Refused("try mode needs --try-table, --decisions and --results together")
    if not try_mode and (args.decisions is not None or args.results is not None):
        raise Refused("--decisions and --results are try-mode options (with --try-table)")
    also_b = parse_also_b(args.also_B)
    out_dir: Path = args.out
    if (out_dir / "values.json").exists():
        raise Refused("the --out folder already holds a values.json; use a new folder")

    raw_root, copies_root, occam_dir = args.raw_root, args.copies_root, args.occam_run_dir
    table_id = args.try_table if try_mode else EDITS_TABLE
    table_dir = args.edits / table_id
    roots = {"raw-root": raw_root, "copies-root": copies_root, "occam-run-dir": occam_dir, "edits": args.edits}
    inputs = Inputs(roots, {}, pins_active=not try_mode)
    skipped: list[str] = []
    checks: dict[str, str] = {}

    if try_mode:
        skipped += ["sha256 pins (--pins and the sheet's fixed pins)", "the run folder meta.json session check",
                    "the design-config check", "the sample.json check", "the run = m2-f1-grid check",
                    "the edits table.json settings checks (seed strings, probability, Occam results-file pin)",
                    "the loop-list sha256 comparison", "the other three copies' sha256 checks"]
        pins_info = {"files": [], "entries": 0, "ignored_entries": 0, "skipped": "try mode"}
    else:
        pins, pins_info = load_pins(args.pins, inputs, raw_root, occam_dir, copies_root)
        inputs.pins = pins

    # ---- 3.1: the edits program's output ----------------------------------------------------------------------
    edits_rows = parse_jsonl(inputs.read(table_dir / "edits.jsonl", "edits.jsonl"), "edits.jsonl")
    loop_rows = parse_jsonl(inputs.read(table_dir / "loops.jsonl", "loops.jsonl"), "loops.jsonl")
    table_json = parse_json(inputs.read(table_dir / "table.json", "table.json"), "table.json")
    if not isinstance(table_json, dict):
        raise Refused("table.json is not a JSON object")
    sample_json = None
    if not try_mode:
        sample_json = parse_json(inputs.read(table_dir / "sample.json", "sample.json"), "sample.json")
        if not isinstance(sample_json, dict) or not isinstance(sample_json.get("loops"), list):
            raise Refused("sample.json has no loops list")
    edits_files = {name: inputs.sha(table_dir / name) for name in
                   ("edits.jsonl", "loops.jsonl", "table.json", "sample.json") if inputs.sha(table_dir / name)}

    settings = table_json.get("settings") if isinstance(table_json.get("settings"), dict) else {}
    if not try_mode:
        seeds = settings.get("seed_strings")
        if not isinstance(seeds, dict):
            raise Refused("table.json settings carry no seed strings")

        def pick(exact: str, parts: tuple[str, ...]):
            if exact in seeds:
                return seeds[exact]
            found = [v for k, v in seeds.items() if any(p in k for p in parts)]
            return found[0] if len(found) == 1 else None
        loop_seed = pick("loop_sample", ("loop",))
        occ_seed = pick("occam_subsample", ("occam",))
        if loop_seed != LOOP_SAMPLE_SEED:
            raise Refused("the edits table's loop-sample seed string is not the SCM grid's")
        if occ_seed != OCCAM_SUBSAMPLE_SEED:
            raise Refused("the edits table's Occam subsample seed string is not the approved one")
        if settings.get("subsample_probability") != SUBSAMPLE_PROBABILITY:
            raise Refused("the edits table's subsample probability is not 0.0826")
        if sample_json.get("seed") not in (None, LOOP_SAMPLE_SEED):
            raise Refused("sample.json's seed string is not the SCM grid's")
        checks["edits_settings"] = "pass"

    # ---- 3.5: design config (frame check) ------------------------------------------------------------------------
    design_loop_ids: set[str] | None = None
    design_sha = None
    if not try_mode:
        design_sha = hashlib.sha256(inputs.read(args.design_config, "design config")).hexdigest()
        if design_sha != DESIGN_CONFIG_SHA256:
            raise Refused("the design config does not have its pinned sha256")
        dc = settings.get("design_config")
        if not isinstance(dc, dict) or dc.get("sha256") != DESIGN_CONFIG_SHA256:
            raise Refused("the edits table's design config sha256 is not the pinned one")
        from harness.config import load_config  # imported only when needed (no gates/ import)
        try:
            cfg = load_config(args.design_config)
        except Exception as e:  # noqa: BLE001
            raise Refused(f"the design config does not load ({type(e).__name__})") from None
        design_loop_ids = {s.loop_id for s in cfg.loops}
        checks["design_config"] = "pass"

    # ---- P1 and P2: the subsample edits and the frame ------------------------------------------------------------
    if try_mode:
        frame_rows = list(loop_rows)
        sub_rows = list(edits_rows)
    else:
        frame_rows = [r for r in loop_rows if r.get("in_loop_sample") is True]
        sub_rows = [r for r in edits_rows if r.get("in_loop_sample") is True and r.get("in_occam_subsample") is True]
        for r in edits_rows:
            if r.get("run") != INPUT_RUN:
                raise Refused("an edits-table row's run is not m2-f1-grid")
    frame: dict[str, dict] = {}
    for r in frame_rows:
        lid = r.get("loop_id")
        if not isinstance(lid, str):
            raise Refused("a frame loop has no loop_id")
        if lid in frame:
            raise Refused("a loop id appears twice in the frame")
        if r.get("done") is not True:
            raise Refused("a frame loop is not done")
        if not try_mode:
            if r.get("run") != INPUT_RUN:
                raise Refused("a frame loop's run is not m2-f1-grid (no replacements are approved)")
            if lid not in design_loop_ids:
                raise Refused("a frame loop is not a loop of the design config")
        if not isinstance(r.get("instance_id"), str) or not isinstance(r.get("namespace"), str) \
                or not is_int(r.get("draw")) or not is_int(r.get("n")):
            raise Refused("a frame loop lacks its design fields")
        frame[lid] = r

    sample_done: list[str] = []
    if not try_mode:
        for lid in sample_json["loops"]:
            if not isinstance(lid, str):
                raise Refused("sample.json's loops list holds a non-string")
            lj_path = raw_root / INPUT_RUN / "loops" / lid / "loop.json"
            done = False
            if lj_path.exists():
                lj = parse_json(inputs.read(lj_path, "loop.json"), "loop.json")
                done = isinstance(lj, dict) and lj.get("done") is True
            if done:
                sample_done.append(lid)
        if set(sample_done) != set(frame) or len(sample_done) != len(set(sample_done)):
            raise Refused("the frame is not the set of done loops of the loop sample")
        checks["frame_vs_sample"] = "pass"

    sub: dict[tuple[str, int], dict] = {}
    for r in sub_rows:
        key = (r.get("loop_id"), r.get("a"))
        if not isinstance(key[0], str) or not is_int(key[1]):
            raise Refused("a subsample edit lacks its loop_id or a")
        if key in sub:
            raise Refused("an edit appears twice in the edits table")
        if key[0] not in frame:
            raise Refused("a subsample edit's loop is not in the frame")
        sub[key] = r
    edit_loop_n_mismatch = sum(1 for (lid, _a), r in sub.items() if r.get("n") != frame[lid]["n"])
    edit_not_in_loop_list = sum(1 for (lid, a), r in sub.items()
                                if isinstance(frame[lid].get("edits"), list) and a not in frame[lid]["edits"])
    checks["frame"] = "pass"

    # loop-list sha256 (P2; recorded, not refused)
    if try_mode:
        loop_list = {"status": "skipped (try)"}
    else:
        got = table_json.get("loop_states_sha256")
        loop_list = {"status": "matched" if got == LOOP_LIST_SHA256 else "mismatched",
                     "edits_loop_states_sha256": got, "runlist_loop_list_sha256": LOOP_LIST_SHA256}

    # the Occam results file the edits table read must have its pin (3.1)
    if not try_mode:
        occ = [f for f in settings.get("stored_files") or []
               if isinstance(f, dict) and str(f.get("path", "")).replace("\\", "/").endswith(COPY_RESULTS)]
        if len(occ) != 1:
            raise Refused("the edits table does not list exactly one Occam results file")
        if occ[0].get("sha256") != COPY_PINS[COPY_RESULTS]:
            raise Refused("the edits table's Occam results file does not have its pinned sha256 (not read?)")
        checks["edits_occam_results_pin"] = "pass"

    # ---- P3: the decide output and its checks ----------------------------------------------------------------------
    dec_path = args.decisions if try_mode else copies_root / COPY_DECISIONS
    res_path = args.results if try_mode else copies_root / COPY_RESULTS
    dec_bytes = inputs.read(dec_path, "the decisions copy")
    res_bytes = inputs.read(res_path, "the results copy")
    if not try_mode:
        if inputs.sha(dec_path) != COPY_PINS[COPY_DECISIONS] or inputs.sha(res_path) != COPY_PINS[COPY_RESULTS]:
            raise Refused("a copy of the Occam decide output does not have its pinned sha256")
        checks["P3.1_copies_pinned"] = "pass"
    else:
        checks["P3.1_copies_pinned"] = "skipped (try)"
    dec_rows = parse_jsonl(dec_bytes, "the decisions copy")
    res_rows = parse_jsonl(res_bytes, "the results copy")

    def norm_v(v):
        return ("nan",) if isinstance(v, float) and math.isnan(v) else v

    def ms(rows, what):
        c = Counter()
        for r in rows:
            if any(k not in r for k in RESULTS_COMPARED):
                raise Refused(f"a row of {what} lacks one of gate, loop_id, a, score, accept")
            c[tuple(norm_v(r[k]) for k in RESULTS_COMPARED)] += 1
        return c
    if ms(dec_rows, "the decisions copy") != ms(res_rows, "the results copy"):
        raise Refused("the decisions and results copies are not one decide's output")
    checks["P3.2_one_decide"] = "pass"

    run_meta_path = occam_dir / "meta.json"
    units_path = occam_dir / "units.jsonl"
    run_dec_path = occam_dir / "decisions.jsonl"
    run_meta = parse_json(inputs.read(run_meta_path, "the Occam run's meta.json"), "the Occam run's meta.json")
    units_bytes = inputs.read(units_path, "the Occam run's units.jsonl")
    if not try_mode and (inputs.sha(run_meta_path) != RUN_META_SHA256
                         or inputs.sha(units_path) != RUN_UNITS_SHA256):
        raise Refused("the Occam run folder's meta.json or units.jsonl does not have its pinned sha256")
    if not isinstance(run_meta, dict) or run_meta.get("gate") != "occam":
        raise Refused("the Occam run folder's meta.json is not an occam run's")
    if not try_mode:
        sessions = run_meta.get("sessions")
        if not isinstance(sessions, list) or not sessions or any(
                not isinstance(s, dict) or s.get("prereg_sha256") != FROZEN_PREREG_SHA256 for s in sessions):
            raise Refused("an Occam run session did not run under the frozen PREREG export")
        checks["P3.3_run_folder"] = "pass"
    else:
        checks["P3.3_run_folder"] = "gate check passed; pins and session check skipped (try)"
    run_dec_bytes = inputs.read(run_dec_path, "the Occam run's decisions.jsonl")
    if inputs.sha(run_dec_path) == inputs.sha(dec_path):
        checks["P3.4_run_decisions"] = "pass (sha256 equal to the copy)"
    else:
        run_dec_rows = parse_jsonl(run_dec_bytes, "the Occam run's decisions.jsonl")

        def main_rows(rows):
            return sorted(json.dumps(r, sort_keys=True) for r in rows if r.get("gate") in P3_MAIN_GATES)
        if main_rows(run_dec_rows) != main_rows(dec_rows):
            raise Refused("the Occam run folder's decisions.jsonl differs from the copy in a B = 0 or B = 32 row")
        checks["P3.4_run_decisions"] = "pass (B = 0 and B = 32 rows equal to the copy's; other rows differ)"

    other_copies = {}
    if not try_mode:
        for rel, pin in OTHER_COPY_PINS.items():
            p = copies_root / rel
            if p.exists():
                sha = hashlib.sha256(inputs.read(p, "a copy")).hexdigest()
                other_copies[rel] = {"sha256": sha, "pinned": pin, "matched": sha == pin}
            else:
                other_copies[rel] = {"present": False}

    units: dict[str, dict] = {}
    for rec in parse_jsonl(units_bytes, "the Occam run's units.jsonl"):
        uid = rec.get("unit")
        if isinstance(uid, str) and uid not in units:  # the first line wins
            units[uid] = rec

    # ---- child records (3.2) -------------------------------------------------------------------------------------
    proposals_cache: dict[tuple[str, str], dict[int, list[dict]]] = {}
    child_cache: dict[tuple[str, str, int], tuple[float, int]] = {}

    def child_T(source_run: str, loop_id: str, a: int) -> tuple[float, int]:
        key = (source_run, loop_id, a)
        if key in child_cache:
            return child_cache[key]
        loop_dir = raw_root / source_run / "loops" / loop_id
        if (source_run, loop_id) not in proposals_cache:
            recs = parse_jsonl(inputs.read(loop_dir / "proposals.jsonl", "proposals.jsonl"), "proposals.jsonl")
            by_a: dict[int, list[dict]] = {}
            for r in recs:
                if r.get("loop_id") != loop_id:
                    raise Refused("a proposals.jsonl record's loop_id differs from its folder")
                by_a.setdefault(r.get("a"), []).append(r)
            proposals_cache[(source_run, loop_id)] = by_a
        cands = proposals_cache[(source_run, loop_id)].get(a, [])
        if not cands:
            raise Refused("a scored edit has no child record")
        used = [(r.get("label_status"), r.get("label_rows"), r.get("arrays_path")) for r in cands]
        if len(set(map(repr, used))) != 1:
            raise Refused("a scored edit's child record appears twice with different fields")
        status, L, ap = used[0]
        if status != "resolved" or not is_int(L) or L < 1:
            raise Refused("a scored edit's child label is not resolved on at least one row")
        if not isinstance(ap, str):
            raise Refused("a scored edit's child record has no arrays_path")
        data = inputs.read(loop_dir / ap, "a child's arrays.npz")
        t = mean_first(npz_array(data, "t_ll", "a child's arrays.npz"), L, "a child's t_ll")
        child_cache[key] = (t, L)
        return child_cache[key]

    def unit_npz(rec: dict, what: str) -> bytes:
        ap = rec.get("arrays")
        if not isinstance(ap, str):
            raise Refused(f"{what} has no arrays path")
        return inputs.read(occam_dir / ap, what)

    def soft_v_mean(rec: dict, n_val) -> float | None:
        """P8's reading of one ok unit: the mean of its first n_val v_ll values, or None when it cannot be read
        (no arrays path, no file, no v_ll, too few values). P8 never refuses on these; pin and change checks on a
        file it does read still refuse."""
        ap = rec.get("arrays")
        if not isinstance(ap, str) or not is_int(n_val) or n_val < 1 or not (occam_dir / ap).is_file():
            return None
        data = inputs.read(occam_dir / ap, "a reproduction unit's npz")
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                if "v_ll" not in z.files:
                    return None
                v = np.asarray(z["v_ll"]).reshape(-1)
        except Exception:  # noqa: BLE001 - an unreadable archive leaves the row unchecked
            return None
        if v.shape[0] < n_val:
            return None
        m = float(np.mean(v[:n_val].astype(np.float64)))
        return m if math.isfinite(m) else None

    # ---- P4, P5, P8 per B; P6, P7 per n ----------------------------------------------------------------------------
    frame_ns = sorted({r["n"] for r in frame.values()})
    frame_by_n: dict[int, list[dict]] = {
        n: sorted((r for r in frame.values() if r["n"] == n),
                  key=lambda r: (str(r["instance_id"]), str(r["namespace"]), int(r["draw"])))
        for n in frame_ns}
    readings = []
    per_b_summary = {}
    for B in [B_MAIN] + also_b:
        g = gate_name(B)
        rows_by_edit: dict[tuple[str, int], dict] = {}
        for r in dec_rows:
            if r.get("gate") != g:
                continue
            key = (r.get("loop_id"), r.get("a"))
            is_sub = key in sub
            if bool(r.get("in_subsample")) != is_sub:
                raise Refused(f"in_subsample of a row of gate {g} differs from the edit's subsample membership")
            if not is_sub:
                continue
            if key in rows_by_edit:
                raise Refused(f"a subsample edit has two rows of gate {g}")
            rows_by_edit[key] = r
        status: dict[tuple[str, int], str] = {}
        d_by_edit: dict[tuple[str, int], float] = {}
        mism_by_n: Counter = Counter()
        unchecked_by_n: Counter = Counter()
        for key, e in sub.items():
            r = rows_by_edit.get(key)
            if r is None:
                status[key] = "pending"
                continue
            edit_n = e.get("n")
            if r.get("n_val") != edit_n:
                raise Refused(f"n_val of a row of gate {g} differs from its edit's n")
            want_run = e.get("run") if try_mode else INPUT_RUN
            if r.get("source_run") != want_run or (not try_mode and e.get("run") != INPUT_RUN):
                raise Refused(f"source_run of a row of gate {g} is not the edit's run")
            row_units = r.get("units")
            if not isinstance(row_units, list):
                raise Refused(f"a row of gate {g} has no units list")
            proj = r.get("projection_unit")
            if proj is not None and (not isinstance(proj, str) or proj not in row_units):
                raise Refused(f"projection_unit of a row of gate {g} is not one of its units")
            loop_n = frame[key[0]]["n"]
            # P8: the projection's choice, re-checked from the stored v_ll (counts only)
            n_val = r.get("n_val")
            best_u, best_v, ok_seen, unreadable = None, None, False, False
            for uid in row_units:
                if not (isinstance(uid, str) and uid.startswith("r/")):
                    continue
                urec = units.get(uid)
                if urec is None or urec.get("status") != "ok":
                    continue
                ok_seen = True
                v = soft_v_mean(urec, n_val)
                if v is None:
                    unreadable = True
                    continue
                if best_v is None or v < best_v:  # ties keep the lowest j (row order)
                    best_u, best_v = uid, v
            if unreadable:
                unchecked_by_n[loop_n] += 1
            elif (best_u if ok_seen else None) != proj:
                mism_by_n[loop_n] += 1
            if proj is None:
                status[key] = "no_projection"
                continue
            # P5: the scored difference
            urec = units.get(proj)
            if urec is None or urec.get("status") != "ok" or urec.get("stage") != "full" \
                    or urec.get("kind") != "reproduce":
                raise Refused(f"a projection unit of gate {g} is missing, not ok, not full-stage or not a "
                              "reproduction")
            T_child, L = child_T(r.get("source_run"), key[0], key[1])
            T_proj = mean_first(npz_array(unit_npz(urec, "a projection unit's npz"), "t_ll",
                                          "a projection unit's npz"), L, "a projection unit's t_ll")
            status[key] = "scored"
            d_by_edit[key] = T_child - T_proj

        # P6 and P7 per n
        per_n = {}
        for n in frame_ns:
            loops_n = frame_by_n[n]
            keys_n = [k for k in sub if frame[k[0]]["n"] == n]
            cnt = Counter(status[k] for k in keys_n)
            S = np.zeros(len(loops_n), dtype=np.float64)
            C = np.zeros(len(loops_n), dtype=np.int64)
            pos = {r["loop_id"]: i for i, r in enumerate(loops_n)}
            per_loop: dict[str, list[tuple[int, float]]] = {}
            for k in keys_n:
                if status[k] == "scored":
                    per_loop.setdefault(k[0], []).append((k[1], d_by_edit[k]))
            for lid, lst in per_loop.items():
                s = 0.0
                for _a, d in sorted(lst):
                    s += d
                S[pos[lid]] = s
                C[pos[lid]] = len(lst)
            total_c = int(C.sum())
            mean = float(np.sum(S)) / total_c if total_c > 0 else None
            labels = [str(r["instance_id"]) for r in loops_n]
            boot = bootstrap_interval(labels, S, C, seed_parts(n, B))
            entry = {"B": B, "gate": g, "n": n, "label": LABELS[B], "role": ROLE, "unit": UNIT_TEXT,
                     "subsample_edits": len(keys_n), "with_projection": int(cnt.get("scored", 0)),
                     "no_projection": int(cnt.get("no_projection", 0)), "pending": int(cnt.get("pending", 0)),
                     "frame_loops": len(loops_n), "frame_instances": len(set(labels)), "mean": mean,
                     "ci95": boot["ci95"], "replicates": boot["replicates"], "defined": boot["defined"],
                     "dropped": boot["dropped"], "seed_string": boot["seed_string"],
                     "projection_choice_mismatches": int(mism_by_n.get(n, 0)),
                     "projection_choice_unchecked": int(unchecked_by_n.get(n, 0))}
            per_n[n] = entry
            readings.append(entry)
        per_b_summary[B] = {"gate": g, "projection_choice_mismatches": int(sum(mism_by_n.values())),
                            "projection_choice_unchecked": int(sum(unchecked_by_n.values())),
                            "per_n": per_n}

    # ---- values.json (B = 32) ---------------------------------------------------------------------------------------
    values, notes, not_computed = {}, {}, {}
    prefix = "try: " if try_mode else ""
    ll_note = f"loop-list sha256 {loop_list['status']}"
    for n in TOKEN_NS:
        tid_d, tid_lo, tid_hi, tid_e = f"C55.d_n{n}", f"C55.d_n{n}_lo", f"C55.d_n{n}_hi", f"C55.edits_n{n}"
        e = per_b_summary[B_MAIN]["per_n"].get(n)
        if e is None:
            for tid in (tid_d, tid_lo, tid_hi, tid_e):
                not_computed[tid] = f"{prefix}no frame loop at n = {n}"
            continue
        if e["mean"] is None:
            not_computed[tid_d] = f"{prefix}no subsample edit at n = {n} has a B = 32 projection"
        else:
            values[tid_d] = e["mean"]
            notes[tid_d] = (f"{prefix}plain mean of T(child) - T(projection) (nats) over the scored B = 32 subsample "
                            f"edits at n = {n}; {ll_note}")
        for tid, end in ((tid_lo, 0), (tid_hi, 1)):
            v = e["ci95"][end]
            if v is None:
                not_computed[tid] = f"{prefix}no defined bootstrap replicate (no scored edit at n = {n})"
            else:
                values[tid] = v
            notes[tid] = (f"{prefix}seed string {e['seed_string']}; {e['replicates']} replicates; "
                          f"{e['dropped']} dropped (no scored edit drawn); seed scheme reproduced as written; "
                          f"{ll_note}")
        values[tid_e] = e["with_projection"]
        notes[tid_e] = (f"{prefix}pending and no-projection counts for n = {n} are in detail.json; {ll_note}")
    values_obj = {"unit": UNIT, "values": values, "notes": notes, "not_computed": not_computed,
                  "seed_scheme": "reproduced", "se": {}}
    if try_mode:
        values_obj["label"] = "try"

    detail_obj = {"unit": UNIT, "label": "try" if try_mode else "official", "readings": readings,
                  "per_B": {str(B): {"gate": v["gate"],
                                     "projection_choice_mismatches": v["projection_choice_mismatches"],
                                     "projection_choice_unchecked": v["projection_choice_unchecked"]}
                            for B, v in per_b_summary.items()}}

    inputs_bytes = inputs.jsonl_bytes()
    t_end = utc_now()
    meta = {
        "unit": UNIT, "label": "try" if try_mode else "official",
        "git": git_state(),
        "command": " ".join([Path(sys.executable).name, "-m", "analysis.rederive.occam_projection"] + list(argv)),
        "options": {"out": str(out_dir), "edits": str(args.edits), "table": table_id, "raw_root": str(raw_root),
                    "copies_root": str(copies_root), "occam_run_dir": str(occam_dir),
                    "design_config": str(args.design_config), "pins": [str(p) for p in args.pins],
                    "also_B": also_b, "try_table": args.try_table,
                    "decisions": str(args.decisions) if args.decisions else None,
                    "results": str(args.results) if args.results else None},
        "skipped": skipped,
        "inputs": {
            "decisions_copy": {"path": inputs.display(dec_path)[0], "sha256": inputs.sha(dec_path),
                               "pinned": None if try_mode else COPY_PINS[COPY_DECISIONS]},
            "results_copy": {"path": inputs.display(res_path)[0], "sha256": inputs.sha(res_path),
                             "pinned": None if try_mode else COPY_PINS[COPY_RESULTS]},
            "run_meta": {"path": inputs.display(run_meta_path)[0], "sha256": inputs.sha(run_meta_path),
                         "pinned": None if try_mode else RUN_META_SHA256},
            "run_units": {"path": inputs.display(units_path)[0], "sha256": inputs.sha(units_path),
                          "pinned": None if try_mode else RUN_UNITS_SHA256},
            "run_decisions": {"path": inputs.display(run_dec_path)[0], "sha256": inputs.sha(run_dec_path)},
            "design_config": ({"path": inputs.display(args.design_config)[0], "sha256": design_sha,
                               "pinned": DESIGN_CONFIG_SHA256} if design_sha else None),
            "edits_output": {"folder": inputs.display(table_dir)[0], "files": edits_files},
            "other_copies": other_copies,
            "inputs_jsonl_sha256": hashlib.sha256(inputs_bytes).hexdigest(),
            "files_read": len(inputs.order),
        },
        "checks": checks,
        "pins": {"checked": inputs.pins_checked, "matched": inputs.pins_matched, **pins_info},
        "loop_list": loop_list,
        "consistency_counts": {"subsample_edit_n_differs_from_loop_n": edit_loop_n_mismatch,
                               "subsample_edit_not_in_loop_edits_list": edit_not_in_loop_list},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": _version("scipy")},
        "settings": {"B_main": B_MAIN, "also_B": also_b, "replicates": N_REPLICATES, "base_seed": BASE_SEED,
                     "seed_prefix": list(SEED_PREFIX), "quantiles": list(QUANTILES),
                     "seed_scheme": "reproduced (docs/g3-interface.md section 6; sheet section 6)"},
        "start_utc": t_start, "end_utc": t_end, "cpu_seconds": time.process_time() - cpu_start,
        "exit_reason": "ok",
    }
    return {"out": out_dir, "values": values_obj, "detail": detail_obj, "meta": meta, "inputs_bytes": inputs_bytes,
            "files_read": len(inputs.order), "pins_checked": inputs.pins_checked}


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def write_outputs(res: dict) -> list[tuple[Path, str]]:
    out: Path = res["out"]
    out.mkdir(parents=True, exist_ok=True)
    files = [("inputs.jsonl", res["inputs_bytes"]), ("detail.json", dump_json(res["detail"])),
             ("meta.json", dump_json(res["meta"])), ("values.json", dump_json(res["values"]))]
    written = []
    for name, data in files:
        p = out / name
        tmp = out / (name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        written.append((p, hashlib.sha256(data).hexdigest()))
    return written


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        res = run(argv)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    written = write_outputs(res)
    print(f"files read: {res['files_read']}; pins checked: {res['pins_checked']}")
    for p, sha in written:
        print(f"{p.as_posix()}  {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
