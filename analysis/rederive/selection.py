"""R31: proposal quality against selection quality (C41), re-derived blind from docs/rederive/selection.md.

For each group (namespace, arm string, n_val) of used loops, every valid labelled proposal of a loop is scored against
its logged parent in standard-error units. The rule's captured true gain (G_rule) is set against an oracle selector
(accepts exactly the truly improving proposals, G_oracle) and a random selector at the loop's own acceptance share
(G_random). SQ = sum(G_rule - G_random) / sum(G_oracle - G_random) and the random selector's pooled false-promotion
rate are the printed tokens, each with a two-stage cluster bootstrap interval (B = 2,000, the written seed scheme of
docs/g3-interface.md section 6 with the sheet's section 6 parts). The reading is exploratory.

Inputs: the shared loop reader's ``loops.jsonl`` (done, truncated, sigma0, the read at K), the committed
``partition.json`` of each run (pinned), and each used loop's raw ``proposals.jsonl``. It reads no arrays, no code and
no committed result file.

Single-threaded; numpy, the standard library and ``harness.records`` / ``harness.rules.GATED_ARMS`` only. The console
shows counts, paths and sha256s only.

    uv run python -m analysis.rederive.selection --out DIR [--raw-root results/raw/loops]
        [--committed-root results/loops] [--loops-file <parent of DIR>/loops/loops.jsonl]
        [--scm-runs RUN,...] [--real-runs RUN,...] [--K 100] [--B 2000] [--pins FILE ...] [--trial]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from harness.records import read_jsonl  # noqa: E402
from harness.rules import GATED_ARMS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = REPO_ROOT / "docs" / "rederive" / "selection.md"

UNIT = "selection"
SEED = 20261016
SEED_PREFIX = ("inference", "m4-selection")
LEVEL = 95 / 100
EDIT_FLAG = "accepted"
DT_ROWS = "as_logged"
SUBSET = "all"
SHEET_K = 100
SHEET_B = 2000

# Section 3.2: the two calls' run lists, in order.
SCM_RUNS = ("m2-f1-grid", "m2-controls", "m2-f0f3", "m2-f0f3-d89", "m2-k300", "m2-d2", "m3-second-proposer",
            "m3-online-confirmation")
REAL_RUNS = ("m3-real-greedy", "m3-real-online")

# Section 3.6: the committed partition.json pins.
PARTITION_PINS = {
    "m2-f1-grid": "55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79",
    "m2-controls": "e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f",
    "m2-f0f3": "252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23",
    "m2-f0f3-d89": "65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c",
    "m2-k300": "fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73",
    "m2-d2": "d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8",
    "m3-second-proposer": "84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3",
    "m3-online-confirmation": "66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1",
    "m3-real-greedy": "49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf",
    "m3-real-online": "340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e",
}

# Section 4.7: the nine statistics, in the sheet's order.
STATS = ("mean_dT_SU", "p_improve", "accept_rate", "G_rule", "G_oracle", "G_random", "SQ", "fpr_rule", "fpr_random")

COUNT_KEYS = ("valid", "proposals", "true", "selected", "selected_false", "unresolved", "label_status_unresolved",
              "no_dT")
SUM_KEYS = ("dT_SU", "G_rule", "G_oracle", "G_random")

LEFT_OUT_REASONS = ("not done", "no read at K", "read excluded by the loop's truncated_K_rule", "no sigma0_ll")

# Section 5: the token groups, and the runs that hold their loops (section 3.2's table).
LUNA = "F1/D1/K100/luna-flex"
GROUPS = {
    "L200": ("main", LUNA, 200),
    "L2000": ("main", LUNA, 2000),
    "L20000": ("main", LUNA, 20000),
    "FS": ("main", "F1-fresh-seed/D1/K100/luna-flex", 200),
    "TC": ("main", "F1-train-cv/D1/K100/luna-flex", 200),
    "R200": ("real", LUNA, 200),
    "R2000": ("real", LUNA, 2000),
}
GROUP_RUNS = {
    "L200": ("m2-f1-grid",), "L2000": ("m2-f1-grid",), "L20000": ("m2-f1-grid",),
    "FS": ("m3-online-confirmation",), "TC": ("m3-online-confirmation",),
    "R200": ("m3-real-greedy",), "R2000": ("m3-real-greedy",),
}

# token id -> (group abbreviation, statistic, "point" | "lo" | "hi")
TOKENS = {
    "C41.fprr_n200": ("L200", "fpr_random", "point"),
    "C41.fprr_n2000": ("L2000", "fpr_random", "point"),
    "C41.fprr_n20000": ("L20000", "fpr_random", "point"),
    "C41.fprr_n20000_hi": ("L20000", "fpr_random", "hi"),
    "C41.fprr_n20000_lo": ("L20000", "fpr_random", "lo"),
    "C41.fprr_n2000_hi": ("L2000", "fpr_random", "hi"),
    "C41.fprr_n2000_lo": ("L2000", "fpr_random", "lo"),
    "C41.fprr_n200_hi": ("L200", "fpr_random", "hi"),
    "C41.fprr_n200_lo": ("L200", "fpr_random", "lo"),
    "C41.fresh_sq": ("FS", "SQ", "point"),
    "C41.fresh_sq_hi": ("FS", "SQ", "hi"),
    "C41.fresh_sq_lo": ("FS", "SQ", "lo"),
    "C41.range_hi": ("L20000", "SQ", "point"),
    "C41.range_lo": ("L200", "SQ", "point"),
    "C41.sq_n200": ("L200", "SQ", "point"),
    "C41.sq_n2000": ("L2000", "SQ", "point"),
    "C41.sq_n20000": ("L20000", "SQ", "point"),
    "C41.sq_n20000_hi": ("L20000", "SQ", "hi"),
    "C41.sq_n20000_lo": ("L20000", "SQ", "lo"),
    "C41.sq_n2000_hi": ("L2000", "SQ", "hi"),
    "C41.sq_n2000_lo": ("L2000", "SQ", "lo"),
    "C41.sq_n200_hi": ("L200", "SQ", "hi"),
    "C41.sq_n200_lo": ("L200", "SQ", "lo"),
    "C41.traincv_sq": ("TC", "SQ", "point"),
    "C41.traincv_sq_hi": ("TC", "SQ", "hi"),
    "C41.traincv_sq_lo": ("TC", "SQ", "lo"),
    "C41.real_sq_n200": ("R200", "SQ", "point"),
    "C41.real_sq_n2000": ("R2000", "SQ", "point"),
    "C41.real_sq_n2000_hi": ("R2000", "SQ", "hi"),
    "C41.real_sq_n2000_lo": ("R2000", "SQ", "lo"),
    "C41.real_sq_n200_hi": ("R200", "SQ", "hi"),
    "C41.real_sq_n200_lo": ("R200", "SQ", "lo"),
}

OUTPUT_NAMES = ("values.json", "selection_loops.jsonl", "groups.json", "meta.json")

GATED_NOTE = "gated arm: accepted flags from the online gate"


class Refused(RuntimeError):
    """The run refuses: the message names files, runs, loops or attempt indices only, never a value."""


# small helpers --------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def display_path(path: Path) -> str:
    """Repository-relative with forward slashes; outside the repository absolute, the home folder as ``~``."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        home = Path.home().resolve()
        try:
            return "~/" + p.relative_to(home).as_posix()
        except ValueError:
            return p.as_posix()


def finite_or_none(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("utf-8")


def write_bytes(path: Path, data: bytes) -> str:
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


def parse_run_list(text: str | None, default: tuple[str, ...]) -> list[str]:
    """Comma-separated, in the given order; a run named twice is read once (first occurrence kept)."""
    items = list(default) if text is None else [t.strip() for t in text.split(",") if t.strip()]
    out: list[str] = []
    for r in items:
        if r not in out:
            out.append(r)
    return out


def git_state() -> dict:
    def run(args):
        try:
            p = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
            return p.stdout if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    head = run(["rev-parse", "HEAD"])
    tracked = run(["status", "--porcelain", "--untracked-files=no"])
    module = run(["status", "--porcelain", "--", "analysis/rederive/selection.py"])
    return {
        "commit": head.strip() if head else None,
        "dirty": (bool(tracked.strip()) if tracked is not None else None),
        "module_status": (module.strip() or "clean") if module is not None else None,
    }


# seeds and the bootstrap (sections 6.1-6.5) ---------------------------------------------------------------------
def seed_parts(arm: str, n_val: int, stat: str) -> tuple[str, ...]:
    return (*SEED_PREFIX, str(arm), f"n{n_val}", stat)


def seed_string(parts: tuple[str, ...]) -> str:
    return "/".join([str(SEED), *[str(p) for p in parts]])


def generator(parts: tuple[str, ...]) -> np.random.Generator:
    entropy = [SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def multiplicities(labels: list, B: int, rng: np.random.Generator) -> np.ndarray:
    """The (B, U) two-stage multiplicity matrix (docs/g3-interface.md 6.2; sheet 6.3)."""
    U = len(labels)
    first: dict = {}
    order: list = []
    for i, lab in enumerate(labels):
        if lab not in first:
            first[lab] = []
            order.append(lab)
        first[lab].append(i)
    clusters = [np.asarray(first[lab], dtype=np.int64) for lab in order]
    I = len(clusters)
    W = np.zeros((B, U), dtype=np.float64)
    for b in range(B):
        drawn = [0] if I == 1 else rng.integers(0, I, I)
        picks = []
        for c in drawn:
            units = clusters[int(c)]
            s = len(units)
            picks.append(units[rng.integers(0, s, s)])
        W[b] = np.bincount(np.concatenate(picks), minlength=U)
    return W


def interval(nums: np.ndarray, dens: np.ndarray, W: np.ndarray) -> tuple[float | None, float | None, int]:
    """Percentile interval of the defined replicates (sheet 6.4-6.5): (lo, hi, number undefined)."""
    m = W @ nums
    d = W @ dens
    ok = d > 0
    undefined = int((~ok).sum())
    if not ok.any():
        return None, None, undefined
    reps = m[ok] / d[ok]
    q = (1 - LEVEL) / 2
    lo = float(np.quantile(reps, q))
    hi = float(np.quantile(reps, 1 - q))
    return finite_or_none(lo), finite_or_none(hi), undefined


# per-loop parts (sections 4.3-4.5) ------------------------------------------------------------------------------
def arm_string(line: dict) -> str:
    """Section 4.6: arm, disclosure, "K"+K, proposer_label joined by "/"; null disclosure or K left out."""
    parts = [str(line.get("arm"))]
    if line.get("disclosure") is not None:
        parts.append(str(line.get("disclosure")))
    if line.get("K") is not None:
        parts.append(f"K{line.get('K')}")
    parts.append(str(line.get("proposer_label")))
    return "/".join(parts)


def left_out_reason(line: dict, K: int, run: str, loop_id: str) -> tuple[str | None, dict | None]:
    """Section 4.2, in its order of checks. Returns (reason or None, the read entry at K)."""
    if line.get("done") is not True:
        return "not done", None
    own_K = line.get("K")
    if own_K is not None and own_K < K:
        raise Refused(f"run {run}, loop {loop_id}: a done loop whose own K is below the read K {K} "
                      "(the loop reader writes no read there; sheet 3.4)")
    entry = None
    for r in line.get("reads") or []:
        if isinstance(r, dict) and r.get("K") == K:
            entry = r
            break
    if entry is None:
        return "no read at K", None
    if entry.get("incumbent") is None:
        return "read excluded by the loop's truncated_K_rule", entry
    s0 = line.get("sigma0_ll")
    if s0 is None or s0 == 0:
        return "no sigma0_ll", entry
    return None, entry


def loop_parts(recs: list[dict], K: int, su: float, run: str, loop_id: str) -> tuple[dict, dict, float | None]:
    """Sections 4.3-4.5: the counts, sums and r of one used loop."""
    if not recs:
        raise Refused(f"run {run}, loop {loop_id}: a used loop has no proposal records")
    for r in recs:
        if not isinstance(r.get("a"), int) or isinstance(r.get("a"), bool):
            raise Refused(f"run {run}, loop {loop_id}: a record without an integer attempt index")
        if not isinstance(r.get("k"), (int, float)) or isinstance(r.get("k"), bool):
            raise Refused(f"run {run}, loop {loop_id}, a {r.get('a')}: a record without a counting index k")
    recs = sorted(recs, key=lambda r: r["a"])
    reached = recs[-1]["k"]
    made = [r for r in recs if r["k"] <= K] if K <= reached else recs

    c = dict.fromkeys(COUNT_KEYS, 0)
    dT_SU = 0.0
    G_rule = 0.0
    G_oracle = 0.0
    for r in made:
        a = r["a"]
        if a < 1 or r.get("status") != "valid":
            continue
        c["valid"] += 1
        label = r.get("label")
        status = r.get("label_status")
        if label is None or status == "unresolved":
            c["unresolved"] += 1
            if status == "unresolved":
                c["label_status_unresolved"] += 1
            continue
        if not isinstance(label, bool):
            raise Refused(f"run {run}, loop {loop_id}, a {a}: a label that is not a JSON boolean")
        dT = r.get("dT_ll")
        if dT is None:
            c["no_dT"] += 1
            continue
        x = dT / su
        c["proposals"] += 1
        dT_SU += x
        selected = r.get("accepted") is True
        if label:
            c["true"] += 1
            G_oracle += x
        if selected:
            c["selected"] += 1
            G_rule += x
            if not label:
                c["selected_false"] += 1
    if c["proposals"] > 0:
        rr = c["selected"] / c["proposals"]
        G_random = rr * dT_SU
    else:
        rr = None
        G_random = 0.0
    sums = {"dT_SU": dT_SU, "G_rule": G_rule, "G_oracle": G_oracle, "G_random": G_random}
    return c, sums, rr


def stat_parts(stat: str, c: dict, s: dict) -> tuple[float, float]:
    """Section 4.7's per-loop numerator and denominator."""
    if stat == "mean_dT_SU":
        return s["dT_SU"], float(c["proposals"])
    if stat == "p_improve":
        return float(c["true"]), float(c["proposals"])
    if stat == "accept_rate":
        return float(c["selected"]), float(c["proposals"])
    if stat == "G_rule":
        return s["G_rule"], 1.0
    if stat == "G_oracle":
        return s["G_oracle"], 1.0
    if stat == "G_random":
        return s["G_random"], 1.0
    if stat == "SQ":
        return s["G_rule"] - s["G_random"], s["G_oracle"] - s["G_random"]
    if stat == "fpr_rule":
        return float(c["selected_false"]), float(c["selected"])
    if stat == "fpr_random":
        return float(c["proposals"] - c["true"]), float(c["proposals"])
    raise KeyError(stat)


# pins (section 3.6) ---------------------------------------------------------------------------------------------
def load_pin_files(paths: list[str], inputs: list[dict]) -> dict:
    """Pins keyed ("raw", "<run>/loops/<loop_id>/<file>") or ("committed", "<run>/<file>") -> {sha256: [pin files]}."""
    pins: dict = {}
    for p in paths:
        path = Path(p)
        data = path.read_bytes()
        inputs.append({"kind": "pin file", "path": display_path(path), "sha256": sha256_bytes(data)})
        obj = json.loads(data.decode("utf-8"))
        items = obj.get("inputs") if isinstance(obj, dict) else None
        entries: list[tuple[str, str]] = []
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and isinstance(it.get("path"), str) and isinstance(it.get("sha256"), str):
                    entries.append((it["path"], it["sha256"]))
        elif isinstance(items, dict):
            for k, v in items.items():
                if isinstance(v, str):
                    entries.append((k, v))
                elif isinstance(v, dict) and isinstance(v.get("sha256"), str):
                    entries.append((k, v["sha256"]))
        for raw_path, sha in entries:
            text = raw_path.replace("\\", "/")
            key = None
            if "results/raw/loops/" in text:
                key = ("raw", text.split("results/raw/loops/", 1)[1])
            elif text.startswith("<raw-root>/"):
                key = ("raw", text[len("<raw-root>/"):])
            elif "results/loops/" in text:
                key = ("committed", text.split("results/loops/", 1)[1])
            if key is None:
                continue
            pins.setdefault(key, {}).setdefault(sha.lower(), []).append(display_path(path))
    return pins


def pin_check(pins: dict, key: tuple[str, str], found: str, label: str, used: set) -> dict | None:
    if key not in pins:
        return None
    used.add(key)
    expected = sorted(pins[key])
    match = len(expected) == 1 and expected[0] == found
    return {"path": label, "expected": expected[0] if len(expected) == 1 else expected, "found": found,
            "match": match, "pin_files": sorted({f for fs in pins[key].values() for f in fs})}


# main -----------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    t_wall = time.time()
    t_cpu = time.process_time()
    started = utc_now()
    ap = argparse.ArgumentParser(prog="analysis.rederive.selection", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--committed-root", default="results/loops")
    ap.add_argument("--loops-file", default=None)
    ap.add_argument("--scm-runs", default=None)
    ap.add_argument("--real-runs", default=None)
    ap.add_argument("--K", type=int, default=SHEET_K)
    ap.add_argument("--B", type=int, default=SHEET_B)
    ap.add_argument("--pins", action="append", default=[])
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    present_outputs = [n for n in OUTPUT_NAMES if (out / n).exists()]
    if present_outputs:
        print(f"refused: {display_path(out)} already holds {len(present_outputs)} output file(s): "
              f"{', '.join(present_outputs)}")
        return 2
    try:
        return run(args, out, started, t_wall, t_cpu, argv)
    except Refused as e:
        print(f"refused: {e}")
        return 2


def run(args, out: Path, started: str, t_wall: float, t_cpu: float, argv) -> int:
    K = args.K
    B = args.B
    if B < 1:
        raise Refused("--B must be at least 1")
    raw_root = Path(args.raw_root)
    committed_root = Path(args.committed_root)
    loops_file = Path(args.loops_file) if args.loops_file else out.parent / "loops" / "loops.jsonl"
    scm_runs = parse_run_list(args.scm_runs, SCM_RUNS)
    real_runs = parse_run_list(args.real_runs, REAL_RUNS)
    both = [r for r in scm_runs if r in real_runs]
    if both:
        raise Refused(f"run(s) named in both --scm-runs and --real-runs: {', '.join(both)}")
    calls = [("scm", scm_runs), ("real", real_runs)]

    inputs: list[dict] = []
    pins = load_pin_files(args.pins, inputs)
    used_pin_keys: set = set()
    pin_checks: list[dict] = []

    # The loop reader's lines (section 3.4), with the key checks of section 3.6.
    if not loops_file.is_file():
        raise Refused(f"the loops file {display_path(loops_file)} does not exist")
    loops_bytes = loops_file.read_bytes()
    inputs.append({"kind": "loops file", "path": display_path(loops_file), "sha256": sha256_bytes(loops_bytes)})
    lines = read_jsonl(loops_file)
    index: dict[tuple[str, str], dict] = {}
    file_order: dict[str, list[str]] = {}
    for ln in lines:
        key = (str(ln.get("run_id")), str(ln.get("loop_id")))
        if key in index:
            raise Refused(f"run {key[0]}, loop {key[1]}: met twice in the loops file")
        index[key] = ln
        file_order.setdefault(key[0], []).append(key[1])

    runs_read: list[str] = []
    runs_absent: list[str] = []
    per_run: dict[str, dict] = {}
    partition_pins: list[dict] = []
    loop_list: list[dict] = []          # the used loops, in call, run and partition order
    proposals_files: dict[tuple[str, str], dict] = {}

    for call, runs in calls:
        for run_id in runs:
            run_dir = raw_root / run_id / "loops"
            if not run_dir.is_dir():
                runs_absent.append(run_id)
                per_run[run_id] = {"call": call, "present": False,
                                   "lines_in_loops_file": len(file_order.get(run_id, []))}
                continue
            runs_read.append(run_id)
            # partition.json (section 3.3), pinned (section 3.6)
            ppath = committed_root / run_id / "partition.json"
            listed = None
            partition_source = "sorted folder names"
            if ppath.is_file():
                pbytes = ppath.read_bytes()
                psha = sha256_bytes(pbytes)
                inputs.append({"kind": "partition.json", "path": display_path(ppath), "sha256": psha})
                expected = PARTITION_PINS.get(run_id)
                partition_pins.append({"run": run_id, "path": display_path(ppath), "expected": expected,
                                       "found": psha, "match": (None if expected is None else expected == psha)})
                if expected is not None and expected != psha:
                    raise Refused(f"run {run_id}: partition.json sha256 {psha} does not match the pin {expected}")
                chk = pin_check(pins, ("committed", f"{run_id}/partition.json"), psha, display_path(ppath),
                                used_pin_keys)
                if chk is not None:
                    pin_checks.append(chk)
                pobj = json.loads(pbytes.decode("utf-8"))
                if isinstance(pobj, dict) and isinstance(pobj.get("loops"), list):
                    listed = [str(x) for x in pobj["loops"]]
                    partition_source = "partition.json"
            else:
                expected = PARTITION_PINS.get(run_id)
                partition_pins.append({"run": run_id, "path": display_path(ppath), "expected": expected,
                                       "found": None, "match": (None if expected is None else False)})
                if expected is not None:
                    raise Refused(f"run {run_id}: the pinned partition.json is missing")
            if listed is None:
                listed = sorted(p.name for p in run_dir.iterdir() if p.is_dir())
            if len(set(listed)) != len(listed):
                raise Refused(f"run {run_id}: its loop list names a loop twice")
            # lines of this run: listed, and in the partition's order (section 3.6)
            pos = {lid: i for i, lid in enumerate(listed)}
            last = -1
            for lid in file_order.get(run_id, []):
                if lid not in pos:
                    raise Refused(f"run {run_id}, loop {lid}: a loop reader line whose loop the run's list "
                                  "does not name")
                if pos[lid] <= last:
                    raise Refused(f"run {run_id}: the loop reader's lines are not in the partition's order")
                last = pos[lid]

            info = {"call": call, "present": True, "partition_source": partition_source, "listed": len(listed),
                    "started": 0, "done": 0, "used": 0, "left_out": dict.fromkeys(LEFT_OUT_REASONS, 0),
                    "not_started": 0, "not_started_ids": []}
            for lid in listed:
                line = index.get((run_id, lid))
                if line is None:
                    if (run_dir / lid / "spec.json").exists():
                        raise Refused(f"run {run_id}, loop {lid}: started (spec.json exists) but has no line in "
                                      "the loops file; the loops file does not cover this raw copy")
                    info["not_started"] += 1
                    info["not_started_ids"].append(lid)
                    continue
                info["started"] += 1
                if line.get("done") is True:
                    info["done"] += 1
                reason, entry = left_out_reason(line, K, run_id, lid)
                if reason is not None:
                    info["left_out"][reason] += 1
                    continue
                info["used"] += 1
                n_val = int(line.get("n_val"))
                sigma0 = float(line.get("sigma0_ll"))
                su = sigma0 / math.sqrt(n_val)
                ppath2 = run_dir / lid / "proposals.jsonl"
                if not ppath2.is_file():
                    raise Refused(f"run {run_id}, loop {lid}: a used loop without proposals.jsonl")
                pr_sha = sha256_file(ppath2)
                recs = read_jsonl(ppath2)
                inputs.append({"kind": "proposals.jsonl", "path": display_path(ppath2), "sha256": pr_sha})
                chk = pin_check(pins, ("raw", f"{run_id}/loops/{lid}/proposals.jsonl"), pr_sha,
                                display_path(ppath2), used_pin_keys)
                if chk is not None:
                    pin_checks.append(chk)
                proposals_files[(run_id, lid)] = {"pinned": chk is not None,
                                                  "mismatch": (chk is not None and not chk["match"])}
                counts, sums, rr = loop_parts(recs, K, su, run_id, lid)
                loop_list.append({
                    "run_id": run_id,
                    "loop_id": lid,
                    "namespace": line.get("namespace"),
                    "instance_id": line.get("instance_id"),
                    "draw": line.get("draw"),
                    "n_val": n_val,
                    "arm": arm_string(line),
                    "spec_arm": line.get("arm"),
                    "truncated": line.get("truncated") is True,
                    "sigma0_ll": sigma0,
                    "su": su,
                    "counts": counts,
                    "sums": sums,
                    "r": rr,
                    "read": {"K": entry.get("K"), "K_read": entry.get("K_read"),
                             "truncated": entry.get("truncated"), "incumbent": entry.get("incumbent")},
                    "_machine": f"{line.get('machine')}@{line.get('machine_time_factor')}",
                })
            per_run[run_id] = info

    # Groups (section 4.6), in order of first appearance in the loop list.
    groups: dict[tuple, list[dict]] = {}
    for lp in loop_list:
        groups.setdefault((lp["namespace"], lp["arm"], lp["n_val"]), []).append(lp)

    level_q = (1 - LEVEL) / 2
    group_rows: list[dict] = []
    group_stats: dict[tuple, dict] = {}
    seed_strings_by_group: dict[str, dict] = {}
    for gkey, members in groups.items():
        ns, arm, n_val = gkey
        labels = [m["instance_id"] for m in members]
        stats_out = {}
        seeds_here = {}
        for stat in STATS:
            parts = [stat_parts(stat, m["counts"], m["sums"]) for m in members]
            num_sum = 0.0
            den_sum = 0.0
            for nm, dn in parts:
                num_sum += nm
                den_sum += dn
            point = finite_or_none(num_sum / den_sum) if den_sum > 0 else None
            sp = seed_parts(arm, n_val, stat)
            seeds_here[stat] = seed_string(sp)
            W = multiplicities(labels, B, generator(sp))
            nums = np.array([p[0] for p in parts], dtype=np.float64)
            dens = np.array([p[1] for p in parts], dtype=np.float64)
            lo, hi, undefined = interval(nums, dens, W)
            stats_out[stat] = {"point": point, "ci95": [lo, hi], "B": B, "undefined": undefined,
                               "num_sum": finite_or_none(num_sum), "den_sum": finite_or_none(den_sum)}
        group_stats[gkey] = stats_out
        seed_strings_by_group[f"{ns}|{arm}|n{n_val}"] = seeds_here
        summed_counts = {k: sum(m["counts"][k] for m in members) for k in COUNT_KEYS}
        summed = {}
        for k in SUM_KEYS:
            acc = 0.0
            for m in members:
                acc += m["sums"][k]
            summed[k] = finite_or_none(acc)
        group_rows.append({
            "namespace": ns,
            "arm": arm,
            "n_val": n_val,
            "subset": SUBSET,
            "loops": len(members),
            "truncated_loops": sum(1 for m in members if m["truncated"]),
            "instances": len(dict.fromkeys(labels)),
            "machines": sorted({m["_machine"] for m in members}),
            "runs": list(dict.fromkeys(m["run_id"] for m in members)),
            "counts": summed_counts,
            "sums": summed,
            "selection": stats_out,
        })

    # Tokens (section 5), with the completeness rule and notes of section 8.
    values: dict[str, float] = {}
    not_computed: dict[str, str] = {}
    notes: dict[str, list[str]] = {}
    token_seed_strings: dict[str, str] = {}
    ns_lists = {"main": scm_runs, "real": real_runs}
    ns_flag = {"main": "--scm-runs", "real": "--real-runs"}
    for tok, (gab, stat, part) in TOKENS.items():
        gkey = GROUPS[gab]
        ns, arm, n_val = gkey
        named = GROUP_RUNS[gab]
        tnotes: list[str] = []
        token_seed_strings[tok] = seed_string(seed_parts(arm, n_val, stat))
        # completeness
        missing: list[str] = []
        for rn in named:
            if rn not in ns_lists[ns]:
                missing.append(f"run {rn} not read (not in {ns_flag[ns]})")
            elif rn in runs_absent:
                missing.append(f"run {rn} absent (no {display_path(raw_root / rn / 'loops')})")
            else:
                k_ns = per_run.get(rn, {}).get("not_started", 0)
                if k_ns:
                    missing.append(f"run {rn}: {k_ns} of its {per_run[rn]['listed']} listed loops not started")
        absent_other = [r for r in ns_lists[ns] if r in runs_absent and r not in named]
        if absent_other:
            tnotes.append("runs absent (they hold none of this group's loops, per the sheet): "
                          + ", ".join(absent_other))
        members = groups.get(gkey, [])
        outside = list(dict.fromkeys(m["run_id"] for m in members if m["run_id"] not in named))
        if outside:
            tnotes.append("loops of this group found in run(s) the sheet's table does not name (included, as the "
                          "original did): " + ", ".join(outside))
        spec_arm = arm.split("/", 1)[0]
        if spec_arm in GATED_ARMS:
            tnotes.append(GATED_NOTE)
        mism = [m for m in members if proposals_files.get((m["run_id"], m["loop_id"]), {}).get("mismatch")]
        if mism:
            tnotes.append(f"pin mismatch: {len(mism)} proposals.jsonl file(s) read by this group differ from "
                          "their pins (listed in meta.json)")
        if K != SHEET_K:
            tnotes.append(f"read K {K}, not the sheet's {SHEET_K}")
        if B != SHEET_B and part != "point":
            tnotes.append(f"B {B}, not the sheet's {SHEET_B}")
        # value
        st = group_stats.get(gkey, {}).get(stat)
        if missing and not args.trial:
            not_computed[tok] = "incomplete inputs: " + "; ".join(missing)
        else:
            if missing:
                tnotes.append("trial: incomplete inputs (" + "; ".join(missing) + ")")
            if st is None:
                not_computed[tok] = "undefined: Σ den ≤ 0 (the group has no used loops)"
            elif part == "point":
                if st["point"] is None:
                    not_computed[tok] = "undefined: Σ den ≤ 0"
                else:
                    values[tok] = st["point"]
            else:
                end = st["ci95"][0] if part == "lo" else st["ci95"][1]
                if end is None:
                    not_computed[tok] = "interval end infinite: no defined bootstrap replicate"
                else:
                    values[tok] = end
        if tnotes:
            notes[tok] = tnotes

    seed_scheme = "reproduced" if B == SHEET_B else "own"
    values_obj = {
        "unit": UNIT,
        "values": values,
        "notes": {k: "; ".join(v) for k, v in notes.items()},
        "not_computed": not_computed,
        "seed_scheme": seed_scheme,
        "se": {},
    }
    assert set(values) | set(not_computed) == set(TOKENS) and not (set(values) & set(not_computed))

    out.mkdir(parents=True, exist_ok=True)
    out_sha: dict[str, str] = {}
    out_sha["values.json"] = write_bytes(out / "values.json", json_bytes(values_obj))
    loop_lines = []
    for lp in loop_list:
        rec = {k: v for k, v in lp.items() if not k.startswith("_")}
        rec["sums"] = {k: finite_or_none(v) for k, v in rec["sums"].items()}
        rec["su"] = finite_or_none(rec["su"])
        loop_lines.append(json.dumps(rec, allow_nan=False))
    out_sha["selection_loops.jsonl"] = write_bytes(out / "selection_loops.jsonl",
                                                   "".join(s + "\n" for s in loop_lines).encode("utf-8"))
    out_sha["groups.json"] = write_bytes(out / "groups.json", json_bytes(group_rows))

    # Pins given but not matched to a file read here are ignored (section 3.6); count them.
    pins_ignored = sum(1 for k in pins if k not in used_pin_keys)
    mismatches = [c for c in pin_checks if not c["match"]]
    gitst = git_state()
    ended = utc_now()
    meta = {
        "unit": UNIT,
        "sheet": display_path(SHEET),
        "sheet_sha256": sha256_file(SHEET) if SHEET.is_file() else None,
        "module_sha256": sha256_file(Path(__file__)),
        "command": ["python", "-m", "analysis.rederive.selection", *(sys.argv[1:] if argv is None else argv)],
        "git": gitst,
        "started_utc": started,
        "ended_utc": ended,
        "cpu_seconds": time.process_time() - t_cpu,
        "wall_seconds": time.time() - t_wall,
        "roots": {"raw_root": display_path(raw_root), "committed_root": display_path(committed_root),
                  "loops_file": display_path(loops_file)},
        "K": K,
        "B": B,
        "edit_flag": EDIT_FLAG,
        "dT_rows": DT_ROWS,
        "subset": SUBSET,
        "level": LEVEL,
        "q": level_q,
        "quantile": "numpy.quantile default (linear); undefined replicates dropped and counted",
        "trial": bool(args.trial),
        "seed": SEED,
        "seed_scheme_reproduced": B == SHEET_B,
        "seed_scheme": seed_scheme,
        "seed_parts": "(inference, m4-selection, <arm string>, n<n_val>, <statistic>); "
                      "SeedSequence([20261016, crc32(part) ...])",
        "seed_strings": token_seed_strings,
        "seed_strings_by_group": seed_strings_by_group,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "calls": {"scm": scm_runs, "real": real_runs},
        "runs_read": runs_read,
        "runs_absent": runs_absent,
        "per_run": per_run,
        "loops_file_lines": len(lines),
        "loops_file_lines_other_runs": sum(len(v) for r, v in file_order.items()
                                           if r not in scm_runs and r not in real_runs),
        "used_loops": len(loop_list),
        "per_group": [{"namespace": g["namespace"], "arm": g["arm"], "n_val": g["n_val"], "loops": g["loops"],
                       "instances": g["instances"], "undefined_replicates":
                           {s: g["selection"][s]["undefined"] for s in STATS}} for g in group_rows],
        "tokens": {"total": len(TOKENS), "computed": len(values), "not_computed": len(not_computed)},
        "inputs": inputs,
        "pins": {
            "pin_files": [display_path(Path(p)) for p in args.pins],
            "partition_pins": partition_pins,
            "checks": pin_checks,
            "mismatches": len(mismatches),
            "mismatched_paths": [c["path"] for c in mismatches],
            "pinned_entries_ignored": pins_ignored,
            "proposals_unpinned": (sum(1 for v in proposals_files.values() if not v["pinned"])
                                   if args.pins else None),
        },
        "outputs": out_sha,
    }
    meta_bytes = json_bytes(meta)
    write_bytes(out / "meta.json", meta_bytes)

    # Console: counts, paths and sha256s only.
    left = {r: sum(per_run[x]["left_out"][r] for x in runs_read) for r in LEFT_OUT_REASONS}
    print(f"selection: runs read {len(runs_read)}, runs absent {len(runs_absent)}")
    print(f"  loops listed {sum(per_run[x]['listed'] for x in runs_read)}, "
          f"started {sum(per_run[x]['started'] for x in runs_read)}, "
          f"not started {sum(per_run[x]['not_started'] for x in runs_read)}, "
          f"used {len(loop_list)}, left out {sum(left.values())} "
          f"({', '.join(f'{k}: {v}' for k, v in left.items())})")
    print(f"  groups {len(group_rows)}; files read {len(inputs)} "
          f"(proposals.jsonl {sum(1 for i in inputs if i['kind'] == 'proposals.jsonl')})")
    print(f"  pins: files {len(args.pins)}, checked {len(pin_checks)}, mismatches {len(mismatches)}, "
          f"ignored {pins_ignored}; partition pins checked "
          f"{sum(1 for p in partition_pins if p['expected'] is not None)}")
    print(f"  tokens: computed {len(values)}, not computed {len(not_computed)} (of {len(TOKENS)}); "
          f"seed scheme {seed_scheme}")
    print(f"  cpu seconds {meta['cpu_seconds']:.1f}")
    for name in ("values.json", "selection_loops.jsonl", "groups.json"):
        print(f"  {display_path(out / name)} {out_sha[name]}")
    print(f"  {display_path(out / 'meta.json')} {sha256_bytes(meta_bytes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
