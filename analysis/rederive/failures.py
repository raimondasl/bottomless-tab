"""The `failures` group's re-derivation (sheet: docs/rederive/failures.md), written blind to the original code.

R28: the gates' failure and time-out accounting (F1-F4); R29: B8's clock-reading counts (F5); R47: B9's removed
edits and the without-clock summary's short sha256 (F6, F7); TO: the exploratory reading without time-outs (F8-F12).

    uv run python -m analysis.rederive.failures --out DIR --part n100|h285
        [--raw-root results/raw] [--gates-root RAW/gates] [--loops-root RAW/loops] [--edits-out DIR_E]
        [--n100-part FILE --n100-part-sha256 HEX] [--clock-runs-scm RUN ...] [--clock-runs-real RUN ...]
        [--repo-root .] [--B 2000] [--try]

Part `n100` reads the four replay and CV gate runs (R28's N100 tokens) and builds the time-out flag list (F8); it
writes DIR/n100-part.json, DIR/values.json and DIR/meta.json. Part `h285` reads the judge and Occam runs, scans the
clock lists, reads the shared edit program's `scm` table (DIR_E/scm), hashes the two committed summaries, takes the
flag list and the N100 tokens from the part file, and writes DIR/values.json (every token) and DIR/meta.json, with
DIR/clock.json and DIR/exports/scm-timeout.npz as optional outputs.

The console prints only fixed lines (counts of runs, tables and tokens; paths and sha256s of the files written). A
refusal prints one `refused: <reason>` line on stderr, exits with code 2 and writes nothing.
"""

from __future__ import annotations

import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")
# numpy may already be loaded by a package __init__ before the variables are set; main() then re-executes itself
_NUMPY_PRELOADED = "numpy" in sys.modules and any(os.environ.get(v) != "1" for v in _THREAD_VARS)
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from harness.extract import executed_text  # noqa: E402
from harness.machines import PROFILES  # noqa: E402
from harness.records import RecordsDamaged, read_jsonl  # noqa: E402

UNIT = "failures"
REPO_ROOT = Path(__file__).resolve().parents[2]

# ---- the token list (sheet section 5, in its order) ------------------------------------------------------------
TOKENS = (
    "C54.fs_failed", "C54.fs_n20000_failed", "C54.fs_n20000_share", "C54.fs_n20000_units", "C54.fs_predict_to",
    "C54.fs_share", "C54.fs_train_to", "C54.fs_units", "C54.judge_edits", "C54.judge_unparsable", "C54.occ0_failed",
    "C54.occ0_share", "C54.occ0_timeouts", "C54.occ0_units", "C54.occ32_failed", "C54.occ32_share",
    "C54.occ32_timeouts", "C54.occ32_units", "C54.occ_train_error", "C54.real_fs_failed", "C54.real_fs_units",
    "C54.real_judge_edits", "C54.real_judge_unparsable", "C54.real_occ0_failed", "C54.real_occ0_share",
    "C54.real_occ0_units", "C54.real_occ32_failed", "C54.real_occ32_share", "C54.real_occ32_units",
    "C54.real_tcv_failed", "C54.real_tcv_units", "C54.tcv_failed", "C54.tcv_share", "C54.tcv_units",
    "C56.b9_removed_pooled_fs", "C56.b9_removed_pooled_tcv", "C56.clk_attempts", "C56.clk_scanned", "C56.clk_valid",
    "C56.clkr_attempts", "C56.clkr_scanned", "C56.sha256",
    "TO.fs_n20000_auc_all", "TO.fs_n20000_auc_all_hi", "TO.fs_n20000_auc_all_lo", "TO.fs_n20000_auc_wo",
    "TO.fs_n20000_auc_wo_hi", "TO.fs_n20000_auc_wo_lo", "TO.fs_n20000_dfpr_all", "TO.fs_n20000_dfpr_all_hi",
    "TO.fs_n20000_dfpr_all_lo", "TO.fs_n20000_dfpr_wo", "TO.fs_n20000_dfpr_wo_hi", "TO.fs_n20000_dfpr_wo_lo",
    "TO.fs_n20000_edits", "TO.fs_n20000_removed", "TO.fs_n2000_auc_all", "TO.fs_n2000_auc_wo",
    "TO.fs_n2000_dfpr_all", "TO.fs_n2000_dfpr_wo", "TO.fs_n2000_edits", "TO.fs_n2000_removed",
    "TO.fs_n2000p_auc_all", "TO.fs_n2000p_auc_wo", "TO.fs_n2000p_dfpr_all", "TO.fs_n2000p_dfpr_wo",
    "TO.fs_n2000p_edits", "TO.fs_n2000p_removed", "TO.fs_n200_auc_all", "TO.fs_n200_auc_wo", "TO.fs_n200_dfpr_all",
    "TO.fs_n200_dfpr_wo", "TO.fs_n200_removed", "TO.fs_pooled_removed", "TO.tcv_n20000_auc_all",
    "TO.tcv_n20000_auc_wo", "TO.tcv_n20000_dfpr_all", "TO.tcv_n20000_dfpr_wo", "TO.tcv_n20000_edits",
    "TO.tcv_n20000_removed", "TO.tcv_n2000_removed", "TO.tcv_n200_removed", "TO.tcv_pooled_edits",
    "TO.tcv_pooled_removed",
)

# R28's tokens: (run, path into the run's summary). Paths: ("total", ...) run totals (F3); ("by_n", key, ...) F3 by n;
# ("occam_B", B, kind, field) F4.
PAIR_H285_N100 = "h285->n100"
N100_RUN_TOKENS = {
    "C54.fs_failed": ("m2-fresh-seed", ("total", "failed")),
    "C54.fs_n20000_failed": ("m2-fresh-seed", ("by_n", "20000", "failed")),
    "C54.fs_n20000_share": ("m2-fresh-seed", ("by_n", "20000", "failed_share")),
    "C54.fs_n20000_units": ("m2-fresh-seed", ("by_n", "20000", "units")),
    "C54.fs_predict_to": ("m2-fresh-seed", ("total", "by_pair", PAIR_H285_N100, "failed_by_kind", "predict_timeout")),
    "C54.fs_share": ("m2-fresh-seed", ("total", "failed_share")),
    "C54.fs_train_to": ("m2-fresh-seed", ("total", "by_pair", PAIR_H285_N100, "failed_by_kind", "train_timeout")),
    "C54.fs_units": ("m2-fresh-seed", ("total", "units")),
    "C54.real_fs_failed": ("m3-real-fresh-seed", ("total", "failed")),
    "C54.real_fs_units": ("m3-real-fresh-seed", ("total", "units")),
    "C54.real_tcv_failed": ("m3-real-train-cv", ("total", "failed")),
    "C54.real_tcv_units": ("m3-real-train-cv", ("total", "units")),
    "C54.tcv_failed": ("m2-train-cv", ("total", "failed")),
    "C54.tcv_share": ("m2-train-cv", ("total", "failed_share")),
    "C54.tcv_units": ("m2-train-cv", ("total", "units")),
}
H285_RUN_TOKENS = {
    "C54.judge_edits": ("m2-judge", ("total", "edits")),
    "C54.judge_unparsable": ("m2-judge", ("total", "unparsable")),
    "C54.occ0_failed": ("m2-occam", ("occam_B", 0, "reproduce", "failed")),
    "C54.occ0_share": ("m2-occam", ("occam_B", 0, "reproduce", "failed_share")),
    "C54.occ0_timeouts": ("m2-occam", ("occam_B", 0, "reproduce", "timeouts")),
    "C54.occ0_units": ("m2-occam", ("occam_B", 0, "reproduce", "units")),
    "C54.occ32_failed": ("m2-occam", ("occam_B", 32, "reproduce", "failed")),
    "C54.occ32_share": ("m2-occam", ("occam_B", 32, "reproduce", "failed_share")),
    "C54.occ32_timeouts": ("m2-occam", ("occam_B", 32, "reproduce", "timeouts")),
    "C54.occ32_units": ("m2-occam", ("occam_B", 32, "reproduce", "units")),
    "C54.occ_train_error": ("m2-occam", ("total", "failure_kinds", "train/train_error")),
    "C54.real_judge_edits": ("m3-real-judge", ("total", "edits")),
    "C54.real_judge_unparsable": ("m3-real-judge", ("total", "unparsable")),
    "C54.real_occ0_failed": ("m3-real-occam", ("occam_B", 0, "reproduce", "failed")),
    "C54.real_occ0_share": ("m3-real-occam", ("occam_B", 0, "reproduce", "failed_share")),
    "C54.real_occ0_units": ("m3-real-occam", ("occam_B", 0, "reproduce", "units")),
    "C54.real_occ32_failed": ("m3-real-occam", ("occam_B", 32, "reproduce", "failed")),
    "C54.real_occ32_share": ("m3-real-occam", ("occam_B", 32, "reproduce", "failed_share")),
    "C54.real_occ32_units": ("m3-real-occam", ("occam_B", 32, "reproduce", "units")),
}
N100_TOKENS = tuple(t for t in TOKENS if t in N100_RUN_TOKENS)
N100_RUNS = ("m2-fresh-seed", "m2-train-cv", "m3-real-fresh-seed", "m3-real-train-cv")
H285_RUNS = ("m2-judge", "m2-occam", "m3-real-judge", "m3-real-occam")
# the gate each run's meta.json must name (this program's own consistency check; the sheet's F1 checks are below)
RUN_GATE = {"m2-fresh-seed": "fresh-seed", "m2-train-cv": "train-cv", "m2-judge": "judge", "m2-occam": "occam",
            "m3-real-fresh-seed": "fresh-seed", "m3-real-train-cv": "train-cv", "m3-real-judge": "judge",
            "m3-real-occam": "occam"}
META_GATES = ("fresh-seed", "train-cv", "occam", "judge")
DECISION_GATE = {"fresh-seed": "fresh_seed", "train-cv": "train_cv", "judge": "llm_judge"}
RUN_FILES = ("meta.json", "decisions.meta.json", "results.jsonl", "units.jsonl", "decisions.jsonl")

# ---- pins (sheet section 3.7) ----------------------------------------------------------------------------------
GATE_PINS = {
    "m2-fresh-seed": {
        "meta.json": "b60bfbb874aeb4bbddd5e20ab11bdbd18dfadfab9626c5a0bd6050349172210b",
        "units.jsonl": "60a79e1bd30fafbf1d18d5e71497dd18f4fd7f76caef42bb71de0146558f4482",
        "decisions.jsonl": "5ede7c26ee5e957a9bee1575913be63ef03284ca26919549d9d7ea0b7da2b7ff",
        "results.jsonl": "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66",
        "decisions.meta.json": "4d7938b566ee8f7dda04262eaf22429550bcc38737232e2d6a93169cdf0287b2",
    },
    "m2-train-cv": {
        "meta.json": "05b72a3652a8c7e2bbb6c102a7fd5c40adf250c474a2299953a392c41f27b990",
        "units.jsonl": "a085ba31d57c8e3a3efe1fc3bd71f5c06ccba02c3677b2a7cc1481cf5c6e5af0",
        "decisions.jsonl": "8e2558161b0ca260dfdd240a18a8375d4b1cff720e8527fe60c9d1da71b2110d",
        "results.jsonl": "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c",
        "decisions.meta.json": "752b4f3b2768eb8e0ab0bc4a39277b8eb53219647c06b61ef6e98fe5f5efce45",
    },
    "m3-real-fresh-seed": {
        "meta.json": "2ffebd0cdaa99f2403a122cd22041b1aa255e834eba4b3301d8ec2ba50c3473f",
        "units.jsonl": "f85c9d7babc820a65a66b723e5e0bd764113c6e37b18570d4131311d5f5629d0",
        "decisions.jsonl": "b8de99a0304930ce603524fc54a929d581a5468301f488831260c0d4bbb19183",
        "results.jsonl": "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba",
        "decisions.meta.json": "0f7876c26e4c15c034b014c2450576fba420800755b1bd4399338c75c2a54be2",
    },
    "m3-real-train-cv": {
        "meta.json": "7e1cd858418f0adcf7b416bfda53122fba148c0e3405d2bf5cb15b3cbb6259b0",
        "units.jsonl": "58f446957a3287193383afd7ac4901e35856d83babf2d08e4bf9dd45e1ede951",
        "decisions.jsonl": "806c0a67f80383e0968b80134948d2da27a65a4433c949a83991187265e89983",
        "results.jsonl": "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61",
        "decisions.meta.json": "b23a6f7520bf8d1c09e5b6ca278a4f5427b7220db3d3ba910dc8044d3194fc66",
    },
    "m2-judge": {
        "meta.json": "608f12746421b11dc4ceab20d8e346f1f567bcdd6d70db62267349437b82b263",
        "units.jsonl": "8ef5c37a7e692a7bbcb17d18ade3bb791d274c718f022ce9007aedf636dd047c",
        "decisions.jsonl": "5e2f3977e50c5767d3436509826b83f2052767b19f04a63da54f77560410389c",
        "results.jsonl": "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2",
        "decisions.meta.json": "fe71f78ebf8fa6139f784cad30451dcf8d44cbc1d0d9bd3dc6d1c3b09dd2d286",
    },
    "m2-occam": {
        "meta.json": "8b86a6eef7a0f3113aad349af546c15c989f2250043aedb28832a3d878828592",
        "units.jsonl": "7f132be0df68bdd19519d35c4105ff974268fab83edc8983b2cbf065333bb8cc",
        "decisions.jsonl": "10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd",
        "results.jsonl": "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb",
        "decisions.meta.json": "09450674b2d61a89434e323d650a77ca863a7be8ae68e4b4fb2253508a98a462",
    },
    "m3-real-judge": {
        "meta.json": "7f8eb9927a51e6859608c77297841d3f8aa8d1f10db3adc0dbf687abb917071b",
        "units.jsonl": "1c77dab14756172b01d4850c762523020f172fbeb7b410d05fdcd2bc7d74b9f8",
        "decisions.jsonl": "b3e8f3520dea249cd1159bbc939fd18e4fd4855fee08df0668866f3251a92d8e",
        "results.jsonl": "b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758",
        "decisions.meta.json": "aed5befe6060deee6dada34210894f81d787febeeffb091e97b9bffde5e72cc8",
    },
    "m3-real-occam": {
        "meta.json": "96532c45d9df075678ecce484be57b3ad325637a818d41e39211fbacdb8f2d49",
        "units.jsonl": "812ee2f3dbd072afe217cba5640fda16dc2ab415e51190c3f9fd953a4b4964da",
        "decisions.jsonl": "3021cb47ef6331723376810f70fe0d8dfffb1281cdc28f0280cc83e1a2b3228a",
        "results.jsonl": "41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71",
        "decisions.meta.json": "43be3fab102e497ff7e231d6349f000158b0fb4c0674f07d0846ccfc45ade433",
    },
}
CLOCK_PINS = {
    "m2-f1-grid": "1b14010a131bdf8319aac75b3efb6130ec2eeb88c0d86137a0eb3fca62b809da",
    "m2-controls": "efd4e76555ccaa2c86e5303b775436756094697ea4724ac3197335acb88befa9",
    "m2-controls-c3r-2k-20k": "3e0e657fd5cbff1ac8ae20997e4428638701ca7c24fa5febb36a0cbc645208e6",
    "m2-f0f3": "9484a596aa385194dd3e7161e1cdd853801153a8f2088f3762c5f1f9e08e6f77",
    "m2-f0f3-d89": "8175962b521f1f5cee6ed3bd10a44b7a36e1ca05e7703547933eee9e86c6da90",
    "m2-k300": "c8d53cc2ee360dd960c641bbce704e797a078821e29f4421f30f25eef9418481",
    "m2-d2": "e30a93ad9c93f4c5630424239ba958a935f5747b29e140d849526e2f8817d699",
    "m2-c5-f0f3": "2d900183622d99b9d9df5c1185103318c3a86de9288a78dd379b1038463c22da",
    "m2-c5-mixes": "d232d79ab4e9a6fcf7e366eb5eb75f7350ad775cce57e0b17d4c0a42d87bb8e8",
    "m3-second-proposer": "7ef9239acbcad4029cef5184e5972349e2f5e310fec583ccdc91ed108c15a975",
    "m3-online-confirmation": "813233d371050e4b2d894eefb7a2f08c05e660d0525a48632c31ff2f52dee09a",
    "m3-real-greedy": "8eae2575670776f1d1d5787e9472f71a95bc171bd1d5e74940d1c09196818424",
    "m3-real-online": "9da0409be1c16a18b4ee23fb356407c78dd442c33b28128d1fe5a6115607c621",
}
SCM_CLOCK_RUNS = ("m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-f0f3", "m2-f0f3-d89", "m2-k300", "m2-d2",
                  "m2-c5-f0f3", "m2-c5-mixes", "m3-second-proposer", "m3-online-confirmation")
REAL_CLOCK_RUNS = ("m3-real-greedy", "m3-real-online")
CLOCK_ARM = "F1/D1/K100/luna-flex [h285]"
TABLE_STORED_PINS = {  # the edit table's stored files (sheet 3.7; docs/rederive/edits.md 3.2)
    "m2-judge": GATE_PINS["m2-judge"]["results.jsonl"],
    "m2-occam": GATE_PINS["m2-occam"]["results.jsonl"],
    "m2-fresh-seed": GATE_PINS["m2-fresh-seed"]["results.jsonl"],
    "m2-train-cv": GATE_PINS["m2-train-cv"]["results.jsonl"],
}
FLAG_LIST_PIN = "8b721fa5e2d3daa3dc0ee1be01022201af8a8e3925cea52aa45e0afed039e140"
SUMMARY_NOCLOCK = "results/gates/m4-eval-scm-noclock-20261129/summary.json"
SUMMARY_ALL = "results/gates/m4-eval-scm-all-20261129/summary.json"

# ---- definitions -----------------------------------------------------------------------------------------------
TIMEOUT_KINDS = ("train_timeout", "predict_timeout", "cv_timeout")
KIND_COLUMNS = ("train_timeout", "predict_timeout", "cv_timeout", "other")
LABEL_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")  # used with fullmatch: ^[A-Za-z0-9_.-]{1,64}$
CLOCK_RE = re.compile(r"\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b")
FLAG_RUNS = {"fresh_seed": "m2-fresh-seed", "train_cv": "m2-train-cv"}
FLAG_KINDS = {"fresh_seed": ("train_timeout", "predict_timeout"), "train_cv": ("cv_timeout",)}
GRID_N = (200, 2000, 20000)
STRATA = ("n=200", "n=2000", "n=20000", "n>=2000", "pooled")  # F9
TO_GATES = ("fresh_seed", "train_cv")
REF_GATE = "effect_size_k1"
SEED_BASE = 20261016
SEED_PARTS = ("bootstrap", "scm", "joint")
B_DEFAULT = 2000
LEVEL = 0.95
MATCH_TOL = 1e-9  # weights are integer counts, so the matched-acceptance comparisons are exact; see notes
CHUNK = 200  # replicates per block (memory only; the results do not depend on it)
SCODE = {"n200": "n=200", "n2000": "n=2000", "n20000": "n=20000", "n2000p": "n>=2000", "pooled": "pooled"}
GCODE = {"fs": "fresh_seed", "tcv": "train_cv"}
TO_RE = re.compile(r"TO\.(fs|tcv)_(n200|n2000|n20000|n2000p|pooled)_(auc|dfpr|edits|removed)(?:_(all|wo))?"
                   r"(?:_(lo|hi))?")


class Refusal(Exception):
    """A check failed: the run stops and writes nothing."""


def refuse(msg: str):
    raise Refusal(msg)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_text(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) + "\n"


def compact_sha(obj) -> str:
    """sha256 of the JSON text with separators ',' and ':' and Python's default ASCII escaping, UTF-8."""
    return sha256_bytes(json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def profile_of(v):
    """F2: null when null or absent, the name when a known machine profile, else 'unrecognised'."""
    if v is None:
        return None
    if isinstance(v, str) and v in PROFILES:
        return v
    return "unrecognised"


def label_part(v) -> str:
    if v is None:
        return "none"
    if isinstance(v, str) and LABEL_RE.fullmatch(v):
        return v
    return "unrecognised"


def pair_name(src, mach) -> str:
    return f"{'null' if src is None else src}->{'null' if mach is None else mach}"


# ---- context: file reads, pins ---------------------------------------------------------------------------------
class Ctx:
    def __init__(self, args):
        self.args = args
        self.official = not args.try_
        self.repo_root = Path(args.repo_root).resolve()
        self.raw_root = Path(args.raw_root)
        self.gates_root = Path(args.gates_root) if args.gates_root else self.raw_root / "gates"
        self.loops_root = Path(args.loops_root) if args.loops_root else self.raw_root / "loops"
        self.inputs: list[dict] = []
        self._seen_inputs: set = set()
        self.pin_checks: list[dict] = []
        self.cache: dict[str, bytes] = {}
        self.missing: list[str] = []

    def rel(self, p: Path) -> str:
        rp = Path(p).resolve()
        try:
            return rp.relative_to(self.repo_root).as_posix()
        except ValueError:
            pass
        try:
            return "<raw-root>/" + rp.relative_to(self.raw_root.resolve()).as_posix()
        except ValueError:
            return rp.as_posix()

    def read(self, p: Path, role: str, record: bool = True) -> bytes:
        key = str(Path(p).resolve())
        b = self.cache.get(key)
        if b is None:
            b = Path(p).read_bytes()
            self.cache[key] = b
        if record and key not in self._seen_inputs:
            self._seen_inputs.add(key)
            self.inputs.append({"path": self.rel(p), "sha256": sha256_bytes(b), "role": role})
        return b

    def pin(self, name: str, expected, found) -> bool:
        match = expected is not None and expected == found
        self.pin_checks.append({"name": name, "expected": expected, "found": found, "match": match})
        if not match and self.official:
            refuse(f"{name}: sha256 differs from its pin" if expected is not None else f"{name}: no pin for it")
        return match

    def absent(self, what: str) -> str:
        """An absent input: a refusal in an official run, a recorded reason in a try."""
        if self.official:
            refuse(f"input absent: {what}")
        self.missing.append(what)
        return f"input absent on this machine: {what}"


def parse_lines(b: bytes, run: str, fname: str) -> list[tuple[int, dict]]:
    """Every non-blank line, split on LF, as a JSON object (line numbers from 1)."""
    try:
        text = b.decode("utf-8")
    except UnicodeDecodeError:
        refuse(f"run {run}: {fname} is not UTF-8")
    out = []
    for i, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            refuse(f"run {run}: {fname} line {i} is not JSON")
        if not isinstance(obj, dict):
            refuse(f"run {run}: {fname} line {i} is not an object")
        out.append((i, obj))
    return out


def read_units(ctx: Ctx, path: Path, run: str) -> dict:
    """units.jsonl through harness.records.read_jsonl; every record has `unit`; the first record of an id wins."""
    ctx.read(path, f"{run} units.jsonl")
    try:
        recs = read_jsonl(path)
    except RecordsDamaged:
        refuse(f"run {run}: units.jsonl has a damaged committed line")
    units: dict = {}
    for i, rec in enumerate(recs, 1):
        if "unit" not in rec:
            refuse(f"run {run}: units.jsonl record {i} has no unit field")
        uid = rec["unit"]
        try:
            if uid not in units:
                units[uid] = rec
        except TypeError:
            refuse(f"run {run}: units.jsonl record {i} has an unhashable unit id")
    return units


# ---- F1: one gate run folder -----------------------------------------------------------------------------------
def read_gate_run(ctx: Ctx, run: str):
    """Returns the run's checked decisions and units, or (in a try) a reason string when the folder is absent."""
    d = ctx.gates_root / run
    for f in RUN_FILES:
        if not (d / f).is_file():
            return ctx.absent(f"gate run {run} ({f})")
    shas = {}
    raw = {}
    for f in RUN_FILES:
        b = ctx.read(d / f, f"{run} {f}")
        shas[f] = sha256_bytes(b)
        raw[f] = b
        ctx.pin(f"{run}/{f}", GATE_PINS.get(run, {}).get(f), shas[f])

    try:
        meta = json.loads(raw["meta.json"].decode("utf-8"))
        dmeta = json.loads(raw["decisions.meta.json"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse(f"run {run}: meta.json or decisions.meta.json does not parse")
    if not isinstance(meta, dict) or not isinstance(dmeta, dict):
        refuse(f"run {run}: meta.json or decisions.meta.json is not an object")
    gate = meta.get("gate")
    if gate not in META_GATES:
        refuse(f"run {run}: meta.json's gate is not one of the four gate names")
    if meta.get("run_id") != run:
        refuse(f"run {run}: meta.json's run_id is not the folder's name")
    if dmeta.get("gate") != gate or dmeta.get("run_id") != run:
        refuse(f"run {run}: decisions.meta.json's gate or run_id differs from meta.json's")
    if RUN_GATE.get(run) is not None and gate != RUN_GATE[run]:
        refuse(f"run {run}: meta.json names another gate than this run's")

    res_keys = []
    for i, r in parse_lines(raw["results.jsonl"], run, "results.jsonl"):
        if not isinstance(r.get("gate"), str) or not isinstance(r.get("loop_id"), str) or not is_int(r.get("a")):
            refuse(f"run {run}: results.jsonl line {i} has a malformed key")
        res_keys.append((r["gate"], r["loop_id"], r["a"]))

    units = read_units(ctx, d / "units.jsonl", run)

    decisions = []
    keys = set()
    for i, dec in parse_lines(raw["decisions.jsonl"], run, "decisions.jsonl"):
        where = f"run {run}: decisions.jsonl line {i}"
        lid, a, n = dec.get("loop_id"), dec.get("a"), dec.get("n_val")
        if not isinstance(lid, str) or not lid:
            refuse(f"{where}: loop_id is not a non-empty string")
        if not is_int(a):
            refuse(f"{where}: a is not an integer")
        if not is_int(n) or n <= 0:
            refuse(f"{where}: n_val is not a positive integer")
        if "namespace" not in dec:
            refuse(f"{where}: no namespace")
        ns = dec["namespace"]
        ns = ns if isinstance(ns, str) and LABEL_RE.fullmatch(ns) else "unrecognised"
        g = dec.get("gate")
        B = None
        if gate in ("fresh-seed", "train-cv"):
            u = dec.get("units")
            if not isinstance(u, dict):
                refuse(f"{where}: units is not an object with child and parent")
            sides = {}
            for side in ("child", "parent"):
                lst = u.get(side)
                if not isinstance(lst, list) or not lst or not all(isinstance(x, str) for x in lst):
                    refuse(f"{where}: units.{side} is not a non-empty list of strings")
                sides[side] = lst
            if g != DECISION_GATE[gate]:
                refuse(f"{where}: the decision's gate is not {DECISION_GATE[gate]}")
        elif gate == "judge":
            u = dec.get("unit")
            if not isinstance(u, str) or not u:
                refuse(f"{where}: unit is not a non-empty string")
            sides = {"any": [u]}
            if g != "llm_judge":
                refuse(f"{where}: the decision's gate is not llm_judge")
        else:  # occam
            B = dec.get("B")
            if not is_int(B):
                refuse(f"{where}: B is not an integer")
            lst = dec.get("units")
            if not isinstance(lst, list) or not lst or not all(isinstance(x, str) for x in lst):
                refuse(f"{where}: units is not a non-empty list of strings")
            sides = {"any": lst}
            want = "fresh_agent_recovery" if B == 0 else f"occam_B{B}"
            if g != want:
                refuse(f"{where}: the decision's gate does not match its budget")
        for lst in sides.values():
            for uid in lst:
                if uid not in units:
                    refuse(f"{where}: a listed unit is not recorded")
                if gate == "occam":
                    ub = units[uid].get("B")
                    if not is_int(ub) or ub != B:
                        refuse(f"{where}: a listed unit's B differs from the decision's")
        key = (g, lid, a)
        if key in keys:
            refuse(f"{where}: a decision key is repeated")
        keys.add(key)
        decisions.append({"line": i, "gate": g, "loop_id": lid, "a": a, "n_val": n, "namespace": ns,
                          "sides": sides, "B": B})
    if sorted(keys) != sorted(res_keys):
        refuse(f"run {run}: the decision keys differ from results.jsonl's keys")
    return {"run": run, "gate": gate, "decisions": decisions, "units": units, "shas": shas, "raw": raw}


# ---- F2, F3, F4 ------------------------------------------------------------------------------------------------
def is_failed(rec: dict) -> bool:
    return rec.get("status") == "failed"


def is_timeout(rec: dict) -> bool:
    return is_failed(rec) and rec.get("failure_kind") in TIMEOUT_KINDS


def kind_column(rec: dict) -> str:
    fk = rec.get("failure_kind")
    return fk if fk in TIMEOUT_KINDS else "other"


def stage_kind_label(rec: dict) -> str:
    return f"{label_part(rec.get('failure_stage'))}/{label_part(rec.get('failure_kind'))}"


def count_set(decisions: list, units: dict, gate: str, with_kinds: bool = False) -> dict:
    """F3 over one set of decided edits."""
    listed = set()
    for d in decisions:
        for lst in d["sides"].values():
            listed.update(lst)
    failed = 0
    by_pair: dict = {}
    kinds: dict = {}
    for uid in listed:
        rec = units[uid]
        f = is_failed(rec)
        pn = pair_name(profile_of(rec.get("source_machine")), profile_of(rec.get("machine")))
        row = by_pair.setdefault(pn, {"units": 0, "failed": 0, "timeouts": 0,
                                      "failed_by_kind": {k: 0 for k in KIND_COLUMNS}})
        row["units"] += 1
        if f:
            failed += 1
            row["failed"] += 1
            row["failed_by_kind"][kind_column(rec)] += 1
            if is_timeout(rec):
                row["timeouts"] += 1
            if with_kinds:
                lab = stage_kind_label(rec)
                kinds[lab] = kinds.get(lab, 0) + 1
    out = {"units": len(listed), "failed": failed,
           "failed_share": (failed / len(listed)) if listed else None,
           "by_pair": dict(sorted(by_pair.items())), "edits": len(decisions)}
    if gate == "judge":
        out["unparsable"] = sum(1 for d in decisions if units[d["sides"]["any"][0]].get("parse") == "unparsable")
    if with_kinds:
        out["failure_kinds"] = dict(sorted(kinds.items()))
    return out


def summarize_run(gr: dict) -> dict:
    decs, units, gate = gr["decisions"], gr["units"], gr["gate"]
    total = count_set(decs, units, gate, with_kinds=True)
    namespaces = {d["namespace"] for d in decs}
    groups: dict = {}
    for d in decs:
        groups.setdefault((d["namespace"], d["n_val"]), []).append(d)
    by_n = {}
    for (ns, n), lst in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        key = str(n) if len(namespaces) <= 1 else f"{ns}/n={n}"
        by_n[key] = count_set(lst, units, gate)
    out = {"gate": gate, "total": total, "by_n": by_n}
    if gate == "occam":
        out["occam_B"] = occam_by_B(decs, units)
    return out


def occam_by_B(decisions: list, units: dict) -> dict:
    """F4: per budget, per listed unit in order (repeats count again)."""
    out: dict = {}
    for d in decisions:
        o = out.setdefault(d["B"], {k: {"units": 0, "failed": 0, "timeouts": 0}
                                    for k in ("reproduce", "describe", "other")})
        for uid in d["sides"]["any"]:
            rec = units[uid]
            k = rec.get("kind")
            bucket = o["reproduce"] if k == "reproduce" else o["describe"] if k == "describe" else o["other"]
            bucket["units"] += 1
            if is_failed(rec):
                bucket["failed"] += 1
                if is_timeout(rec):
                    bucket["timeouts"] += 1
    for o in out.values():
        for b in o.values():
            b["failed_share"] = (b["failed"] / b["units"]) if b["units"] else None
    return out


def dig(obj, path):
    for p in path:
        if not isinstance(obj, dict) or p not in obj:
            return False, None
        obj = obj[p]
    return True, obj


# ---- F8: the time-out flag list --------------------------------------------------------------------------------
def build_flag_list(ctx: Ctx):
    """Returns ({gate: entry}, flag_list_sha256) or a reason string when a run is absent (try)."""
    flags = {}
    for g in TO_GATES:
        run = FLAG_RUNS[g]
        d = ctx.gates_root / run
        for f in ("results.jsonl", "units.jsonl", "decisions.jsonl"):
            if not (d / f).is_file():
                return ctx.absent(f"gate run {run} ({f}) for the flag list")
        rb = ctx.read(d / "results.jsonl", f"{run} results.jsonl")
        rsha = sha256_bytes(rb)
        ctx.pin(f"{run}/results.jsonl (B6's copy, flag list)", GATE_PINS[run]["results.jsonl"], rsha)
        units = read_units(ctx, d / "units.jsonl", run)
        usha = sha256_bytes(ctx.read(d / "units.jsonl", f"{run} units.jsonl"))
        db = ctx.read(d / "decisions.jsonl", f"{run} decisions.jsonl")
        keys = set()
        flagged, scanned = [], []
        other: dict = {}
        other_seen = set()
        for i, dec in parse_lines(db, run, "decisions.jsonl"):
            where = f"flag list, run {run}: decisions.jsonl line {i}"
            if dec.get("gate") != g:
                refuse(f"{where}: the decision's gate is not {g}")
            lid, a, n = dec.get("loop_id"), dec.get("a"), dec.get("n_val")
            if not isinstance(lid, str) or not lid or not is_int(a) or not is_int(n) or n <= 0:
                refuse(f"{where}: malformed loop_id, a or n_val")
            if (lid, a) in keys:
                refuse(f"{where}: a key (loop_id, a) is repeated")
            keys.add((lid, a))
            u = dec.get("units")
            if not isinstance(u, dict):
                refuse(f"{where}: no units object")
            kinds, sides = set(), set()
            for side in ("child", "parent"):
                lst = u.get(side)
                if not isinstance(lst, list) or not lst:
                    refuse(f"{where}: the decision lists no {side} unit")
                for uid in lst:
                    if not isinstance(uid, str) or uid not in units:
                        refuse(f"{where}: a listed unit is not recorded")
                    rec = units[uid]
                    if not (rec.get("source_machine") == "h285" and rec.get("machine") == "n100"
                            and rec.get("rescaled") is True):
                        refuse(f"{where}: a unit is not a re-scaled 285H-to-N100 replay")
                    if is_failed(rec):
                        fk = rec.get("failure_kind")
                        if fk in FLAG_KINDS[g]:
                            kinds.add(fk)
                            sides.add(side)
                        elif uid not in other_seen:
                            other_seen.add(uid)
                            lab = label_part(fk)
                            other[lab] = other.get(lab, 0) + 1
            scanned.append([lid, a, n])
            if kinds:
                if n not in GRID_N:
                    refuse(f"{where}: a time-out edit's n is outside the grid's")
                flagged.append([lid, a, n, sorted(kinds), sorted(sides)])
        res_keys = []
        for i, r in parse_lines(rb, run, "results.jsonl"):
            if r.get("gate") == g:
                if not isinstance(r.get("loop_id"), str) or not is_int(r.get("a")):
                    refuse(f"flag list, run {run}: results.jsonl line {i} has a malformed key")
                res_keys.append((r["loop_id"], r["a"]))
        if sorted(keys) != sorted(res_keys):
            refuse(f"flag list, run {run}: the decision keys differ from results.jsonl's rows of gate {g}")
        flags[g] = {"flagged": sorted(flagged), "scanned": sorted(scanned), "other_failures": dict(sorted(other.items())),
                    "results_sha256": rsha, "units_sha256": usha}
    return flags, flag_list_sha(flags)


def flag_list_sha(flags: dict) -> str:
    lst = sorted([g, e[0], e[1]] for g in TO_GATES for e in flags[g]["flagged"])
    return compact_sha(lst)


# ---- F5: the clock scan ----------------------------------------------------------------------------------------
def arm_key(spec: dict) -> str:
    prop = spec.get("proposer")
    label = prop.get("label") if isinstance(prop, dict) else None
    parts = [str(spec.get("arm"))]
    if spec.get("disclosure") is not None:
        parts.append(str(spec.get("disclosure")))
    if spec.get("K") is not None:
        parts.append("K" + str(spec.get("K")))
    parts.append(str(label))
    m = spec.get("machine")
    machine = str(m) if m not in (None, "") else "n100"
    return f"{'/'.join(parts)} [{machine}]"


def clock_call(ctx: Ctx, runs: list, call: str):
    """One call of F5 over a list of loop runs. Returns the per-arm counts and the per-run digests."""
    if len(set(runs)) != len(runs):
        refuse(f"clock scan ({call}): a run is named twice")
    arms: dict = {}
    namespaces = set()
    digests = []
    scanned_runs, missing_runs = [], []
    for run in runs:
        ldir = ctx.loops_root / run / "loops"
        if not ldir.is_dir():
            ctx.absent(f"loop run {run} (clock scan, {call})")
            missing_runs.append(run)
            continue
        entries = []
        for sub in sorted((p for p in ldir.iterdir() if p.is_dir()), key=lambda p: p.name):
            spec_p = sub / "spec.json"
            if not spec_p.is_file():
                continue
            spec_b = spec_p.read_bytes()
            lj_p, pr_p = sub / "loop.json", sub / "proposals.jsonl"
            lj_b = lj_p.read_bytes() if lj_p.is_file() else None
            pr_b = pr_p.read_bytes() if pr_p.is_file() else None
            entries.append([sub.name, sha256_bytes(spec_b), sha256_bytes(lj_b) if lj_b is not None else None,
                            sha256_bytes(pr_b) if pr_b is not None else None])
            try:
                spec = json.loads(spec_b.decode("utf-8"))
                lj = json.loads(lj_b.decode("utf-8")) if lj_b is not None else None
            except (UnicodeDecodeError, ValueError):
                refuse(f"clock scan, run {run}: a spec.json or loop.json does not parse")
            if not isinstance(spec, dict):
                refuse(f"clock scan, run {run}: a spec.json is not an object")
            namespaces.add(json.dumps(spec.get("namespace")))
            done = isinstance(lj, dict) and lj.get("done") is True
            key = arm_key(spec)
            arm = arms.setdefault(key, {"loops": 0, "loops_done": 0, "no_code": 0,
                                        "scanned": {"valid": 0, "failed": 0}, "clock": {"valid": 0, "failed": 0},
                                        "done_loops": {"scanned": {"valid": 0, "failed": 0},
                                                       "clock": {"valid": 0, "failed": 0}}})
            arm["loops"] += 1
            arm["loops_done"] += int(done)
            if pr_b is None:
                continue
            try:
                recs = read_jsonl(pr_p)
            except RecordsDamaged:
                refuse(f"clock scan, run {run}: a proposals.jsonl has a damaged committed line")
            if any(not is_int(r.get("a")) for r in recs):
                refuse(f"clock scan, run {run}: a proposal record has no integer a")
            prop = spec.get("proposer") if isinstance(spec.get("proposer"), dict) else {}
            for r in sorted(recs, key=lambda r: r["a"]):
                if r["a"] == 0:
                    continue
                reply = r.get("status") == "failed" and r.get("failure_stage") == "reply"
                cp = r.get("code_path")
                if cp is None or cp == "":
                    if reply:
                        arm["no_code"] += 1
                        continue
                    refuse(f"clock scan, run {run}: a record that is not a reply failure has no code_path")
                if reply:
                    refuse(f"clock scan, run {run}: a reply failure has a code_path")
                if not isinstance(cp, str):
                    refuse(f"clock scan, run {run}: a code_path is not a string")
                tp = sub / cp
                try:
                    code = tp.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    refuse(f"clock scan, run {run}: a recorded train.py cannot be read")
                es = r.get("executed_sha256")
                if es:
                    text = code if r.get("proposer_kind") == "starter" else \
                        executed_text(code, bool(spec.get("epilogue")))
                    if sha256_bytes(text.encode("utf-8")) != es:
                        refuse(f"clock scan, run {run}: an executed train.py does not match its executed_sha256")
                else:
                    if prop.get("eval_mode") != "host":
                        refuse(f"clock scan, run {run}: a record without executed_sha256 in a loop not host-evaluated")
                    text = code
                    ps = r.get("proposal_sha256")
                    if ps and sha256_bytes(text.encode("utf-8")) != ps:
                        refuse(f"clock scan, run {run}: a host-evaluated train.py does not match its proposal_sha256")
                cls = "valid" if r.get("status") == "valid" else "failed"
                hit = CLOCK_RE.search(text) is not None
                arm["scanned"][cls] += 1
                arm["clock"][cls] += int(hit)
                if done:
                    arm["done_loops"]["scanned"][cls] += 1
                    arm["done_loops"]["clock"][cls] += int(hit)
        digest = compact_sha(entries)
        match = ctx.pin(f"loop run {run} (records digest)", CLOCK_PINS.get(run), digest)
        digests.append({"run": run, "digest": digest, "pin": CLOCK_PINS.get(run), "match": match})
        scanned_runs.append(run)
    if len(namespaces) > 1:
        refuse(f"clock scan ({call}): the loops' namespaces are not one value")
    for arm in arms.values():
        for part in (arm, arm["done_loops"]):
            for k in ("scanned", "clock"):
                part[k]["all"] = part[k]["valid"] + part[k]["failed"]
    return {"runs": list(runs), "scanned_runs": scanned_runs, "missing_runs": missing_runs,
            "namespace": json.loads(next(iter(namespaces))) if namespaces else None,
            "arms": dict(sorted(arms.items())), "digests": digests}


# ---- the edit table (sheet 3.4) --------------------------------------------------------------------------------
def read_edit_table(ctx: Ctx, dir_e: Path):
    t = dir_e / "scm"
    paths = {"edits": t / "edits.jsonl", "loops": t / "loops.jsonl", "table": t / "table.json",
             "meta": dir_e / "meta.json"}
    for k, p in paths.items():
        if not p.is_file():
            return ctx.absent(f"edit table file {ctx.rel(p)}")
    raw = {k: ctx.read(p, f"edit table {k}") for k, p in paths.items()}
    shas = {k: sha256_bytes(b) for k, b in raw.items()}
    try:
        table = json.loads(raw["table"].decode("utf-8"))
        emeta = json.loads(raw["meta"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse("edit table: table.json or meta.json does not parse")
    if not isinstance(table, dict) or table.get("table") not in (None, "scm"):
        refuse("edit table: table.json is not the scm table's")
    commit = None
    if isinstance(emeta, dict) and isinstance(emeta.get("git"), dict):
        commit = emeta["git"].get("commit")

    # settings: the four SCM stored files with their pins
    stored = (table.get("settings") or {}).get("stored_files") or []
    found = {}
    for s in stored:
        if isinstance(s, dict):
            found[s.get("run")] = s
    for run, pin in TABLE_STORED_PINS.items():
        s = found.get(run)
        sha = s.get("sha256") if s else None
        path_ok = bool(s) and isinstance(s.get("path"), str) and s["path"].endswith(f"{run}/results.jsonl")
        if s is None or not s.get("read"):
            if ctx.official:
                refuse(f"edit table: the stored file of {run} was not read")
            ctx.pin_checks.append({"name": f"edit table stored {run}/results.jsonl", "expected": pin, "found": None,
                                   "match": False})
            continue
        ctx.pin(f"edit table stored {run}/results.jsonl", pin, sha)
        if not path_ok and ctx.official:
            refuse(f"edit table: the stored file of {run} is not a {run}/results.jsonl")
    if set(found) - set(TABLE_STORED_PINS) and ctx.official:
        refuse("edit table: settings list stored files other than the four SCM files")
    nc = table.get("not_computed") or {}
    nr = table.get("not_read") or []
    if ctx.official and (nc or nr):
        refuse("edit table: not_computed or not_read is non-empty")
    nc_names = set(nc) if isinstance(nc, dict) else set()

    loops = {}
    for i, lp in enumerate(raw["loops"].decode("utf-8").split("\n"), 1):
        if not lp.strip():
            continue
        try:
            o = json.loads(lp)
        except ValueError:
            refuse(f"edit table: loops.jsonl line {i} is not JSON")
        lid = o.get("loop_id")
        if lid in loops:
            refuse(f"edit table: loops.jsonl line {i} repeats a loop")
        loops[lid] = (o.get("instance_id"), o.get("namespace"), o.get("draw"), o.get("n"))
    rows = []
    for i, ep in enumerate(raw["edits"].decode("utf-8").split("\n"), 1):
        if not ep.strip():
            continue
        try:
            o = json.loads(ep)
        except ValueError:
            refuse(f"edit table: edits.jsonl line {i} is not JSON")
        if o.get("table") != "scm":
            refuse(f"edit table: edits.jsonl line {i} is not of table scm")
        lk = loops.get(o.get("loop_id"))
        if lk is None or lk != (o.get("instance_id"), o.get("namespace"), o.get("draw"), o.get("n")):
            refuse(f"edit table: edits.jsonl line {i}: its loop is not in loops.jsonl with the same cell and n")
        if not is_int(o.get("n")) or not is_int(o.get("a")):
            refuse(f"edit table: edits.jsonl line {i}: n or a is not an integer")
        scores = o.get("scores") if isinstance(o.get("scores"), dict) else {}
        # gates the table could not compute (records-only) are read as absent
        scores = {k: v for k, v in scores.items() if k not in nc_names}
        o["scores"] = scores
        rows.append(o)
    return {"rows": rows, "loops": loops, "table": table, "shas": shas, "commit": commit,
            "not_computed": sorted(nc_names), "not_read": nr, "dir": dir_e}


# ---- F6 ---------------------------------------------------------------------------------------------------------
def in_stratum(n: int, s: str) -> bool:
    if s == "pooled":
        return True
    if s == "n>=2000":
        return n >= 2000
    return n == int(s[2:])


def b9_removed(ctx: Ctx, et: dict):
    """Per gate, the clock-reading edits carrying the gate's stored row, by stratum; or a reason (try)."""
    ext = (et["table"].get("external") or {}).get("files") or {}
    for run in ("m2-fresh-seed", "m2-train-cv"):
        e = ext.get(run)
        if e is None:
            return ctx.absent(f"edit table external counts of {run}")
        if e.get("unmatched") != 0:
            refuse(f"B9: the edit table has unmatched rows of {run}")
    out = {}
    for g in TO_GATES:
        nulls = 0
        removed = []
        for r in et["rows"]:
            c, p = r.get("child_reads_clock"), r.get("parent_reads_clock")
            reads = c is True or p is True
            if g in r["scores"] and not (isinstance(c, bool) and isinstance(p, bool)):
                nulls += 1
            if reads:
                if r["n"] not in GRID_N:
                    refuse("B9: a clock-reading edit's n is outside the grid's")
                if g in r["scores"]:
                    removed.append(r["n"])
        if nulls:
            if ctx.official:
                refuse(f"B9: an edit carrying {g} has a null clock flag")
            out[g] = f"an edit carrying {g} has a null clock flag (try)"
            continue
        out[g] = {s: sum(1 for n in removed if in_stratum(n, s)) for s in STRATA}
    return out


# ---- F11: the joint draw ----------------------------------------------------------------------------------------
def seed_string() -> str:
    return "/".join([str(SEED_BASE), *[str(p) for p in SEED_PARTS]])


def joint_weights(labels: list, B: int) -> np.ndarray:
    """docs/g3-interface.md 6.1-6.2: (B, U) multiplicities of the units (cells), clusters = their instances."""
    groups: list = []
    index: dict = {}
    for i, lab in enumerate(labels):
        if lab not in index:
            index[lab] = len(groups)
            groups.append([])
        groups[index[lab]].append(i)
    groups = [np.asarray(g, dtype=np.int64) for g in groups]
    I, U = len(groups), len(labels)
    seq = np.random.SeedSequence([SEED_BASE, *[zlib.crc32(str(p).encode("utf-8")) for p in SEED_PARTS]])
    gen = np.random.default_rng(seq)
    W = np.zeros((B, U), dtype=np.float64)
    if I == 0:
        return W
    for b in range(B):
        drawn = gen.integers(0, I, I) if I > 1 else (0,)
        row = W[b]
        for gi in drawn:
            members = groups[int(gi)]
            s = len(members)
            idx = gen.integers(0, s, s)
            row[members] += np.bincount(idx, minlength=s)
    return W


# ---- F10: the statistics ----------------------------------------------------------------------------------------
def score_groups(scores: np.ndarray, descending: bool):
    order = np.argsort(-scores if descending else scores, kind="stable")
    s = scores[order]
    if len(s) == 0:
        return order, np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
    return order, starts


def matched_fpr(Wm: np.ndarray, m: np.ndarray, groups, y: np.ndarray) -> np.ndarray:
    """FPR at matched acceptance: the highest scores taken up to weight m, the tied group at the threshold taken
    fractionally; FPR = accepted weight with label 0 over m; undefined (NaN) when m is not above 0."""
    R = Wm.shape[0]
    order, starts = groups
    if len(order) == 0:
        return np.full(R, np.nan)
    Ws = Wm[:, order]
    Wg = np.add.reduceat(Ws, starts, axis=1)
    FPg = np.add.reduceat(Ws * (1.0 - y[order])[None, :], starts, axis=1)
    cumW = np.cumsum(Wg, axis=1)
    cumFP = np.cumsum(FPg, axis=1)
    G = Wg.shape[1]
    k = np.sum(cumW <= (m + MATCH_TOL)[:, None], axis=1)  # groups taken whole (a prefix: cumW is non-decreasing)
    rows = np.arange(R)
    km1 = np.maximum(k - 1, 0)
    w_above = np.where(k > 0, cumW[rows, km1], 0.0)
    fp_above = np.where(k > 0, cumFP[rows, km1], 0.0)
    kk = np.minimum(k, G - 1)
    w_grp = np.where(k < G, Wg[rows, kk], 0.0)
    fp_grp = np.where(k < G, FPg[rows, kk], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(w_grp > 0, np.clip((m - w_above) / np.where(w_grp > 0, w_grp, 1.0), 0.0, 1.0), 0.0)
        fp = fp_above + frac * fp_grp
        out = np.where(m > 0, fp / np.where(m > 0, m, 1.0), np.nan)
    return out


def weighted_auc(Wm: np.ndarray, groups_asc, y: np.ndarray) -> np.ndarray:
    """Weighted Mann-Whitney AUC, ties one half; NaN when (positive weight) x (negative weight) is not above 0."""
    R = Wm.shape[0]
    order, starts = groups_asc
    if len(order) == 0:
        return np.full(R, np.nan)
    Ws = Wm[:, order]
    yo = y[order][None, :]
    Pg = np.add.reduceat(Ws * yo, starts, axis=1)
    Ng = np.add.reduceat(Ws * (1.0 - yo), starts, axis=1)
    below = np.cumsum(Ng, axis=1) - Ng
    num = np.sum(Pg * (below + 0.5 * Ng), axis=1)
    den = np.sum(Pg, axis=1) * np.sum(Ng, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def gate_stats(Wfull: np.ndarray | None, cell: np.ndarray, sg: np.ndarray, sr: np.ndarray, y: np.ndarray,
               acc: np.ndarray) -> dict:
    """Points (weights 1) and, when Wfull is given, replicates of auc, matched_fpr, matched_fpr_ref, matched_dfpr."""
    g_desc = score_groups(sg, True)
    r_desc = score_groups(sr, True)
    g_asc = score_groups(sg, False)

    def block(Wm):
        m = Wm @ acc
        fg = matched_fpr(Wm, m, g_desc, y)
        fr = matched_fpr(Wm, m, r_desc, y)
        return {"auc": weighted_auc(Wm, g_asc, y), "matched_fpr": fg, "matched_fpr_ref": fr,
                "matched_dfpr": fg - fr}

    pt = block(np.ones((1, len(sg))))
    out = {"point": {k: float(v[0]) for k, v in pt.items()}}
    if Wfull is not None:
        B = Wfull.shape[0]
        reps = {k: np.empty(B) for k in pt}
        for s0 in range(0, B, CHUNK):
            Wm = Wfull[s0:s0 + CHUNK][:, cell] if len(cell) else np.zeros((min(CHUNK, B - s0), 0))
            res = block(Wm)
            for k, v in res.items():
                reps[k][s0:s0 + CHUNK] = v
        out["reps"] = reps
    return out


def interval(reps: np.ndarray):
    """F12: finite replicates only; numpy's default (linear) quantile at q = (1 - 0.95)/2 and 1 - q."""
    kept = reps[np.isfinite(reps)]
    undefined = int(reps.size - kept.size)
    if kept.size == 0:
        return None, None, undefined
    q = (1 - LEVEL) / 2
    return float(np.quantile(kept, q)), float(np.quantile(kept, 1 - q)), undefined


def timeout_reading(ctx: Ctx, et: dict, flags: dict, B: int):
    """F9-F12 on table scm. Returns (results, removed, info, reasons) or a reason string (try)."""
    rows = et["rows"]
    # F10's strata over the table's rows must be F9's
    ns_present = sorted({r["n"] for r in rows})
    strata = [f"n={n}" for n in ns_present]
    if len([n for n in ns_present if n >= 2000]) >= 2:
        strata.append("n>=2000")
    strata.append("pooled")
    if strata != list(STRATA):
        if ctx.official:
            refuse("time-out reading: the edit table's strata are not the grid's five")
        return "the edit table's strata are not the grid's five (try)"
    # F9: edits removed
    removed = {g: {s: sum(1 for e in flags[g]["flagged"] if in_stratum(e[2], s)) for s in STRATA} for g in TO_GATES}
    to_keys = {g: {(e[0], e[1]) for e in flags[g]["flagged"]} for g in TO_GATES}
    # F11: cells from every evaluated loop
    cells = set()
    for lid, (iid, ns, draw, n) in et["loops"].items():
        if not isinstance(iid, str) or not isinstance(ns, str) or not is_int(draw):
            refuse("time-out reading: a loop's cell fields are malformed")
        cells.add((iid, ns, draw))
    cell_list = sorted(cells, key=lambda c: (c[0], c[1], int(c[2])))
    cell_index = {c: i for i, c in enumerate(cell_list)}
    W = joint_weights([c[0] for c in cell_list], B)
    tstrata = et["table"].get("strata") or {}
    results = {}
    reasons = {}
    checked = set()
    for g in TO_GATES:
        idx_all = []
        bad = False
        for i, r in enumerate(rows):
            if r.get("resolved") is True and REF_GATE in r["scores"] and g in r["scores"]:
                idx_all.append(i)
        for i in idx_all:
            r = rows[i]
            accepts = r.get("accepts") if isinstance(r.get("accepts"), dict) else {}
            if r["scores"][REF_GATE] is None or not isinstance(accepts.get(REF_GATE), bool):
                bad = True
        if bad:
            if ctx.official:
                refuse(f"time-out reading: the reference's score or decision is missing on an edit of {g}")
            reasons[g] = "the reference's score is null on an edit (records-only sd_dV null; try)"
            continue
        if not idx_all and not ctx.official:
            reasons[g] = f"the edit table carries no {g} rows (try)"
            continue
        for s in STRATA:
            tn = ((tstrata.get(s) or {}).get("gates") or {}).get(g, {}).get("n_edits")
            for reading in ("all", "without"):
                sel = [i for i in idx_all if in_stratum(rows[i]["n"], s)
                       and (reading == "all" or (rows[i]["loop_id"], rows[i]["a"]) not in to_keys[g])]
                sg = np.array([score_value(rows[i]["scores"][g], stored=True) for i in sel], dtype=np.float64)
                sr = np.array([score_value(rows[i]["scores"][REF_GATE], stored=False) for i in sel],
                              dtype=np.float64)
                y = np.array([1.0 if rows[i].get("label") is True else 0.0 for i in sel])
                acc = np.array([1.0 if rows[i]["accepts"][REF_GATE] else 0.0 for i in sel])
                cell = np.array([cell_index[(rows[i]["instance_id"], rows[i]["namespace"], rows[i]["draw"])]
                                 for i in sel], dtype=np.int64)
                st = gate_stats(W, cell, sg, sr, y, acc)
                st["n_edits"] = len(sel)
                results[(s, g, reading)] = st
            n_all = results[(s, g, "all")]["n_edits"]
            n_wo = results[(s, g, "without")]["n_edits"]
            if n_all - n_wo != removed[g][s]:
                refuse(f"time-out reading: stratum {s}, gate {g}: the edit count without differs from the count on "
                       f"all edits less the edits removed")
            if tn != n_all:
                if tn is None and not ctx.official:
                    reasons.setdefault(g, f"the edit table's summary lacks {g}'s counts (try)")
                else:
                    refuse(f"time-out reading: stratum {s}, gate {g}: the edit count differs from table.json's "
                           f"(edit table inconsistent)")
        checked.add(g)
    info = {"n_cells": len(cell_list), "n_instances": len({c[0] for c in cell_list}), "B": B,
            "seed_string": seed_string(), "cross_checked": sorted(checked)}
    return results, removed, info, reasons


def score_value(v, stored: bool) -> float:
    if v is None:
        if stored:
            return -math.inf
        refuse("time-out reading: the reference's score is null")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        refuse("time-out reading: a score is not a number")
    v = float(v)
    if math.isnan(v):
        refuse("time-out reading: a score is NaN")
    return v


# ---- values ------------------------------------------------------------------------------------------------------
class Values:
    def __init__(self):
        self.values: dict = {}
        self.notes: dict = {}
        self.nc: dict = {}

    def set(self, tok: str, v, note: str | None = None):
        if isinstance(v, float) and not math.isfinite(v):
            v = None
            note = ((note + "; ") if note else "") + "undefined (non-finite), written as null"
        self.values[tok] = v
        self.nc.pop(tok, None)
        if note:
            self.notes[tok] = note

    def add_note(self, tok: str, note: str):
        self.notes[tok] = (self.notes[tok] + "; " + note) if tok in self.notes else note

    def not_computed(self, tok: str, reason: str):
        if tok not in self.values:
            self.nc[tok] = reason


def run_token_values(vals: Values, tokens: dict, summaries: dict, absent: dict, official: bool):
    for tok, (run, path) in tokens.items():
        if run not in summaries:
            vals.not_computed(tok, absent.get(run, f"gate run {run} not read"))
            continue
        summ = summaries[run]
        ok, v = dig(summ, path)
        if not ok:
            if official:
                refuse(f"{tok}: its key is missing in run {run}'s counts")
            vals.not_computed(tok, f"key missing in run {run}'s counts (try)")
            continue
        note = None
        if v is None and path[-1] == "failed_share":
            note = "undefined: 0 units"
        if tok in ("C54.fs_predict_to", "C54.fs_train_to"):
            others = [p for p in summ["total"]["by_pair"] if p != PAIR_H285_N100]
            note = "other machine pairs in the run: " + (", ".join(others) if others else "none")
        vals.set(tok, v, note)


# ---- the parts ---------------------------------------------------------------------------------------------------
def part_n100(ctx: Ctx):
    vals = Values()
    summaries, absent = {}, {}
    for run in N100_RUNS:
        gr = read_gate_run(ctx, run)
        if isinstance(gr, str):
            absent[run] = gr
            continue
        summaries[run] = summarize_run(gr)
    run_token_values(vals, N100_RUN_TOKENS, summaries, absent, ctx.official)
    fl = build_flag_list(ctx)
    if isinstance(fl, str):
        flags, fsha, fmatch = None, None, False
    else:
        flags, fsha = fl
        fmatch = fsha == FLAG_LIST_PIN
    for tok in TOKENS:
        if tok not in N100_TOKENS:
            vals.nc[tok] = "computed in the h285 part"
    for tok in N100_TOKENS:
        if tok not in vals.values and tok not in vals.nc:
            vals.not_computed(tok, "not computed")
        if ctx.official and tok not in vals.values:
            refuse(f"{tok}: not computed in an official run")
    return {"vals": vals, "flags": flags, "flag_sha": fsha, "flag_match": fmatch,
            "gate_runs": len(summaries), "loop_runs": 0, "tables": 0}


def read_part(ctx: Ctx):
    a = ctx.args
    if not a.n100_part:
        if ctx.official:
            refuse("--part h285 needs --n100-part and --n100-part-sha256")
        return None
    p = Path(a.n100_part)
    if not p.is_file():
        return ctx.absent(f"n100 part file {a.n100_part}")
    b = ctx.read(p, "n100 part")
    found = sha256_bytes(b)
    if not a.n100_part_sha256 and ctx.official:
        refuse("--part h285 needs --n100-part-sha256")
    ctx.pin("n100 part file", a.n100_part_sha256.lower() if a.n100_part_sha256 else None, found)
    try:
        part = json.loads(b.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse("the n100 part file does not parse")
    if not isinstance(part, dict) or part.get("unit") != UNIT or part.get("part") != "n100":
        refuse("the n100 part file is not this unit's n100 part")
    if part.get("try") is not False and ctx.official:
        refuse("the n100 part file is a try; an official run refuses it")
    for k in ("values", "notes", "not_computed"):
        if not isinstance(part.get(k), dict):
            refuse(f"the n100 part file's {k} is not an object")
    if set(part["values"]) - set(N100_TOKENS) or set(part["not_computed"]) - set(TOKENS):
        refuse("the n100 part file names tokens outside the N100 tokens")
    tf = part.get("timeout_flags")
    if tf is not None:
        if not isinstance(tf, dict) or set(tf) != set(TO_GATES):
            refuse("the n100 part file's timeout_flags is malformed")
        for g in TO_GATES:
            fl = tf[g].get("flagged") if isinstance(tf[g], dict) else None
            if not isinstance(fl, list) or any(not (isinstance(e, list) and len(e) == 5 and isinstance(e[0], str)
                                                    and is_int(e[1]) and is_int(e[2])) for e in fl):
                refuse("the n100 part file's flag list is malformed")
        if flag_list_sha(tf) != part.get("flag_list_sha256"):
            refuse("the n100 part file's flag list does not hash to its flag_list_sha256")
    return part


def part_h285(ctx: Ctx):
    args = ctx.args
    vals = Values()
    extra = {}
    # the N100 tokens and the flag list
    part = read_part(ctx)
    part_reason = part if isinstance(part, str) else None
    part = part if isinstance(part, dict) else None
    flags, fsha = None, None
    flag_source = None
    if part is not None:
        commit = part.get("git_commit")
        for tok in N100_TOKENS:
            if tok in part["values"]:
                v = part["values"][tok]
                note = part["notes"].get(tok)
                vals.set(tok, v, f"[n100 part, commit {commit}] " + (note if note else "computed in the n100 part"))
            else:
                if ctx.official:
                    refuse(f"{tok}: not computed in the n100 part")
                vals.not_computed(tok, f"n100 part: {part['not_computed'].get(tok, 'absent')}")
        if part.get("timeout_flags") is not None:
            flags, fsha = part["timeout_flags"], part["flag_list_sha256"]
            flag_source = "n100 part file"
        elif ctx.official:
            refuse("the n100 part file holds no flag list")
    else:
        for tok in N100_TOKENS:
            vals.not_computed(tok, part_reason or "no n100 part given (try)")
        fl = build_flag_list(ctx)  # try only: the flag list computed locally from --gates-root
        if not isinstance(fl, str):
            flags, fsha = fl
            flag_source = "computed locally from --gates-root (try)"
    fmatch = fsha == FLAG_LIST_PIN if fsha is not None else False

    # R28's judge and Occam tokens
    summaries, absent = {}, {}
    for run in H285_RUNS:
        gr = read_gate_run(ctx, run)
        if isinstance(gr, str):
            absent[run] = gr
            continue
        summaries[run] = summarize_run(gr)
    run_token_values(vals, H285_RUN_TOKENS, summaries, absent, ctx.official)
    if "C54.occ_train_error" in vals.values:
        vals.add_note("C54.occ_train_error", "pools every B, the exploratory B = 16 and 64 included (run totals)")

    # R29: the clock scan
    clock = {}
    for call, runs, toks in (("scm", args.clock_runs_scm or list(SCM_CLOCK_RUNS),
                              (("C56.clk_attempts", ("clock", "all")), ("C56.clk_scanned", ("scanned", "all")),
                               ("C56.clk_valid", ("clock", "valid")))),
                             ("real", args.clock_runs_real or list(REAL_CLOCK_RUNS),
                              (("C56.clkr_attempts", ("clock", "all")), ("C56.clkr_scanned", ("scanned", "all"))))):
        res = clock_call(ctx, list(runs), call)
        clock[call] = res
        arm = res["arms"].get(CLOCK_ARM)
        for tok, path in toks:
            if not res["scanned_runs"]:
                vals.not_computed(tok, f"no loop run of the {call} list on this machine (try)")
                continue
            if arm is None:
                if ctx.official:
                    refuse(f"{tok}: the arm key is absent in the {call} call")
                vals.not_computed(tok, f"the arm {CLOCK_ARM} is absent from the scanned runs (try: "
                                       f"{', '.join(res['scanned_runs'])})")
                continue
            note = None
            if res["missing_runs"]:
                note = f"try: runs absent here and not scanned: {', '.join(res['missing_runs'])}"
            vals.set(tok, arm[path[0]][path[1]], note)

    # R47 and TO: the edit table
    dir_e = Path(args.edits_out) if args.edits_out else Path(args.out).parent / "edits"
    et = read_edit_table(ctx, dir_e)
    exports = {}
    to_info = None
    if isinstance(et, str):
        for tok in TOKENS:
            if tok.startswith("TO.") or tok.startswith("C56.b9_"):
                vals.not_computed(tok, et)
    else:
        b9 = b9_removed(ctx, et)
        if isinstance(b9, str):
            for tok in ("C56.b9_removed_pooled_fs", "C56.b9_removed_pooled_tcv"):
                vals.not_computed(tok, b9)
        else:
            for tok, g in (("C56.b9_removed_pooled_fs", "fresh_seed"), ("C56.b9_removed_pooled_tcv", "train_cv")):
                if isinstance(b9[g], str):
                    vals.not_computed(tok, b9[g])
                    continue
                others = ", ".join(f"{s}: {b9[g][s]}" for s in STRATA if s != "pooled")
                vals.set(tok, b9[g]["pooled"], f"other strata's counts: {others}; resolved or not")
            extra["b9_removed"] = b9
        if flags is None:
            for tok in TOKENS:
                if tok.startswith("TO."):
                    vals.not_computed(tok, "no flag list (no n100 part, and the replay runs are absent; try)")
        else:
            tr = timeout_reading(ctx, et, flags, args.B)
            if isinstance(tr, str):
                for tok in TOKENS:
                    if tok.startswith("TO."):
                        vals.not_computed(tok, tr)
            else:
                results, removed, to_info, reasons = tr
                to_tokens(vals, results, removed, reasons, fmatch, flag_source, set(to_info["cross_checked"]))
                for (s, g, reading), st in results.items():
                    if "reps" in st:
                        for metric, arr in st["reps"].items():
                            exports[f"{s}/{g}/{reading}/{metric}"] = arr
        extra["edit_table"] = {"dir": ctx.rel(dir_e), "shas": et["shas"], "git_commit": et["commit"],
                               "table_edit_set_sha256": et["table"].get("table_edit_set_sha256"),
                               "not_computed": et["not_computed"], "not_read": et["not_read"]}

    # F7: the without-clock summary's short sha256
    pn, pa = ctx.repo_root / SUMMARY_NOCLOCK, ctx.repo_root / SUMMARY_ALL
    if pn.is_file() and pa.is_file():
        hn = sha256_bytes(ctx.read(pn, "B9's without-clock summary (hashed as bytes)"))
        ha = sha256_bytes(ctx.read(pa, "the all-edits summary (hashed as bytes)"))
        vals.set("C56.sha256", hn[:8], f"full sha256 {hn}; equal to the all-edits summary's sha256: {hn == ha}")
    else:
        vals.not_computed("C56.sha256", ctx.absent("the committed summaries of section 3.6"))

    for tok in TOKENS:
        if tok not in vals.values and tok not in vals.nc:
            if ctx.official:
                refuse(f"{tok}: not computed")
            vals.not_computed(tok, "not computed")
    if ctx.official:
        missing = [t for t in TOKENS if t not in vals.values]
        if missing:
            refuse("a token is not computed in an official run")
    return {"vals": vals, "flags_sha": fsha, "flag_match": fmatch, "flag_source": flag_source, "clock": clock,
            "exports": exports, "to_info": to_info, "extra": extra, "gate_runs": len(summaries),
            "loop_runs": sum(len(c["scanned_runs"]) for c in clock.values()),
            "tables": 0 if isinstance(et, str) else 1}


def to_tokens(vals: Values, results: dict, removed: dict, reasons: dict, fmatch: bool, flag_source, checked: set):
    pin_note = f"flag list sha256 {'matched' if fmatch else 'did not match'} its pin ({flag_source})"
    for tok in TOKENS:
        m = TO_RE.fullmatch(tok)
        if not m:
            continue
        gc, sc, metric, reading, end = m.groups()
        g, s = GCODE[gc], SCODE[sc]
        if metric == "removed":
            if g in checked:
                vals.set(tok, removed[g][s], "F10's cross-check passed (count on all less count without equals "
                                             "the edits removed, every stratum); " + pin_note)
            else:
                vals.set(tok, removed[g][s], "F10's cross-check NOT performed (try: " + reasons.get(g, "?") + "); "
                         + pin_note)
            continue
        if g in reasons:
            vals.not_computed(tok, reasons[g])
            continue
        if (s, g, "all") not in results:
            vals.not_computed(tok, reasons.get(g, "not computed"))
            continue
        if metric == "edits":
            vals.set(tok, results[(s, g, "all")]["n_edits"], pin_note + "; exploratory")
            continue
        st = results[(s, g, "without" if reading == "wo" else "all")]
        key = "auc" if metric == "auc" else "matched_dfpr"
        if end is None:
            v = st["point"][key]
            vals.set(tok, v if math.isfinite(v) else None,
                     (pin_note + "; exploratory") + ("" if math.isfinite(v) else "; undefined point (no target or "
                                                                                 "no positive/negative weight)"))
        else:
            lo, hi, und = interval(st["reps"][key])
            v = lo if end == "lo" else hi
            vals.set(tok, v, f"{und} undefined replicates of {st['reps'][key].size} left out; " + pin_note
                     + ("" if v is not None else "; no finite replicate"))


# ---- git, versions, output --------------------------------------------------------------------------------------
def git_state(repo_root: Path) -> dict:
    def run(*cmd):
        try:
            p = subprocess.run(["git", *cmd], cwd=repo_root, capture_output=True, text=True, timeout=60)
            return p.stdout if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    head = run("rev-parse", "HEAD")
    tracked = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": head.strip() if head else None, "dirty": bool(tracked.strip()) if tracked is not None else None}


def versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import scipy
        out["scipy"] = scipy.__version__
    except ImportError:
        out["scipy"] = None
    return out


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="analysis.rederive.failures", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True, choices=("n100", "h285"))
    ap.add_argument("--raw-root", default="results/raw")
    ap.add_argument("--gates-root", default=None)
    ap.add_argument("--loops-root", default=None)
    ap.add_argument("--edits-out", default=None)
    ap.add_argument("--n100-part", default=None)
    ap.add_argument("--n100-part-sha256", default=None)
    ap.add_argument("--clock-runs-scm", nargs="+", default=None)
    ap.add_argument("--clock-runs-real", nargs="+", default=None)
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--try", dest="try_", action="store_true")
    return ap.parse_args(argv)


def run_main(argv) -> int:
    t0_utc, t0_cpu = utc_now(), time.process_time()
    args = parse_args(argv)
    ctx = Ctx(args)
    if args.B != B_DEFAULT and ctx.official:
        refuse("--B other than 2000 in an official run")
    if args.B < 1:
        refuse("--B must be positive")
    if args.part == "n100":
        res = part_n100(ctx)
    else:
        res = part_h285(ctx)
    vals: Values = res["vals"]
    git = git_state(ctx.repo_root)
    try_ = not ctx.official

    # ---- everything is computed: write ----------------------------------------------------------------------
    out = Path(args.out)
    files: dict[str, bytes] = {}
    if args.part == "n100":
        part = {"unit": UNIT, "part": "n100", "try": try_, "git_commit": git["commit"],
                "values": {t: vals.values[t] for t in N100_TOKENS if t in vals.values},
                "notes": {t: vals.notes[t] for t in N100_TOKENS if t in vals.notes},
                "not_computed": {t: vals.nc[t] for t in N100_TOKENS if t in vals.nc},
                "timeout_flags": res["flags"], "flag_list_sha256": res["flag_sha"],
                "flag_list_pin_match": res["flag_match"]}
        files["n100-part.json"] = json_text(part).encode("utf-8")
    values = {"unit": UNIT, "part": args.part, "try": try_,
              "values": {t: vals.values[t] for t in TOKENS if t in vals.values},
              "notes": {t: vals.notes[t] for t in TOKENS if t in vals.notes},
              "not_computed": {t: vals.nc[t] for t in TOKENS if t in vals.nc},
              "seed_scheme": "reproduced" if args.B == B_DEFAULT else "own", "se": {}}
    for t in TOKENS:
        if (t in values["values"]) == (t in values["not_computed"]):
            refuse("internal: a token is not in exactly one of values and not_computed")
    files["values.json"] = json_text(values).encode("utf-8")
    if args.part == "h285":
        files["clock.json"] = json_text({"unit": UNIT, "try": try_, "calls": res["clock"],
                                         "note": "optional output (F5 per arm, with the done-loop split); never "
                                                 "compared"}).encode("utf-8")

    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, b in files.items():
        (out / name).write_bytes(b)
        written[name] = sha256_bytes(b)
    if args.part == "h285" and res["exports"]:
        ed = out / "exports"
        ed.mkdir(parents=True, exist_ok=True)
        np.savez(ed / "scm-timeout.npz", **{k: np.asarray(v, dtype=np.float64) for k, v in res["exports"].items()})
        written["exports/scm-timeout.npz"] = sha256_bytes((ed / "scm-timeout.npz").read_bytes())

    meta = {"unit": UNIT, "part": args.part, "try": try_, "git": git,
            "command": ["python", "-m", "analysis.rederive.failures", *argv],
            "roots": {"raw_root": Path(args.raw_root).as_posix(), "gates_root": ctx.gates_root.as_posix(),
                      "loops_root": ctx.loops_root.as_posix(), "repo_root": ctx.repo_root.as_posix()},
            "inputs": ctx.inputs, "pin_checks": ctx.pin_checks, "inputs_absent": ctx.missing,
            "versions": versions(), "start_utc": t0_utc, "outputs": written}
    if args.part == "n100":
        meta["flag_list"] = {"sha256": res["flag_sha"], "pin": FLAG_LIST_PIN, "match": res["flag_match"]}
    else:
        meta["flag_list"] = {"sha256": res["flags_sha"], "pin": FLAG_LIST_PIN, "match": res["flag_match"],
                             "source": res["flag_source"]}
        meta["clock_runs"] = {call: c["digests"] for call, c in res["clock"].items()}
        meta["clock_missing_runs"] = {call: c["missing_runs"] for call, c in res["clock"].items()}
        et = res["extra"].get("edit_table")
        if et is not None:
            meta["edit_table"] = et
        info = res["to_info"]
        meta["bootstrap"] = {"seed_string": seed_string(), "seed_parts": [SEED_BASE, *SEED_PARTS], "B": args.B,
                             "n_cells": info["n_cells"] if info else None,
                             "n_instances": info["n_instances"] if info else None,
                             "interval": "finite replicates; numpy.quantile linear at (1 - 0.95)/2 and its "
                                         "complement",
                             "match_tol": MATCH_TOL}
    meta["end_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    mb = json_text(meta).encode("utf-8")
    (out / "meta.json").write_bytes(mb)
    written["meta.json"] = sha256_bytes(mb)

    print(f"part {args.part}{' (try)' if try_ else ''}")
    print(f"gate runs read: {res['gate_runs']}")
    print(f"loop runs scanned: {res['loop_runs']}")
    print(f"tables read: {res['tables']}")
    print(f"token values written: {len(values['values'])}")
    print(f"tokens not computed: {len(values['not_computed'])}")
    for name, h in written.items():
        p = (out / name).as_posix()
        print(f"wrote {p}")
        print(f"sha256 {h} {p}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _NUMPY_PRELOADED and os.environ.get("_REDERIVE_FAILURES_REEXEC") != "1":
        env = dict(os.environ, _REDERIVE_FAILURES_REEXEC="1")
        return subprocess.run([sys.executable, "-m", "analysis.rederive.failures", *argv], env=env).returncode
    try:
        return run_main(argv)
    except Refusal as r:
        print(f"refused: {r}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
