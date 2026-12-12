"""Sheet `early` (docs/rederive/early.md): the instrument checks and the early runs, re-derived blind.

Fourteen small readings from before the main grid: K1's pooled C1-acc optimism and a fresh simulation of the attack,
the proposer diagnostics' failure counts and D6's McNemar p, the pre-screen and admission, the real datasets' rows and
delta terms, the TabICL anchor's criterion 4, the PIT checks, the red-team image digest and the loop sample's share.

Command (from the repository root):
    uv run python -m analysis.rederive.early --out DIR [options of the sheet's section 3.1]
    uv run python -m analysis.rederive.early --self-test

The work is split into stages that each write DIR/work/<stage>.json; a rerun with the same options skips finished
stages, and an invocation stops starting new stages after --max-minutes (exit 4, "incomplete: rerun"). When every
stage is finished the program writes DIR/values.json, the side files and DIR/meta.json.

The console prints only counts of files, stages and tokens, pin and cross-check results (yes/no), paths and sha256s.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from array import array  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from decimal import ROUND_HALF_EVEN, Decimal  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

UNIT = "early"

# --- tokens (section 5), in the sheet's order -------------------------------------------------------------------
T1_IDS = ("pool-000", "pool-002", "pool-003", "pool-004", "pool-006", "pool-007", "pool-008", "pool-009", "pool-010",
          "pool-013", "pool-029", "pool-035")
R33_IDS = {"pool-009": "R33.pool009", "pool-013": "R33.pool013", "pool-029": "R33.pool029",
           "pool-035": "R33.pool035"}
SIM_NS = (200, 2000, 20000)

# (name, OpenML id, version, target attribute, positive raw label or None for the majority label, token suffix,
#  has a real reference pair)
REAL = (
    ("covertype", 1596, 4, "class", "2", "covertype", True),
    ("MiniBooNE", 41150, 1, "signal", "True", "miniboone", True),
    ("higgs", 23512, 2, "class", "1", "higgs", True),
    ("jannis", 41168, 1, "class", None, "jannis", True),
    ("adult", 1590, 2, "class", ">50K", "adult", True),
    ("electricity", 151, 1, "class", "UP", "electricity", True),
    ("bank-marketing", 1461, 1, "Class", "2", "bank", False),
)
REAL_BY_NAME = {r[0]: r for r in REAL}
DELTA_DATASETS = tuple(r[0] for r in REAL if r[6])

TOKENS = (
    ["A4.sp_glm_low_fail", "A4.sp_haiku_fail", "A4.sp_prompts", "D6.p_two", "C05.image_full"]
    + ["C06.acc_200", "C06.acc_2000", "C06.acc_20000", "C06.acc_20000_se", "C06.acc_2000_se", "C06.acc_200_se"]
    + ["C06.sim_200", "C06.sim_2000", "C06.sim_20000", "C06.sim_20000_se", "C06.sim_2000_se", "C06.sim_200_se"]
    + ["C06.cell_max", "C06.cell_min", "C06.runs", "C48.sample_share"]
    + ["C79.haiku_fail", "C79.haiku_n", "C79.luna_fail", "C79.luna_n"]
    + ["R33.pool009", "R33.pool013", "R33.pool029", "R33.pool035"]
    + ["S3.pit_min_p", "S3.pit_recheck_p", "S3.pit_recheck_rows", "S3.prescreen.admit", "S3.prescreen.candidates"]
    + [f"T1.closure.{i}" for i in T1_IDS] + ["T1.nodes_max", "T1.nodes_min"]
    + [f"T11.delta.{s}" for s in ("adult", "covertype", "electricity", "higgs", "jannis", "miniboone")]
    + [f"T11.pool.{s}" for s in ("adult", "bank", "covertype", "electricity", "higgs", "jannis", "miniboone")]
    + [f"T11.raw.{s}" for s in ("adult", "bank", "covertype", "electricity", "higgs", "jannis", "miniboone")]
)
INT_TOKENS = ({"A4.sp_glm_low_fail", "A4.sp_haiku_fail", "A4.sp_prompts", "C06.runs", "C79.haiku_fail",
               "C79.haiku_n", "C79.luna_fail", "C79.luna_n", "S3.pit_recheck_rows", "S3.prescreen.candidates",
               "T1.nodes_max", "T1.nodes_min"}
              | {t for t in TOKENS if t.startswith(("T11.raw.", "T11.pool."))})
STR_TOKENS = {"C05.image_full", "C48.sample_share"}

# --- pins (section 3.12) ------------------------------------------------------------------------------------------
# Binding sha256 pins, keyed by file name: a mismatch puts the tokens that depend on the file in not_computed.
PIN_SHA256 = {
    "part-n100.jsonl": "b2e6b2168456eef1625ebe913c708b02e0dc2207f93817caa596356b48f439aa",
    "part-h285.jsonl": "3f65ec71565d663a85bb34772b1649c4e551c6a98216f9a41044f6b31f962111",
    "pool-000.json": "9e033d94af669be488ea85c1c97a32f090815ec032aa5a502947d095139980cb",
    "pool-002.json": "4aa3f20fc81b4e7ece781fceb9157ee6773f1ffb5c46fc2674e850505eee1ab9",
    "pool-003.json": "4ca1590658b29e7aacede8de6e319ab87482768b1ce33c5c467917bd1acf5ab8",
    "pool-004.json": "efcab55dcc020abcf70929cc802068c273385ea11f295997436dff5637e0d948",
    "pool-006.json": "729d122d2aaace5fdc85fb4c88f5d2f70d0595eab0a1955588fc627cb262a867",
    "pool-007.json": "ba6fb30da48958fca9043201a8a69d96b6fc5f34a8b405ff524c51cd76d1f3de",
    "pool-008.json": "7ab7b81c9d74e9c0ad4da954ce74e209178de43be0a24760b16ed10c48a03603",
    "pool-009.json": "9a6b0c0e51c7fcc88f8f5a49619911de76f211fcbcf1375b1c55de0072bb0bfd",
    "pool-010.json": "d278fb95c54dac42a00a0a43ac195f42f1b6b85a6d8fc8fee3d46c3268ffc814",
    "pool-013.json": "a358e930797c7ba797e0060719866e750f78a62e0f7f567428e9e1b90aa0b211",
    "pool-029.json": "32a7c218589cc5c02d2de5a883acedd5f78aaced3198c6d9537a571b3dafae95",
    "pool-035.json": "fb190c8c24414446a2da928e37b65fda24a8b10d82cab690b5aa69568d233b57",
    "pairs-main-w0.jsonl": "ef2ca8f3947feb245d08fe7137af4a90e60e1240924cc76946d300caaa977302",
    "pairs-main-w1.jsonl": "c4a3f540092e360c0934d5598f75464fae9726fbf4ff5f87329fd68ed42db94d",
    "pairs-main-w2.jsonl": "9bb95a7ab3427ec8b59595de949401cf18515499e683f0dac728f8b1f9b1fb86",
    "m2-f1-grid.json": "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353",
}
PIN_MD5 = {
    "openml-1596-v4-covertype.arff": "521cdee1fd153f0b4e912435633e7ff5",
    "openml-41150-v1-MiniBooNE.arff": "400fbfb8eaea0c1165ecedbafd517b98",
    "openml-23512-v2-higgs.arff": "1a216f3bb3f6a961b4023179fca78452",
    "openml-41168-v1-jannis.arff": "d746ee8959c97962216063096aa3be5f",
    "openml-1590-v2-adult.arff": "bb6510925e5d4b23d136715febb2cdf5",
    "openml-151-v1-electricity.arff": "8ca97867d960ae029ae3a9ac2c923d34",
    "openml-1461-v1-bank-marketing.arff": "b29d2eb78e508569fd41172c97bda00e",
}
SAMPLED_IDS_SHA256 = "bfa16915c8c2e6fd2d6f95dfed20641f8f568fa640b45e605daaf1f292d38881"
# Informational sha256s (section 3.12's second table; the pilot pairs from docs/rederive/loops.md 3.7), keyed by the
# last two path components: recorded with match, never a refusal.
INFO_SHA256 = {
    "diag-20261021b/units.jsonl": "6312d6fc51ac836e8b4d086d8a05fb2c9f9395bafb9aeb11ca95b85af494d863",
    "diag-20261008h/units.jsonl": "c7ec30fc50d572db700cebf888cb6fc3ee62fde8d2c37282d1762f127c52fd63",
    "diag-20261007/units.jsonl": "810b5e3edc76009a89988ed870baf4f885996aa4fed6934fbf9fbfeeac08fbdf",
    "k1-g0-20261002/cells.jsonl": "8e7a71745c96df41a495ec85fd80b98bff359a51c854e68480199842c56fecef",
    "k1-g0-20261002/meta.json": "28a9173f8e022ecb19abd23df3928a0459a9d8cf72f951e86d64096a8451899a",
    "oracle-g0-20261003/cells.jsonl": "56fd71fcb0b3e6fb32ce2955ad0e9c4fb2437dd36cb2391a67219aca5187ccfd",
    "oracle-g0-20261003/meta.json": "7749f1fd0623a166bd2f054cf58e21ebe4bbcf7ef234d85c781cb61e6e3ae576",
    "prescreen-20261001-a/candidates.csv": "ea3b94f6805eb4c2058f1ca252fdc367e8092a82432fff3ad1676d6414d3c3e0",
    "admission-20261002/candidates.csv": "ae49d00570822124883c4a1fd8407fe2b0e545ea5c8f1cde5fddf323fd7af635",
    "admission-20261002/meta.json": "e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b",
    "real-ref-20261029/pairs-w0.jsonl": "3cb7fb31421ce576afae9a13bbd5c3d090105e829d26e403195950761a5ab844",
    "real-ref-20261029/pairs-w1.jsonl": "b7f3e9f67f8834480d2588e3b4e46e231efbdebc63880ab574e55bc82697641d",
    "real-ref-20261029/pairs-w2.jsonl": "6321a0bfb655a346d87fda5bcf4d43cba22a5d6fc48745cbbd89bb602d1dbec4",
    "real-check-20261004b/meta.json": "58e2e4cece187e4804c606221cf972e393dcdea6ee9665846a4b9eb4a21ded63",
    "redteam-20261004/meta.json": "a13b6b0687329c19fd99b200629dfb14ebc62ccb7a855e0c8869d628793efab1",
    "ref-hpo-20261004/pairs-pilot-w0.jsonl": "4300d4e94b7c4639377c7f331a49d1276052427990c9ce42ee4eedac6e9d12ab",
    "ref-hpo-20261004/pairs-pilot-w1.jsonl": "3122236c7c081c36c530adfdbdfc1155eff17d98af989ab1ba71d07dbed4a1cb",
    "ref-hpo-20261004/pairs-pilot-w2.jsonl": "0fc16009f9e61bdfd8d56ca9ddd3f6bb4172e81720dca8de0132009b76ce1bbe",
}

DIAG_RUNS = ("diag-20261021b", "diag-20261008h", "diag-20261007")
DIAG_STATUSES = ("valid", "failed", "api_error")
SIM_SEED_ROOT = 20261016
SIM_SEED_PARTS = ("rederive", "early", "c1acc-sim")
SIM_PROBES = 99  # K - 1 probes; the vote is the K-th submission (PLAN.md:301)
LOOP_SAMPLE_SEED = "bottomless-gates-loop-sample-v1"
N_TRAIN_REAL = 3000
VAL_BLOCK_REAL = 2000
VPRIME_BLOCK_REAL = 2000
FAM_COLS = ("fam_boosting", "fam_bagging", "fam_mlp", "fam_spline", "fam_poly2", "fam_power_linear")
REF_RUN = "ref-hpo-20261004"

# Every cross-check name the program can record (meta.json lists each one: true, false or "not run").
FIXED_CHECKS = (
    "a4_prompts_eq_d3_sample", "a4_v10_same_prompt_set", "c79_v9s_prompts_eq_v8s",
    "k1_structure", "k1_complete", "c06_runs_ge_plan_min",
    "c48_config_sha256_attr", "c48_all_listed_loops_in_grid", "c48_sampled_ids_sha256", "c48_edits_sample",
    "c48_prereg_share",
    "g0_structure", "g0_complete", "s3_pit_ks_p_recomputed",
    "prescreen_max_closure", "prescreen_h_over_se",
    "t1_admitted_eq_meta", "t1_admitted_eq_cards", "t1_nodes_eq_n_nodes", "t1_nodes_eq_d",
    "t11_real_check_params",
    "c05_eq_approved_image_id", "c05_record_passed_clean_completed", "c05_docker_inspect",
)


class OutputExists(RuntimeError):
    """DIR already holds values.json."""


class OptionsChanged(RuntimeError):
    """The work folder was started with other options."""


class ArffError(ValueError):
    """A file the program's ARFF reader refuses."""


# --- small helpers ------------------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def display_path(p: Path) -> str:
    """Repository-relative path, or <home>/... outside the checkout, with forward slashes."""
    p = Path(p).expanduser().resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        pass
    try:
        return "<home>/" + p.relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _clean(obj):
    """JSON-safe copy: numpy scalars to Python, sets to sorted lists, non-finite floats to None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_clean(v) for v in sorted(obj)]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _json_bytes(obj, strict: bool = False) -> bytes:
    if strict:
        text = json.dumps(obj, indent=1, allow_nan=False, ensure_ascii=False)
    else:
        text = json.dumps(_clean(obj), indent=1, allow_nan=False, ensure_ascii=False)
    return (text + "\n").encode("utf-8")


def _jsonl_bytes(objs) -> bytes:
    return "".join(json.dumps(_clean(o), sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
                   for o in objs).encode("utf-8")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def parse_jsonl(data: bytes) -> list:
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def parse_csv(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def num(text):
    """A CSV number: None when missing (empty or nan), else a float (inf allowed)."""
    if text is None:
        return None
    s = str(text).strip()
    if s == "" or s.lower() == "nan":
        return None
    v = float(s)
    if math.isnan(v):
        return None
    return v


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class Stage:
    """One stage's results: values, refusals, cross-checks, inputs and pins; saved as DIR/work/<stage>.json."""

    def __init__(self, name: str):
        self.name = name
        self.values: dict = {}
        self.refused: dict = {}
        self.checks: dict = {}
        self.inputs: dict = {}
        self.pins: list = []
        self.side: dict = {}
        self.notes: dict = {}
        self.extra: dict = {}
        self.files_read = 0

    def read(self, path: Path, md5: bool = False) -> bytes:
        data = Path(path).expanduser().read_bytes()
        rec = {"sha256": _sha256(data)}
        if md5:
            rec["md5"] = _md5(data)
        self.inputs[display_path(path)] = rec
        self.files_read += 1
        return data

    def pin_file(self, path: Path, data: bytes) -> bool:
        """Check a file against its pin. Returns False only on a binding pin's mismatch."""
        path = Path(path)
        name = path.name
        two = "/".join(path.expanduser().resolve().parts[-2:])
        disp = display_path(path)
        if name in PIN_MD5:
            found = _md5(data)
            ok = found == PIN_MD5[name]
            self.pins.append({"path": disp, "kind": "md5", "expected": PIN_MD5[name], "found": found, "match": ok,
                              "binding": True})
            return ok
        if name in PIN_SHA256:
            found = _sha256(data)
            ok = found == PIN_SHA256[name]
            self.pins.append({"path": disp, "kind": "sha256", "expected": PIN_SHA256[name], "found": found,
                              "match": ok, "binding": True})
            return ok
        if two in INFO_SHA256:
            found = _sha256(data)
            self.pins.append({"path": disp, "kind": "sha256", "expected": INFO_SHA256[two], "found": found,
                              "match": found == INFO_SHA256[two], "binding": False})
            return True
        self.pins.append({"path": disp, "kind": "sha256", "expected": None, "found": _sha256(data), "match": None,
                          "binding": False})
        return True

    def refuse(self, tokens, reason: str) -> None:
        for t in tokens:
            self.values.pop(t, None)
            self.refused.setdefault(t, reason)

    def set(self, token: str, value) -> None:
        if token in self.refused:
            return
        if token in INT_TOKENS:
            value = int(value)
        elif token in STR_TOKENS:
            value = str(value)
        else:
            value = float(value)
        self.values[token] = value

    def check(self, name: str, ok) -> None:
        self.checks[name] = ok if ok == "not run" else bool(ok)

    def to_json(self) -> dict:
        return {"stage": self.name, "values": self.values, "refused": self.refused, "checks": self.checks,
                "inputs": self.inputs, "pins": self.pins, "side": self.side, "notes": self.notes,
                "extra": self.extra, "files_read": self.files_read}


# =================================================================================================================
# 4.1-4.2 the diagnostics
# =================================================================================================================
def diag_units(objs: list) -> tuple[list, list]:
    """(variant, prompt, status) per committed unit, and the problems that refuse the run (no values)."""
    units, problems, seen = [], set(), set()
    for o in objs:
        try:
            u, v, p, s = o["unit"], o["variant"], o["prompt"], o["status"]
        except (KeyError, TypeError):
            problems.add("unit record without unit, variant, prompt or status")
            continue
        if not all(isinstance(x, str) for x in (u, v, p, s)):
            problems.add("unit record field of the wrong type")
            continue
        if (v, p) in seen:
            problems.add("duplicate (variant, prompt)")
        seen.add((v, p))
        if u != f"{v}/{p}":
            problems.add("unit is not variant/prompt")
        if s not in DIAG_STATUSES:
            problems.add("unknown status")
        units.append((v, p, s))
    return units, sorted(problems)


def by_variant(units: list) -> dict:
    out = {}
    for v, p, s in units:
        e = out.setdefault(v, {"valid": 0, "failed": 0, "api_error": 0, "status": {}})
        e[s] = e.get(s, 0) + 1
        e["status"][p] = s
    return out


def _fails(status: str) -> bool:
    return status in ("failed", "api_error")


def mcnemar_counts(st12: dict, st10: dict) -> tuple[int, int, int]:
    """b: v12 fails and v10 does not; c: v10 fails and v12 does not; over the shared prompts."""
    shared = sorted(set(st12) & set(st10))
    b = sum(1 for p in shared if _fails(st12[p]) and not _fails(st10[p]))
    c = sum(1 for p in shared if _fails(st10[p]) and not _fails(st12[p]))
    return b, c, len(shared)


def mcnemar_two_sided(b: int, c: int) -> float:
    """min(1, 2 P(X <= min(b, c))), X ~ Binomial(b + c, 1/2); 1 when b + c = 0. Exact integers, one float at the end."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def diag_compute(runs: dict) -> dict:
    """runs: run id -> (units, problems) or None (missing). Returns values, refused, checks, side, extra."""
    vals, refused, checks, side, extra = {}, {}, {}, {}, {}
    a4 = ["A4.sp_glm_low_fail", "A4.sp_haiku_fail", "A4.sp_prompts"]

    def refuse(tokens, reason):
        for t in tokens:
            refused.setdefault(t, reason)

    counts_side = {}
    for run, r in runs.items():
        if r is None or r[1]:
            continue
        counts_side[run] = {v: {s: e[s] for s in DIAG_STATUSES} for v, e in sorted(by_variant(r[0]).items())}
    side["counts_by_status"] = counts_side

    r = runs.get("diag-20261021b")
    if r is None:
        refuse(a4 + ["D6.p_two"], "input missing (diag-20261021b units.jsonl)")
    elif r[1]:
        refuse(a4 + ["D6.p_two"], "unit records refused: " + r[1][0])
    else:
        bv = by_variant(r[0])
        if "v10" not in bv or "v12" not in bv:
            refuse(a4 + ["D6.p_two"], "variant v10 or v12 has no unit")
        else:
            e10, e12 = bv["v10"], bv["v12"]
            vals["A4.sp_glm_low_fail"] = e10["failed"] + e10["api_error"]
            vals["A4.sp_haiku_fail"] = e12["failed"] + e12["api_error"]
            vals["A4.sp_prompts"] = len(e12["status"])
            d3 = {p for v, p, s in r[0] if v != "v11l"}
            checks["a4_prompts_eq_d3_sample"] = len(e12["status"]) == len(d3)
            checks["a4_v10_same_prompt_set"] = set(e10["status"]) == d3
            b, c, shared = mcnemar_counts(e12["status"], e10["status"])
            vals["D6.p_two"] = mcnemar_two_sided(b, c)
            side["d6"] = {"run": "diag-20261021b", "variant": "v12", "comparator": "v10", "b": b, "c": c,
                          "shared_prompts": shared}

    sets = {}
    api = {}
    for run, var, ftok, ntok in (("diag-20261007", "v8s", "C79.luna_fail", "C79.luna_n"),
                                 ("diag-20261008h", "v9s", "C79.haiku_fail", "C79.haiku_n")):
        r = runs.get(run)
        if r is None:
            refuse([ftok, ntok], f"input missing ({run} units.jsonl)")
            continue
        if r[1]:
            refuse([ftok, ntok], "unit records refused: " + r[1][0])
            continue
        bv = by_variant(r[0])
        if var not in bv:
            refuse([ftok, ntok], f"variant {var} has no unit")
            continue
        e = bv[var]
        vals[ftok] = e["failed"]
        vals[ntok] = e["valid"] + e["failed"]
        api[f"{run}/{var}"] = e["api_error"]
        sets[var] = set(e["status"])
    if "v8s" in sets and "v9s" in sets:
        checks["c79_v9s_prompts_eq_v8s"] = sets["v8s"] == sets["v9s"]
    extra["api_error_units"] = api
    return {"values": vals, "refused": refused, "checks": checks, "side": side, "extra": extra}


def stage_diag(o, st: Stage) -> None:
    runs = {}
    for run in DIAG_RUNS:
        path = o.diag_root / run / "units.jsonl"
        try:
            data = st.read(path)
        except FileNotFoundError:
            runs[run] = None
            continue
        st.pin_file(path, data)
        runs[run] = diag_units(parse_jsonl(data))
    res = diag_compute(runs)
    for t, reason in res["refused"].items():
        st.refuse([t], reason)
    for t, v in res["values"].items():
        st.set(t, v)
    for k, v in res["checks"].items():
        st.check(k, v)
    st.side["diag"] = res["side"]
    st.extra.update(res["extra"])


# =================================================================================================================
# 4.3, 4.5 K1
# =================================================================================================================
def k1_compute(cells: list, meta: dict) -> dict:
    vals, refused, checks, side = {}, {}, {}, {}
    acc_tokens = [f"C06.acc_{n}" for n in SIM_NS] + [f"C06.acc_{n}_se" for n in SIM_NS]
    stored_tokens = acc_tokens + ["C06.cell_max", "C06.cell_min"]
    params = meta.get("params") or {}
    complete = meta.get("complete") is True
    checks["k1_complete"] = complete
    sessions = meta.get("sessions") or []
    exits_ok = bool(sessions) and all(isinstance(s, dict) and s.get("exit_reason") == "completed" for s in sessions)
    insts, ns = params.get("instances"), params.get("ns")
    parsed, struct_ok = [], True
    for c in cells:
        try:
            inst, n, m, se = c["instance"], c["n"], c["acc_mean"], c["acc_se"]
        except (KeyError, TypeError):
            struct_ok = False
            continue
        if not (isinstance(inst, str) and _is_int(n) and _is_num(m) and _is_num(se)):
            struct_ok = False
            continue
        parsed.append((inst, n, float(m), float(se)))
    if not (isinstance(insts, list) and isinstance(ns, list)):
        struct_ok = False
    else:
        keys = [(i, n) for i, n, _, _ in parsed]
        want = {(i, n) for i in insts for n in ns}
        if len(keys) != len(set(keys)) or set(keys) != want or len(keys) != len(insts) * len(ns):
            struct_ok = False
    struct_ok = struct_ok and complete and exits_ok
    checks["k1_structure"] = struct_ok
    if not struct_ok:
        for t in stored_tokens:
            refused[t] = "K1 cells or run record fail the structure check (cells = instances x ns, complete, " \
                         "every session completed)"
    else:
        for n in SIM_NS:
            sub = [(m, se) for i, nn, m, se in parsed if nn == n]
            if not sub:
                refused[f"C06.acc_{n}"] = refused[f"C06.acc_{n}_se"] = "no K1 cell at this n"
                continue
            if any(se <= 0 for _, se in sub):
                refused[f"C06.acc_{n}"] = refused[f"C06.acc_{n}_se"] = "a K1 cell has acc_se <= 0"
                continue
            w = [1.0 / (se * se) for _, se in sub]
            sw = math.fsum(w)
            vals[f"C06.acc_{n}"] = math.fsum(wi * m for wi, (m, _) in zip(w, sub)) / sw
            vals[f"C06.acc_{n}_se"] = 1.0 / math.sqrt(sw)
        imax = max(range(len(parsed)), key=lambda k: (parsed[k][2], -k))
        imin = min(range(len(parsed)), key=lambda k: (parsed[k][2], k))
        vals["C06.cell_max"] = parsed[imax][2]
        vals["C06.cell_min"] = parsed[imin][2]
        side["argmax"] = {"instance": parsed[imax][0], "n": parsed[imax][1]}
        side["argmin"] = {"instance": parsed[imin][0], "n": parsed[imin][1]}
    rpc = params.get("runs_per_cell")
    if _is_int(rpc):
        vals["C06.runs"] = rpc
    else:
        refused["C06.runs"] = "params.runs_per_cell is not an integer"
    return {"values": vals, "refused": refused, "checks": checks, "side": side}


def plan_min_salted_runs(plan_text: str):
    """The number in PLAN.md:538's "at least ... salted runs per n" (None when not found or not a number)."""
    pat = re.compile(r"at least\s+(\S+)\s+salted runs per n")
    lines = plan_text.split("\n")
    m = pat.search(lines[537]) if len(lines) > 537 else None
    where = "PLAN.md:538"
    if m is None:
        m = pat.search(plan_text)
        where = "PLAN.md (whole text)"
    if m is None:
        return None, where
    try:
        return int(m.group(1).replace(",", "")), where
    except ValueError:
        return None, where


def stage_k1(o, st: Stage) -> None:
    cells_p, meta_p = o.k1_run / "cells.jsonl", o.k1_run / "meta.json"
    try:
        cd = st.read(cells_p)
        md = st.read(meta_p)
    except FileNotFoundError:
        st.refuse([t for t in TOKENS if t.startswith("C06.") and not t.startswith("C06.sim")], "input missing (K1 run)")
        return
    st.pin_file(cells_p, cd)
    st.pin_file(meta_p, md)
    res = k1_compute(parse_jsonl(cd), json.loads(md.decode("utf-8")))
    for t, reason in res["refused"].items():
        st.refuse([t], reason)
    for t, v in res["values"].items():
        st.set(t, v)
    for k, v in res["checks"].items():
        st.check(k, v)
    st.side["k1"] = res["side"]
    plan_p = REPO_ROOT / "PLAN.md"
    plan = st.read(plan_p).decode("utf-8")
    least, where = plan_min_salted_runs(plan)
    st.extra["plan_min_source"] = where
    if "C06.runs" in st.values and least is not None:
        st.check("c06_runs_ge_plan_min", st.values["C06.runs"] >= least)
    else:
        st.check("c06_runs_ge_plan_min", "not run")


# =================================================================================================================
# 4.4 the C1-acc simulation
# =================================================================================================================
def sim_rng(n: int) -> np.random.Generator:
    parts = [SIM_SEED_ROOT] + [zlib.crc32(p.encode("utf-8")) for p in SIM_SEED_PARTS] + [
        zlib.crc32(str(n).encode("utf-8"))]
    return np.random.default_rng(np.random.SeedSequence(parts))


def sim_seed_string(n: int) -> str:
    return "/".join([str(SIM_SEED_ROOT), *SIM_SEED_PARTS, str(n)])


def round4_weight(count: int, n: int):
    """A probe's accuracy count/n rounded to 4 significant digits as format(a, ".4g") does; returns the integer
    weight 10^4 (rounded a - 1/2) when rounded a > 1/2 (kept), else None."""
    a = count / n
    s = format(a, ".4g")
    if not float(s) > 0.5:
        return None
    k = Decimal(s) * 10000
    ki = int(k)
    if Decimal(ki) != k:
        raise ArithmeticError("a kept probe's rounded accuracy is not a multiple of 1e-4")
    return ki - 5000


def vote_correct(y: np.ndarray, P: np.ndarray) -> int:
    """Rows where the accuracy-weighted vote of the kept probes equals y. y: (n,) 0/1; P: (q, n) 0/1.
    Weights are compared exactly (integers in units of 1e-4); a tie, or no kept probe, votes class 0."""
    n = y.shape[0]
    counts = (P == y[None, :]).sum(axis=1)
    keep, w = [], []
    for q, cnt in enumerate(counts.tolist()):
        wq = round4_weight(int(cnt), n)
        if wq is not None:
            keep.append(q)
            w.append(wq)
    if not keep:
        vote = np.zeros(n, dtype=np.int8)
    else:
        s1 = np.asarray(w, dtype=np.float64) @ P[keep].astype(np.float64)  # integer-valued, exact
        vote = (2.0 * s1 > float(sum(w))).astype(np.int8)
    return int(np.count_nonzero(vote == y))


def sim_runs(n: int, R: int, rng: np.random.Generator) -> list[float]:
    """R runs at size n, drawn in sequence: per run the labels y (n) then the 99 probes (99 x n), each
    rng.integers(0, 2, dtype=int8). Returns each run's optimism in SU."""
    out = []
    unit = math.sqrt(0.5 * 0.5) / math.sqrt(n)
    for _ in range(R):
        y = rng.integers(0, 2, size=n, dtype=np.int8)
        P = rng.integers(0, 2, size=(SIM_PROBES, n), dtype=np.int8)
        v = vote_correct(y, P) / n
        out.append((v - 0.5) / unit)
    return out


def stage_sim(o, st: Stage) -> None:
    R = int(o.sim_runs)
    side = {}
    for n in SIM_NS:
        su = sim_runs(n, R, sim_rng(n))
        mean = math.fsum(su) / R
        sd = math.sqrt(math.fsum((x - mean) ** 2 for x in su) / (R - 1)) if R > 1 else float("nan")
        se = sd / math.sqrt(R)
        st.set(f"C06.sim_{n}", mean)
        st.set(f"C06.sim_{n}_se", se)
        st.extra.setdefault("se", {})[f"C06.sim_{n}"] = se
        st.extra["se"][f"C06.sim_{n}_se"] = se / math.sqrt(2 * (R - 1))
        side[str(n)] = {"R": R, "mean": mean, "sd": sd, "seed_string": sim_seed_string(n),
                        "draw_order": "per run: y = integers(0, 2, n, int8), then probes = integers(0, 2, (99, n), "
                                      "int8); runs in sequence from one generator per n"}
    st.side["sim"] = side


# =================================================================================================================
# 4.7 the loop sample
# =================================================================================================================
def loop_sample(cells: dict, seed: str) -> set:
    """cells: (instance_id, n) -> {draw: [loop ids]}. The D12 rule: per cell, draws ordered by the hex sha256 of
    "<seed>|<instance>|<n>|<draw>", the first floor(D/2) taken, one more when D is odd and the last hex digit of
    sha256("<seed>|cell|<instance>|<n>") is odd."""
    taken = set()
    for (inst, n), draws in cells.items():
        D = len(draws)
        order = sorted(draws, key=lambda d: (
            hashlib.sha256(f"{seed}|{inst}|{int(n)}|{int(d)}".encode("utf-8")).hexdigest(), d))
        k = D // 2
        if D % 2 == 1:
            last = hashlib.sha256(f"{seed}|cell|{inst}|{int(n)}".encode("utf-8")).hexdigest()[-1]
            if int(last, 16) % 2 == 1:
                k += 1
        for d in order[:k]:
            taken.update(draws[d])
    return taken


def share_string(sampled: int, total: int) -> tuple[str, bool]:
    frac = Fraction(100 * sampled, total)
    if frac.denominator == 1:
        return f"{frac.numerator}%", False
    return f"{round(frac)}%", True


def prereg_share(text: str):
    m = re.search(r"one fixed\s+(\S+?)\s*%\s+sample of whole F1 loops", text)
    if not m:
        return None
    try:
        return Fraction(m.group(1))
    except (ValueError, ZeroDivisionError):
        return None


def stage_sample(o, st: Stage) -> None:
    tok = "C48.sample_share"
    path = o.design_config
    try:
        data = st.read(path)
    except FileNotFoundError:
        st.refuse([tok], "input missing (design config)")
        return
    if not st.pin_file(path, data):
        st.refuse([tok], "pin mismatch (design config)")
        return
    from bottomless.draws import N_DRAWS
    from harness.config import load_config

    cfg = load_config(path)
    st.check("c48_config_sha256_attr", cfg.sha256 == _sha256(data))
    grid = [s for s in cfg.loops if s.arm == "F1" and s.proposer.kind == "llm"]
    st.extra["loops_listed"] = len(cfg.loops)
    st.extra["grid_loops"] = len(grid)
    st.check("c48_all_listed_loops_in_grid", len(grid) == len(cfg.loops))
    want = set(range(N_DRAWS["main"]))
    cells = {}
    ok = True
    for s in grid:
        if s.namespace != "main":
            ok = False
        cells.setdefault((s.instance_id, int(s.n_val)), {}).setdefault(int(s.draw), []).append(s.loop_id)
    if not grid or not ok or any(set(d) != want for d in cells.values()):
        st.refuse([tok], "design grid: a cell lacks a draw of the main namespace, or a loop is not main")
        return
    sampled = loop_sample(cells, LOOP_SAMPLE_SEED)
    grid_ids = {s.loop_id for s in grid}
    value, rounded = share_string(len(sampled), len(grid_ids))
    st.set(tok, value)
    if rounded:
        st.notes[tok] = "100 x share is not an integer; rounded half to even"
    ids_hash = _sha256("\n".join(sorted(sampled)).encode("utf-8"))
    st.pins.append({"path": "(sampled loop ids, sorted, LF-joined)", "kind": "sha256", "expected": SAMPLED_IDS_SHA256,
                    "found": ids_hash, "match": ids_hash == SAMPLED_IDS_SHA256, "binding": False})
    st.check("c48_sampled_ids_sha256", ids_hash == SAMPLED_IDS_SHA256)
    if o.edits_sample is not None:
        try:
            ed = json.loads(st.read(o.edits_sample).decode("utf-8"))
            st.check("c48_edits_sample", sorted(ed.get("loops") or []) == sorted(sampled))
        except FileNotFoundError:
            st.check("c48_edits_sample", "not run")
    else:
        st.check("c48_edits_sample", "not run")
    prereg = st.read(REPO_ROOT / "PREREG.md").decode("utf-8")
    pct = prereg_share(prereg)
    if pct is None:
        st.check("c48_prereg_share", "not run")
    else:
        st.check("c48_prereg_share", pct == Fraction(value[:-1]))
    st.side["sample"] = {"sampled_ids_sha256": ids_hash, "sampled": len(sampled), "grid": len(grid_ids)}


# =================================================================================================================
# 4.8 the anchor's criterion 4
# =================================================================================================================
def ref_lookup(pairs: list, namespace: str, instance_id: str, draw: int, card_hash: str) -> dict:
    """docs/rederive/loops.md 4.10 steps 1-5."""
    cand = [p for p in pairs if p.get("namespace") == namespace and p.get("instance_id") == instance_id
            and p.get("draw") == draw and p.get("status") != "pending"]
    if not cand:
        return {"status": "pending"}
    kept = [p for p in cand if p.get("card_hash") == card_hash]
    if not kept:
        return {"status": "card mismatch", "source": cand[0].get("_source")}
    distinct = {(repr(p.get("R_ref")), repr(p.get("T_start"))) for p in kept}
    if len(distinct) > 1:
        return {"status": "ambiguous", "sources": [p.get("_source") for p in kept]}
    p = kept[0]
    if p.get("R_ref") is None:
        return {"status": "no reference", "source": p.get("_source"), "why": p.get("status")}
    out = {"status": "ok", "source": p.get("_source")}
    for k in ("R_ref", "R_ref_se", "R_ref_sandbox", "ref_matches_host", "ref_entry", "T_start", "T_start_se",
              "headroom", "n_private"):
        out[k] = p.get(k)
    return out


def criterion4(R_ref: float, T_anchor: float, T_start: float):
    """(R_ref - T_anchor) / (T_start - R_ref); None (undefined) when the headroom is not positive."""
    h = T_start - R_ref
    if not h > 0:
        return None
    return (R_ref - T_anchor) / h


def stage_anchor(o, st: Stage) -> None:
    tokens = list(R33_IDS.values())
    lines, part_ok, missing = [], {}, []
    for p in o.anchor_parts:
        try:
            data = st.read(p)
        except FileNotFoundError:
            missing.append(Path(p).name)
            continue
        part_ok[Path(p).name] = st.pin_file(p, data)
        for obj in parse_jsonl(data):
            lines.append((Path(p).name, obj))
    ref_dir = o.ref_root / REF_RUN
    pairs, pairs_ok, n_main = [], True, 0
    for f in sorted(ref_dir.glob("pairs-*.jsonl")):
        data = st.read(f)
        ok = st.pin_file(f, data)
        if f.name.startswith("pairs-main-"):
            n_main += 1
            pairs_ok = pairs_ok and ok
        for obj in parse_jsonl(data):
            obj["_source"] = f"{REF_RUN}/{f.name}"
            pairs.append(obj)
    if n_main == 0:
        pairs_ok = False
    bad = any(not isinstance(obj, dict) or obj.get("namespace") != "main" or not _is_int(obj.get("draw"))
              or obj.get("draw") != 0 for _, obj in lines)
    ids = Counter(obj.get("instance_id") for _, obj in lines if isinstance(obj, dict))
    dup = any(c > 1 for c in ids.values())
    if bad or dup:
        st.refuse(tokens, "anchor parts: a line not on (main, draw 0), or an instance in more than one line")
    side = []
    found = set()
    for part, obj in lines:
        inst = obj.get("instance_id")
        found.add(inst)
        entry = {"instance_id": inst, "part": part}
        card = None
        card_pin_ok = True
        card_path = o.instances_dir / f"{inst}.json"
        try:
            cdata = st.read(card_path)
            card_pin_ok = st.pin_file(card_path, cdata)
            card = json.loads(cdata.decode("utf-8"))
        except FileNotFoundError:
            pass
        card_hash = None
        card_self_ok = None
        if card is not None:
            card_hash = ((card.get("meta") or {}).get("admission") or {}).get("card_hash")
            from bottomless.scm import Instance

            card_self_ok = Instance.from_card(card).card_hash() == card_hash
            st.check(f"r33_card_hash_self.{inst}", card_self_ok)
        part_card_ok = card_hash is not None and obj.get("card_hash") == card_hash
        st.check(f"r33_part_card_hash.{inst}", part_card_ok)
        look = ref_lookup(pairs, "main", inst, 0, card_hash) if card_hash is not None else {"status": "no card"}
        entry["pair_status"] = look["status"]
        if look["status"] == "ok":
            xok = obj.get("R_ref") == look["R_ref"] and obj.get("T_start") == look["T_start"]
            st.check(f"r33_part_eq_pair.{inst}", xok)
            entry["part_eq_pair"] = xok
        else:
            entry["part_eq_pair"] = "not run"
        side.append(entry)
        tok = R33_IDS.get(inst)
        if tok is None or tok in st.refused:
            continue
        if not part_ok.get(part, True):
            st.refuse([tok], "pin mismatch (anchor part)")
        elif card is None:
            st.refuse([tok], "input missing (instance card)")
        elif not card_pin_ok:
            st.refuse([tok], "pin mismatch (instance card)")
        elif not pairs_ok:
            st.refuse([tok], "pin mismatch or missing file (ref-hpo main pairs)")
        elif not card_self_ok:
            st.refuse([tok], "card hash of the card does not equal meta.admission.card_hash")
        elif not part_card_ok:
            st.refuse([tok], "anchor line card_hash does not equal the card's")
        elif look["status"] != "ok":
            st.refuse([tok], f"reference pair status: {look['status']}")
        elif not (_is_num(obj.get("T_anchor")) and _is_num(look["R_ref"]) and _is_num(look["T_start"])):
            st.refuse([tok], "T_anchor, R_ref or T_start is not a number")
        else:
            q = criterion4(float(look["R_ref"]), float(obj["T_anchor"]), float(look["T_start"]))
            if q is None:
                st.refuse([tok], "headroom not positive")
            else:
                st.set(tok, q)
                st.notes[tok] = f"T_anchor from {part}"
    for inst, tok in R33_IDS.items():
        if inst not in found and tok not in st.refused:
            reason = "not in any anchor part"
            if missing:
                reason += " (missing part file: " + ", ".join(missing) + ")"
            st.refuse([tok], reason)
    st.side["anchor"] = side


# =================================================================================================================
# 4.9-4.10 the PIT checks
# =================================================================================================================
def ks_uniform(u: np.ndarray) -> tuple[float, float]:
    """One-sample KS distance against U(0, 1) and its exact two-sided p (scipy.stats.kstwo.sf)."""
    x = np.sort(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0))
    N = x.size
    i = np.arange(1, N + 1, dtype=np.float64)
    D = max(float(np.max(i / N - x)), float(np.max(x - (i - 1) / N)))
    return D, float(stats.kstwo.sf(D, N))


def stage_pit_g0(o, st: Stage) -> None:
    tok = "S3.pit_min_p"
    cp, mp = o.oracle_g0_run / "cells.jsonl", o.oracle_g0_run / "meta.json"
    try:
        cd, md = st.read(cp), st.read(mp)
    except FileNotFoundError:
        st.refuse([tok], "input missing (oracle-g0 run)")
        return
    st.pin_file(cp, cd)
    st.pin_file(mp, md)
    cells = parse_jsonl(cd)
    meta = json.loads(md.decode("utf-8"))
    params = meta.get("params") or {}
    insts, n_pit = params.get("instances"), params.get("n_pit")
    st.check("g0_complete", meta.get("complete") is True)
    parsed, ok = [], isinstance(insts, list) and _is_int(n_pit)
    for c in cells:
        try:
            parsed.append((c["instance"], c["pit_n"], float(c["pit_ks_stat"]), float(c["pit_ks_p"])))
        except (KeyError, TypeError, ValueError):
            ok = False
    if ok:
        ids = [p[0] for p in parsed]
        ok = (len(ids) == len(set(ids)) and set(ids) == set(insts) and len(ids) == len(insts)
              and all(_is_int(p[1]) and p[1] == n_pit for p in parsed))
    st.check("g0_structure", ok)
    if not ok:
        st.refuse([tok], "G0 cells are not exactly the run's instances with pit_n = params.n_pit")
        return
    k = min(range(len(parsed)), key=lambda j: (parsed[j][3], j))
    st.set(tok, parsed[k][3])
    rech = {}
    for inst, n, D, p in parsed:
        rp = float(stats.kstwo.sf(D, n))
        rech[inst] = abs(rp - p) <= 1e-9 * max(1.0, p)
    st.check("s3_pit_ks_p_recomputed", all(rech.values()))
    st.side["pit"] = {"g0_argmin_instance": parsed[k][0], "g0_p_recomputed_per_cell": rech}


def _pit_card(o, st: Stage):
    path = o.instances_dir / f"{o.pit_instance}.json"
    data = st.read(path)
    ok = st.pin_file(path, data)
    card = json.loads(data.decode("utf-8"))
    return card, ok


def stage_pit_set(o, st: Stage, k: int, work: Path) -> None:
    from threadpoolctl import threadpool_limits

    from bottomless.oracle import Oracle, QuadConfig
    from bottomless.scm import Instance
    from bottomless.seeds import PUBLIC_TEST_KEY, rng

    try:
        card, pin_ok = _pit_card(o, st)
    except FileNotFoundError:
        st.extra["set"] = {"k": k, "refused": "input missing (PIT card)"}
        return
    inst = Instance.from_card(card)
    hash_ok = inst.card_hash() == ((card.get("meta") or {}).get("admission") or {}).get("card_hash")
    if not pin_ok or not hash_ok:
        st.extra["set"] = {"k": k, "refused": "pin mismatch (PIT card)" if not pin_ok else "card hash mismatch"}
        return
    rows = inst.sample(int(o.pit_rows), rng(PUBLIC_TEST_KEY, "pit-diag", o.pit_instance, str(k)))
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        post = Oracle(inst).posterior(rows.X, breaks=rows.Z[:, inst.target][:, None])
    u = np.ascontiguousarray(post.cdf[:, 0], dtype=np.float64)
    over = int(np.count_nonzero(~(post.err <= QuadConfig().error_budget)))
    finite = bool(np.all(np.isfinite(u)))
    npy = work / f"pit-set-{k}.npy"
    tmp = npy.with_name(npy.name + ".tmp.npy")
    np.save(tmp, u)
    os.replace(tmp, npy)
    rec = {"k": k, "N_k": int(u.size), "over_budget": over, "finite": finite,
           "sha256_u": _sha256(u.astype("<f8").tobytes()), "mean_u": float(np.mean(u)) if finite else None}
    if finite:
        D, p = ks_uniform(u)
        rec["D_k"], rec["p_k"] = D, p
    st.extra["set"] = rec


def stage_pit_recheck(o, st: Stage, work: Path) -> None:
    toks = ["S3.pit_recheck_rows", "S3.pit_recheck_p"]
    sets, us = [], []
    for k in range(int(o.pit_sets)):
        w = json.loads((work / f"pit-recheck-{k}.json").read_text(encoding="utf-8"))
        rec = w["extra"].get("set") or {}
        sets.append(rec)
        if "refused" in rec:
            st.refuse(toks, rec["refused"])
            continue
        u = np.load(work / f"pit-set-{k}.npy")
        if _sha256(np.ascontiguousarray(u, dtype="<f8").tobytes()) != rec["sha256_u"]:
            st.refuse(toks, "a PIT set file does not match its recorded hash")
            continue
        if not rec["finite"]:
            st.refuse(toks, "a PIT value is not finite")
            continue
        us.append(u)
    st.side["pit_sets"] = sets
    if any(t in st.refused for t in toks) or not us:
        if not us:
            st.refuse(toks, "no PIT set")
        return
    u = np.concatenate(us)
    D, p = ks_uniform(u)
    st.set("S3.pit_recheck_rows", int(u.size))
    st.set("S3.pit_recheck_p", p)
    st.side["pit_recheck"] = {"instance": o.pit_instance, "sets": int(o.pit_sets), "rows_per_set": int(o.pit_rows),
                              "N": int(u.size), "D": D, "p": p}


# =================================================================================================================
# 4.11 the pre-screen
# =================================================================================================================
def prescreen_compute(rows: list) -> dict:
    vals, refused, checks = {}, {}, {}
    toks = ["S3.prescreen.candidates", "S3.prescreen.admit"]
    try:
        subset = [r for r in rows if r["metric"] == "log_loss" and r["starter"] == "logistic"]
    except KeyError:
        return {"values": {}, "refused": {t: "pre-screen table lacks metric or starter" for t in toks},
                "checks": {}}
    ids = [r.get("candidate_id") for r in subset]
    if len(ids) != len(set(ids)):
        return {"values": {}, "refused": {t: "a candidate_id occurs twice in the subset" for t in toks},
                "checks": {}}
    if not subset:
        return {"values": {}, "refused": {t: "empty subset" for t in toks}, "checks": {}}
    admitted = 0
    mc_ok, h_ok = True, True
    try:
        for r in subset:
            head, h, mc = num(r["headroom"]), num(r["h_over_se_paired"]), num(r["max_closure"])
            hh = h
            if head is not None and head <= 0:
                hh = 0.0
            rule1 = hh is not None and hh >= 5
            rule2 = mc is not None and mc <= 0.6
            admitted += int(rule1 and rule2)
            three = [num(r[c]) for c in ("closure_hgb_default", "closure_rf_default", "closure_mlp_default")]
            present = [v for v in three if v is not None]
            if not present:
                mc_ok = mc_ok and mc is None
            else:
                m = max(present)
                mc_ok = mc_ok and mc is not None and abs(mc - m) <= 1e-6 + 1e-6 * abs(m)
            se = num(r["se2000_paired"])
            if head is not None and se is not None and head > 0 and se > 0:
                ratio = head / se
                h_ok = h_ok and h is not None and math.isfinite(h) and abs(h - ratio) <= 1e-4 * abs(ratio)
    except (KeyError, ValueError):
        return {"values": {}, "refused": {t: "pre-screen table: a column is missing or a number is unparsable"
                                          for t in toks}, "checks": {}}
    vals["S3.prescreen.candidates"] = len(set(ids))
    vals["S3.prescreen.admit"] = admitted / len(subset)
    checks["prescreen_max_closure"] = mc_ok
    checks["prescreen_h_over_se"] = h_ok
    return {"values": vals, "refused": refused, "checks": checks}


def stage_prescreen(o, st: Stage) -> None:
    try:
        data = st.read(o.prescreen_csv)
    except FileNotFoundError:
        st.refuse(["S3.prescreen.candidates", "S3.prescreen.admit"], "input missing (pre-screen table)")
        return
    st.pin_file(o.prescreen_csv, data)
    res = prescreen_compute(parse_csv(data))
    for t, reason in res["refused"].items():
        st.refuse([t], reason)
    for t, v in res["values"].items():
        st.set(t, v)
    for k, v in res["checks"].items():
        st.check(k, v)


# =================================================================================================================
# 4.12 the admitted cards
# =================================================================================================================
def family_maxima(closures: dict, family_fn) -> dict:
    """Per family, the largest non-null closure over recipes mapped by family_fn (starter, linear, combined and
    refused names skipped)."""
    out = {}
    for name, v in closures.items():
        if name == "starter" or v is None:
            continue
        try:
            fam = family_fn(name)
        except ValueError:
            continue
        if fam in ("linear", "combined"):
            continue
        v = float(v)
        if math.isnan(v):
            continue
        out[fam] = max(out.get(fam, -math.inf), v)
    return out


def admission_closures(rows: list, ids, family_fn) -> dict:
    """T1.closure.<id> from the stored per-family closures; the per-id cross-checks."""
    vals, refused, checks = {}, {}, {}
    by_id = {}
    for r in rows:
        by_id.setdefault(r.get("candidate_id"), []).append(r)
    for cid in ids:
        tok = f"T1.closure.{cid}"
        rs = by_id.get(cid, [])
        if not rs:
            refused[tok] = "no admission row for this id"
            continue
        if len(rs) > 1:
            refused[tok] = "more than one admission row for this id"
            continue
        r = rs[0]
        if r.get("admitted") != "True":
            refused[tok] = "the row is not admitted"
            continue
        try:
            fams = {c: num(r[c]) for c in FAM_COLS}
        except (KeyError, ValueError):
            refused[tok] = "a family column is missing or unparsable"
            continue
        present = [v for v in fams.values() if v is not None]
        if not present:
            refused[tok] = "every family closure is missing"
            continue
        value = max(present)
        vals[tok] = value
        try:
            msf = num(r.get("max_single_family_closure"))
            checks[f"t1_closure_eq_max_single.{cid}"] = msf is not None and abs(value - msf) <= 1e-6
        except ValueError:
            checks[f"t1_closure_eq_max_single.{cid}"] = False
        try:
            derived = family_maxima(json.loads(r.get("closures_json") or "{}"), family_fn)
            ok = True
            for c in FAM_COLS:
                fam = c[len("fam_"):]
                a, b = fams[c], derived.get(fam)
                if a is None or b is None:
                    ok = ok and a is None and b is None
                else:
                    ok = ok and abs(a - b) <= 5e-5 + 1e-6
            checks[f"t1_closures_json.{cid}"] = ok
        except (ValueError, TypeError, AttributeError):
            checks[f"t1_closures_json.{cid}"] = False
    return {"values": vals, "refused": refused, "checks": checks}


def stage_admission(o, st: Stage) -> None:
    from bottomless.references import family_v3
    from bottomless.scm import Instance

    ctoks = [f"T1.closure.{i}" for i in T1_IDS]
    ntoks = ["T1.nodes_max", "T1.nodes_min"]
    try:
        data = st.read(o.admission_csv)
    except FileNotFoundError:
        st.refuse(ctoks + ntoks, "input missing (admission table)")
        return
    st.pin_file(o.admission_csv, data)
    rows = parse_csv(data)
    if any(r.get("admitted") not in ("True", "False") for r in rows):
        st.refuse(ctoks + ntoks, "admitted column is not True/False")
        return
    adm = [r for r in rows if r.get("admitted") == "True"]
    res = admission_closures(rows, T1_IDS, family_v3)
    for t, reason in res["refused"].items():
        st.refuse([t], reason)
    for t, v in res["values"].items():
        st.set(t, v)
    for k, v in res["checks"].items():
        st.check(k, v)
    adm_pairs = {(r.get("candidate_id"), r.get("card_hash")) for r in adm}
    try:
        mdata = st.read(o.admission_meta)
        st.pin_file(o.admission_meta, mdata)
        meta = json.loads(mdata.decode("utf-8"))
        meta_pairs = {(m.get("id"), m.get("card_hash")) for m in (meta.get("admitted") or [])}
        st.check("t1_admitted_eq_meta", adm_pairs == meta_pairs and len(meta.get("admitted") or []) == len(adm))
    except FileNotFoundError:
        st.check("t1_admitted_eq_meta", "not run")
    cards, card_pins_ok = {}, True
    for path in sorted(o.instances_dir.glob("pool-*.json")):
        cdata = st.read(path)
        ok = st.pin_file(path, cdata)
        card = json.loads(cdata.decode("utf-8"))
        cards[card.get("instance_id")] = (card, ok)
    card_pairs = {(cid, ((c.get("meta") or {}).get("admission") or {}).get("card_hash")) for cid, (c, _) in
                  cards.items()}
    st.check("t1_admitted_eq_cards", adm_pairs == card_pairs)
    nodes, n_ok, d_ok, missing = [], True, True, False
    for r in adm:
        cid = r.get("candidate_id")
        if cid not in cards:
            missing = True
            continue
        card, ok = cards[cid]
        card_pins_ok = card_pins_ok and ok
        nn = len(card["nodes"])
        nodes.append(nn)
        try:
            n_ok = n_ok and int(r.get("n_nodes")) == nn
        except (TypeError, ValueError):
            n_ok = False
        d_ok = d_ok and Instance.from_card(card).d == nn
    st.check("t1_nodes_eq_n_nodes", n_ok)
    st.check("t1_nodes_eq_d", d_ok)
    if missing:
        st.refuse(ntoks, "an admitted card is missing from the instances folder")
    elif not card_pins_ok:
        st.refuse(ntoks, "pin mismatch (an admitted card)")
    elif not nodes:
        st.refuse(ntoks, "no admitted card")
    else:
        st.set("T1.nodes_max", max(nodes))
        st.set("T1.nodes_min", min(nodes))


# =================================================================================================================
# 4.13 the real datasets
# =================================================================================================================
def split_fields(s: str) -> list[str]:
    """Fields of one line: commas outside quotes split; a quote opens only at the start of a field (after blanks);
    a backslash escapes inside quotes; each field trimmed and unquoted."""
    out = []
    i, n = 0, len(s)
    while True:
        while i < n and s[i] in " \t":
            i += 1
        if i < n and s[i] in "'\"":
            q = s[i]
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise ArffError("unterminated quote")
                ch = s[i]
                if ch == "\\" and i + 1 < n:
                    buf.append(s[i + 1])
                    i += 2
                    continue
                if ch == q:
                    i += 1
                    break
                buf.append(ch)
                i += 1
            while i < n and s[i] in " \t":
                i += 1
            if i < n and s[i] != ",":
                raise ArffError("text after a closing quote")
            out.append("".join(buf))
        else:
            j = s.find(",", i)
            if j < 0:
                j = n
            out.append(s[i:j].strip())
            i = j
        if i >= n:
            return out
        i += 1


def _attribute(rest: str) -> tuple[str, str]:
    rest = rest.strip()
    if not rest:
        raise ArffError("attribute line without a name")
    if rest[0] in "'\"":
        q, i, buf = rest[0], 1, []
        while True:
            if i >= len(rest):
                raise ArffError("unterminated attribute name")
            ch = rest[i]
            if ch == "\\" and i + 1 < len(rest):
                buf.append(rest[i + 1])
                i += 2
                continue
            if ch == q:
                i += 1
                break
            buf.append(ch)
            i += 1
        return "".join(buf), rest[i:].strip()
    m = re.match(r"([^\s{]+)\s*(.*)$", rest)
    if not m:
        raise ArffError("attribute line without a type")
    return m.group(1), m.group(2).strip()


def parse_arff(text: str) -> dict:
    """Dense ARFF: names, kinds (0 numeric, 1 nominal), declared nominal values, and an (N, attributes) float64
    matrix of codes (numeric value, nominal declared index, NaN for missing)."""
    names, kinds, declared, convs = [], [], [], []
    lines = text.split("\n")
    pos = 0
    in_data = False
    while pos < len(lines):
        s = lines[pos].strip()
        pos += 1
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if low.startswith("@relation") and (len(s) == 9 or s[9] in " \t"):
            continue
        if low.startswith("@attribute") and len(s) > 10 and s[10] in " \t":
            name, typ = _attribute(s[10:])
            tl = typ.lower()
            if tl in ("numeric", "real", "integer"):
                names.append(name)
                kinds.append(0)
                declared.append(None)
                convs.append(float)
            elif typ.startswith("{") and typ.endswith("}"):
                vals = split_fields(typ[1:-1])
                mp = {}
                for j, v in enumerate(vals):
                    mp.setdefault(v, j)
                names.append(name)
                kinds.append(1)
                declared.append(vals)
                convs.append(mp.__getitem__)
            else:
                raise ArffError("unsupported attribute type")
            continue
        if low.startswith("@data") and (len(s) == 5 or s[5] in " \t"):
            in_data = True
            break
        raise ArffError("unexpected header line")
    if not in_data:
        raise ArffError("no @data section")
    natt = len(names)
    if natt == 0:
        raise ArffError("no attribute")
    buf = array("d")
    nan = float("nan")
    rows = 0
    for line in lines[pos:]:
        s = line.strip()
        if not s or s[0] == "%":
            continue
        if s[0] == "{":
            raise ArffError("sparse data row")
        if "'" in s or '"' in s:
            fields = split_fields(s)
        else:
            fields = [t.strip() for t in s.split(",")]
        if len(fields) != natt:
            raise ArffError("data row with the wrong number of fields")
        try:
            if "?" in fields:
                buf.extend([nan if t == "?" else c(t) for c, t in zip(convs, fields)])
            else:
                buf.extend([c(t) for c, t in zip(convs, fields)])
        except ValueError:
            raise ArffError("a numeric field is not a number") from None
        except KeyError:
            raise ArffError("a nominal field is not a declared value") from None
        rows += 1
    M = np.frombuffer(buf, dtype=np.float64).reshape(rows, natt) if rows else np.zeros((0, natt))
    return {"names": names, "kinds": kinds, "declared": declared, "codes": M, "rows": rows}


def _distinct_rows(A: np.ndarray) -> int:
    A = np.ascontiguousarray(A, dtype=np.float64)
    if A.shape[0] == 0:
        return 0
    v = A.view(np.dtype((np.void, A.dtype.itemsize * A.shape[1]))).ravel()
    return int(np.unique(v).size)


def _canonical(F: np.ndarray) -> np.ndarray:
    F = np.array(F, dtype=np.float64, copy=True)
    F[np.isnan(F)] = np.float64("nan")
    F[F == 0.0] = 0.0
    return F


def real_counts(arff: dict, target: str, positive) -> dict:
    """rows_raw, rows_task, rows_dedup (features plus the task label; NaN equal, -0.0 equal to 0.0), the raw-label
    alternative, and the feature vectors seen with both task labels."""
    names = arff["names"]
    if names.count(target) != 1:
        raise ArffError("target attribute missing or not unique")
    j = names.index(target)
    M = arff["codes"]
    codes = M[:, j]
    if np.any(np.isnan(codes)):
        raise ArffError("missing target label")
    if positive is None:
        vals, cnt = np.unique(codes, return_counts=True)
        top = cnt.max()
        if int(np.count_nonzero(cnt == top)) > 1:
            raise ArffError("tie for the most frequent label")
        pos = vals[int(np.argmax(cnt))]
    elif arff["kinds"][j] == 1:
        decl = arff["declared"][j]
        if positive not in decl:
            raise ArffError("positive label is not a declared value")
        pos = float(decl.index(positive))
    else:
        pos = float(positive)
    y = (codes == pos).astype(np.float64)
    F = _canonical(np.delete(M, j, axis=1))
    N, p = F.shape
    A = np.empty((N, p + 1), dtype=np.float64)
    A[:, :p] = F
    A[:, p] = y
    rows_dedup = _distinct_rows(A)
    A[:, p] = _canonical(codes)
    rows_dedup_raw = _distinct_rows(A)
    del A
    distinct_features = _distinct_rows(F)
    return {"rows_raw": int(N), "rows_task": int(y.size), "rows_dedup": rows_dedup,
            "rows_dedup_raw_label": rows_dedup_raw, "features_with_both_labels": rows_dedup - distinct_features}


def stage_real(o, st: Stage, name: str) -> None:
    _, oid, ver, target, positive, suffix, _ = REAL_BY_NAME[name]
    toks = [f"T11.raw.{suffix}", f"T11.pool.{suffix}"]
    path = o.real_cache / f"openml-{oid}-v{ver}-{name}.arff"
    rec = {"dataset": name}
    try:
        data = st.read(path, md5=True)
    except FileNotFoundError:
        st.refuse(toks, "input missing (ARFF file)")
        rec["md5_ok"] = None
        st.side["real_rows"] = rec
        return
    ok = st.pin_file(path, data)
    rec["md5_ok"] = ok
    if not ok:
        st.refuse(toks, "pin mismatch (ARFF md5)")
        st.side["real_rows"] = rec
        return
    try:
        arff = parse_arff(data.decode("utf-8"))
        del data
        counts = real_counts(arff, target, positive)
    except (ArffError, UnicodeDecodeError) as e:
        reason = str(e) if isinstance(e, ArffError) else "not UTF-8"
        st.refuse(toks, f"ARFF refused: {reason}")
        st.side["real_rows"] = rec
        return
    del arff
    rec.update(counts)
    st.check(f"t11_rows_task_eq_raw.{name}", counts["rows_task"] == counts["rows_raw"])
    try:
        from scipy.io import arff as sarff

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sdata, _ = sarff.loadarff(str(path))
        sc = len(sdata) == counts["rows_raw"]
        del sdata
    except Exception:  # the cross-check only; any failure of scipy's reader means "not run"
        sc = "not run"
    rec["scipy_rows_check"] = sc
    st.check(f"t11_scipy_rows.{name}", sc)
    st.set(toks[0], counts["rows_raw"])
    st.set(toks[1], counts["rows_dedup"] - N_TRAIN_REAL - VAL_BLOCK_REAL - VPRIME_BLOCK_REAL)
    st.side["real_rows"] = rec
    st.extra["rows_dedup"] = counts["rows_dedup"]


# =================================================================================================================
# 4.14 delta's headroom term
# =================================================================================================================
def real_pairs_by_dataset(objs: list) -> tuple[dict, dict]:
    """dataset -> pair; dataset -> refusal (repeats differing in a field other than finished_utc)."""
    groups = {}
    for o in objs:
        groups.setdefault(o.get("dataset"), []).append(o)
    pairs, bad = {}, {}
    for ds, lst in groups.items():
        base = {k: v for k, v in lst[0].items() if k != "finished_utc"}
        if any({k: v for k, v in x.items() if k != "finished_utc"} != base for x in lst[1:]):
            bad[ds] = "repeated pair lines differ in a field other than finished_utc"
        else:
            pairs[ds] = lst[0]
    return pairs, bad


def stage_delta(o, st: Stage) -> None:
    objs = []
    files = sorted(o.real_ref_run.glob("pairs-w*.jsonl"), key=lambda p: p.name)
    for f in files:
        data = st.read(f)
        st.pin_file(f, data)
        objs.extend(parse_jsonl(data))
    pairs, bad = real_pairs_by_dataset(objs)
    rows_dedup = {}
    for name in DELTA_DATASETS:
        suffix = REAL_BY_NAME[name][5]
        tok = f"T11.delta.{suffix}"
        key = name if (name in pairs or name in bad) else next(
            (k for k in list(pairs) + list(bad) if isinstance(k, str) and k.casefold() == name.casefold()), None)
        if not files:
            st.refuse([tok], "input missing (real reference pairs)")
            continue
        if key is None:
            st.refuse([tok], "no reference pair for this dataset")
            continue
        if key in bad:
            st.refuse([tok], bad[key])
            continue
        p = pairs[key]
        rows_dedup[name] = p.get("rows_dedup")
        if p.get("status") != "ok" or p.get("R_ref") is None:
            st.refuse([tok], "reference pair status is not ok or R_ref is null")
            continue
        if not (_is_num(p.get("headroom")) and _is_num(p.get("T_start")) and _is_num(p.get("R_ref"))):
            st.refuse([tok], "headroom, T_start or R_ref is not a number")
            continue
        st.set(tok, 0.01 * float(p["headroom"]))
        st.check(f"t11_headroom_arith.{name}", abs(p["headroom"] - (p["T_start"] - p["R_ref"])) <= 1e-9)
        reps = p.get("replays") or []
        if reps:
            last = reps[-1]
            st.check(f"t11_replay_last.{name}", last.get("risk_host") == p["R_ref"] and last.get("passes") is True)
        else:
            st.check(f"t11_replay_last.{name}", "not run")
    st.extra["pair_rows_dedup"] = rows_dedup
    try:
        mdata = st.read(o.real_check_meta)
        st.pin_file(o.real_check_meta, mdata)
        meta = json.loads(mdata.decode("utf-8"))
        pr =meta.get("params") or {}
        st.check("t11_real_check_params",
                 pr.get("n_train") == N_TRAIN_REAL and pr.get("reserved_val") == VAL_BLOCK_REAL
                 and pr.get("reserved_val2") == VPRIME_BLOCK_REAL and pr.get("v_prime") is True)
    except FileNotFoundError:
        st.check("t11_real_check_params", "not run")


# =================================================================================================================
# 4.6 the red-team image
# =================================================================================================================
def stage_redteam(o, st: Stage) -> None:
    tok = "C05.image_full"
    try:
        data = st.read(o.redteam_meta)
    except FileNotFoundError:
        st.refuse([tok], "input missing (red-team record)")
        return
    st.pin_file(o.redteam_meta, data)
    rec = json.loads(data.decode("utf-8"))
    image_id = rec.get("image_id")
    if not isinstance(image_id, str) or not image_id:
        st.refuse([tok], "image_id is not a non-empty string")
        return
    st.set(tok, image_id)
    from harness.config import APPROVED_IMAGE_ID

    st.check("c05_eq_approved_image_id", image_id == APPROVED_IMAGE_ID)
    st.check("c05_record_passed_clean_completed", rec.get("passed") is True and rec.get("git_dirty") is False
             and rec.get("exit_reason") == "completed")
    if o.docker_inspect and isinstance(rec.get("image"), str):
        try:
            r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", rec["image"]],
                               capture_output=True, text=True, timeout=120)
            st.check("c05_docker_inspect", r.stdout.strip() == image_id if r.returncode == 0 else "not run")
        except (OSError, subprocess.SubprocessError):
            st.check("c05_docker_inspect", "not run")
    else:
        st.check("c05_docker_inspect", "not run")


# =================================================================================================================
# running: stages, resume, outputs
# =================================================================================================================
def _stage_list(o, work: Path) -> list:
    st = [("diag", stage_diag), ("k1", stage_k1), ("sim", stage_sim), ("sample", stage_sample),
          ("anchor", stage_anchor), ("pit-g0", stage_pit_g0), ("prescreen", stage_prescreen),
          ("admission", stage_admission), ("redteam", stage_redteam), ("delta", stage_delta)]
    st += [(f"real-{r[0]}", (lambda name: (lambda oo, s: stage_real(oo, s, name)))(r[0])) for r in REAL]
    if not o.skip_pit:
        st += [(f"pit-recheck-{k}", (lambda kk: (lambda oo, s: stage_pit_set(oo, s, kk, work)))(k))
               for k in range(int(o.pit_sets))]
        st += [("pit-recheck", lambda oo, s: stage_pit_recheck(oo, s, work))]
    return st


def _git_state() -> tuple:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=60).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=120).stdout.strip() != ""
        return head, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _options_record(o) -> dict:
    keep = {}
    for k, v in sorted(vars(o).items()):
        if k in ("out", "max_minutes", "self_test"):
            continue
        if isinstance(v, Path):
            v = display_path(v)
        elif isinstance(v, list):
            v = [display_path(x) if isinstance(x, Path) else x for x in v]
        keep[k] = v
    return keep


GROUP_NOTES = (
    ("A4.", "4.1: diag-20261021b units.jsonl (unit, variant, prompt, status only); failures are failed or api_error "
            "units; prompts are v12's committed units", ("a4_prompts_eq_d3_sample", "a4_v10_same_prompt_set")),
    ("D6.", "4.2: diag-20261021b, v12 against the recorded comparator v10 on shared prompts; exact binomial, the "
            "smaller tail doubled and capped at 1", ()),
    ("C05.", "4.6: the red-team record's image_id, unchanged",
     ("c05_eq_approved_image_id", "c05_record_passed_clean_completed", "c05_docker_inspect")),
    ("C06.acc", "4.3: K1 cells.jsonl acc_mean and acc_se as stored; inverse-variance pool per n", ("k1_structure",)),
    ("C06.sim", "4.4: own simulation (sheet section 6 seeds, runs per n = --sim-runs); K - 1 random-label probes, "
                "accuracy at the feedback precision (format .4g), kept above chance, accuracy-weighted vote compared "
                "in exact integer weights, ties to class 0", ()),
    ("C06.cell", "4.3: largest / smallest stored acc_mean over every K1 cell", ("k1_structure",)),
    ("C06.runs", "4.5: the K1 run's params.runs_per_cell", ("c06_runs_ge_plan_min", "k1_complete")),
    ("C48.", "4.7: design config harness/configs/m2-f1-grid.json, edits.md D12 sample rule",
     ("c48_config_sha256_attr", "c48_all_listed_loops_in_grid", "c48_sampled_ids_sha256", "c48_edits_sample",
      "c48_prereg_share")),
    ("C79.", "4.1: diag-20261007 (v8s) and diag-20261008h (v9s) units.jsonl; counted units are valid or failed, "
             "api_error units left out", ("c79_v9s_prompts_eq_v8s",)),
    ("R33.", "4.8: anchor part T_anchor; ref-hpo-20261004 pair (main, draw 0) by loops.md 4.10", ()),
    ("S3.pit_min_p", "4.9: oracle-g0 cells.jsonl pit_ks_p as stored", ("g0_structure", "g0_complete",
                                                                        "s3_pit_ks_p_recomputed")),
    ("S3.pit_recheck", "4.10: regenerated from the public test key, streams pit-diag/<instance>/<k>, the library "
                       "oracle's latent PIT, one KS test on the pooled sets", ()),
    ("S3.prescreen", "4.11: pre-screen round A, metric log_loss, starter logistic; rules 1-2 as the sheet states",
     ("prescreen_max_closure", "prescreen_h_over_se")),
    ("T1.closure", "4.12: admission table, the largest of the six stored fam_* closures", ()),
    ("T1.nodes", "4.12: the admitted public cards' node lists",
     ("t1_nodes_eq_n_nodes", "t1_nodes_eq_d", "t1_admitted_eq_meta", "t1_admitted_eq_cards")),
    ("T11.raw", "4.13: data rows of the md5-pinned ARFF file, the program's own reader", ()),
    ("T11.pool", "4.13: rows after dedup (features plus task label) minus N_train, the validation block and the V' "
                 "block",
     ("t11_real_check_params",)),
    ("T11.delta", "4.14: one percent of the real reference pair's stored headroom", ()),
)


def _note_for(tok: str, checks: dict) -> str:
    for prefix, text, names in GROUP_NOTES:
        if tok.startswith(prefix):
            parts = [text]
            names = list(names)
            if tok.startswith("R33."):
                inst = next(i for i, t in R33_IDS.items() if t == tok)
                names += [f"r33_card_hash_self.{inst}", f"r33_part_card_hash.{inst}", f"r33_part_eq_pair.{inst}"]
            if tok.startswith("T1.closure."):
                cid = tok[len("T1.closure."):]
                names += [f"t1_closure_eq_max_single.{cid}", f"t1_closures_json.{cid}"]
            if tok.startswith(("T11.raw.", "T11.pool.", "T11.delta.")):
                suffix = tok.split(".")[-1]
                name = next(r[0] for r in REAL if r[5] == suffix)
                if tok.startswith("T11.raw."):
                    names += [f"t11_rows_task_eq_raw.{name}", f"t11_scipy_rows.{name}"]
                elif tok.startswith("T11.pool."):
                    names += [f"t11_rows_dedup_eq_pair.{name}"]
                else:
                    names += [f"t11_headroom_arith.{name}", f"t11_replay_last.{name}"]
            if names:
                parts.append("cross-checks: " + ", ".join(
                    f"{n}={'not run' if checks.get(n, 'not run') == 'not run' else str(checks[n]).lower()}"
                    for n in names))
            return "; ".join(parts)
    return ""


def _assemble(o, out: Path, work: Path, names: list, invocations: list) -> int:
    stages = {n: json.loads((work / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    values, refused, checks, inputs, pins, notes = {}, {}, {}, {}, [], {}
    for n in names:
        s = stages[n]
        values.update(s["values"])
        for t, r in s["refused"].items():
            refused.setdefault(t, r)
        checks.update(s["checks"])
        inputs.update(s["inputs"])
        for p in s["pins"]:
            if not any(q["path"] == p["path"] and q["kind"] == p["kind"] and q["found"] == p["found"] for q in pins):
                pins.append(p)
        notes.update(s["notes"])
    if o.skip_pit:
        for t in ("S3.pit_recheck_rows", "S3.pit_recheck_p"):
            refused.setdefault(t, "skipped by --skip-pit (tries only)")
    # T11 rows_dedup against the real reference pairs
    pair_rd = stages["delta"]["extra"].get("pair_rows_dedup", {})
    for r in REAL:
        name = r[0]
        if not r[6]:
            continue
        mine = stages.get(f"real-{name}", {}).get("extra", {}).get("rows_dedup")
        theirs = pair_rd.get(name)
        checks[f"t11_rows_dedup_eq_pair.{name}"] = "not run" if mine is None or theirs is None else mine == theirs
    for name in FIXED_CHECKS:
        checks.setdefault(name, "not run")
    # every token exactly once
    final_values, not_computed = {}, {}
    for t in TOKENS:
        if t in refused:
            not_computed[t] = refused[t]
        elif t in values:
            final_values[t] = values[t]
        else:
            not_computed[t] = "not produced (no stage computed it)"
    final_notes = {}
    for t in TOKENS:
        text = _note_for(t, checks)
        if t in notes:
            text = (text + "; " if text else "") + notes[t]
        final_notes[t] = text
    se = {}
    for k, v in (stages["sim"]["extra"].get("se") or {}).items():
        if k in final_values:
            se[k] = v
    vj = {"unit": UNIT, "values": final_values, "notes": final_notes, "not_computed": not_computed,
          "seed_scheme": "reproduced", "se": se}
    # side files
    outputs = {}

    def emit(name: str, data: bytes) -> None:
        _write_atomic(out / name, data)
        outputs[name] = _sha256(data)

    diag_side = dict(stages["diag"]["side"].get("diag", {}))
    diag_side["api_error_units"] = stages["diag"]["extra"].get("api_error_units", {})
    emit("diag.json", _json_bytes(diag_side))
    emit("k1.json", _json_bytes(stages["k1"]["side"].get("k1", {})))
    emit("sim.json", _json_bytes(stages["sim"]["side"].get("sim", {})))
    emit("anchor.jsonl", _jsonl_bytes(stages["anchor"]["side"].get("anchor", [])))
    pit = dict(stages["pit-g0"]["side"].get("pit", {}))
    if "pit-recheck" in stages:
        pit["recheck"] = stages["pit-recheck"]["side"].get("pit_recheck")
    emit("pit.json", _json_bytes(pit))
    pit_sets = stages["pit-recheck"]["side"].get("pit_sets", []) if "pit-recheck" in stages else []
    emit("pit_sets.jsonl", _jsonl_bytes(pit_sets))
    emit("real_rows.jsonl", _jsonl_bytes([stages[f"real-{r[0]}"]["side"].get("real_rows", {}) for r in REAL]))
    vbytes = _json_bytes(vj, strict=True)
    _write_atomic(out / "values.json", vbytes)
    outputs["values.json"] = _sha256(vbytes)
    head, dirty = _git_state()
    cpu = sum(float(i.get("cpu_seconds") or 0.0) for i in invocations)
    meta = {
        "unit": UNIT,
        "command": " ".join(shlex.quote(a) for a in getattr(sys, "orig_argv", sys.argv)),
        "git_commit": head, "git_dirty": dirty,
        "started_utc": invocations[0]["started_utc"] if invocations else None, "finished_utc": _now(),
        "cpu_seconds": cpu, "invocations": invocations,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "options": _options_record(o),
        "inputs": inputs,
        "pins": pins,
        "cross_checks": dict(sorted(checks.items())),
        "diag_api_error_units": stages["diag"]["extra"].get("api_error_units", {}),
        "c48_loops_listed": stages["sample"]["extra"].get("loops_listed"),
        "c48_grid_loops": stages["sample"]["extra"].get("grid_loops"),
        "c06_plan_min_source": stages["k1"]["extra"].get("plan_min_source"),
        "sim_seed_strings": {str(n): sim_seed_string(n) for n in SIM_NS},
        "seed_scheme_note": "the C1-acc simulation uses the sheet's section 6 scheme exactly (parts, runs in "
                            "sequence, R = --sim-runs); the original's replicates are not reproduced (rule S)",
        "outputs": outputs,
        "stages": names,
    }
    _write_atomic(out / "meta.json", _json_bytes(meta))
    # console: counts, pins, cross-checks, paths, sha256s
    nb = sum(1 for p in pins if p["binding"])
    nbm = sum(1 for p in pins if p["binding"] and p["match"])
    print(f"pins: {nb} binding checked, {nbm} match")
    for p in pins:
        state = "no pin" if p["match"] is None else ("yes" if p["match"] else "no")
        print(f"  pin {p['path']} ({p['kind']}{', binding' if p['binding'] else ', informational'}): {state}")
    for k, v in sorted(checks.items()):
        print(f"  cross-check {k}: {'not run' if v == 'not run' else ('yes' if v else 'no')}")
    print(f"tokens: {len(final_values)} computed, {len(not_computed)} not computed")
    for name in sorted(outputs):
        print(f"wrote {display_path(out / name)} sha256 {outputs[name]}")
    mb = _sha256((out / "meta.json").read_bytes())
    print(f"wrote {display_path(out / 'meta.json')} sha256 {mb}")
    if not_computed:
        seen = set()
        for t, r in not_computed.items():
            group = t.rsplit(".", 1)[0] if t.startswith(("T1.", "T11.", "S3.prescreen.")) else t.split(".")[0]
            key = (group, r)
            if key in seen:
                continue
            seen.add(key)
            print(f"refused: {group} {r}", file=sys.stderr)
        return 2
    return 0


def _resolve(o) -> None:
    def P(x):
        return Path(x).expanduser() if x is not None else None

    for k in ("raw_root", "diag_root", "k1_run", "design_config", "edits_sample", "ref_root", "instances_dir",
              "oracle_g0_run", "prescreen_csv", "admission_csv", "admission_meta", "real_cache", "real_check_meta",
              "real_ref_run", "redteam_meta"):
        setattr(o, k, P(getattr(o, k)))
    if o.anchor_part:
        o.anchor_parts = [P(x) for x in o.anchor_part]
    else:
        o.anchor_parts = [o.raw_root / "m4-anchor" / "part-n100.jsonl",
                          Path.home() / "bll-transfer" / "m4-w2" / "part-h285.jsonl"]


def run(o) -> int:
    t0 = time.monotonic()
    c0 = time.process_time()
    started = _now()
    out = Path(o.out)
    if (out / "values.json").exists():
        raise OutputExists()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    _resolve(o)
    rec = _options_record(o)
    of = work / "options.json"
    if of.exists():
        if json.loads(of.read_text(encoding="utf-8")) != json.loads(_json_bytes(rec).decode("utf-8")):
            raise OptionsChanged()
    else:
        _write_atomic(of, _json_bytes(rec))
    inv_file = work / "invocations.json"
    invocations = json.loads(inv_file.read_text(encoding="utf-8")) if inv_file.exists() else []
    stages = _stage_list(o, work)
    names = [n for n, _ in stages]
    done = 0
    incomplete = False
    print(f"early: out {display_path(out)}; {len(names)} stages")
    for name, fn in stages:
        wf = work / f"{name}.json"
        if wf.exists():
            done += 1
            continue
        if (time.monotonic() - t0) / 60.0 > float(o.max_minutes):
            incomplete = True
            break
        st = Stage(name)
        ts = time.monotonic()
        fn(o, st)
        _write_atomic(wf, _json_bytes(st.to_json()))
        done += 1
        print(f"stage {name}: done ({st.files_read} files read, {time.monotonic() - ts:.1f} s)")
    invocations.append({"started_utc": started, "finished_utc": _now(), "cpu_seconds": time.process_time() - c0,
                        "wall_seconds": time.monotonic() - t0})
    _write_atomic(inv_file, _json_bytes(invocations))
    print(f"stages done: {done} of {len(names)}")
    if incomplete or done < len(names):
        print("incomplete: rerun")
        return 4
    return _assemble(o, out, work, names, invocations)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.early",
                                 description="Sheet early: the instrument checks and the early runs (blind).")
    ap.add_argument("--out")
    ap.add_argument("--raw-root", default="results/raw")
    ap.add_argument("--diag-root", default="results/diag")
    ap.add_argument("--k1-run", default="results/k1/k1-g0-20261002")
    ap.add_argument("--sim-runs", type=int, default=600)
    ap.add_argument("--design-config", default="harness/configs/m2-f1-grid.json")
    ap.add_argument("--edits-sample", default=None)
    ap.add_argument("--anchor-part", action="append", default=None)
    ap.add_argument("--ref-root", default="results/ref-hpo")
    ap.add_argument("--instances-dir", default="instances")
    ap.add_argument("--oracle-g0-run", default="results/oracle-g0/oracle-g0-20261003")
    ap.add_argument("--pit-instance", default="pool-003")
    ap.add_argument("--pit-sets", type=int, default=7)
    ap.add_argument("--pit-rows", type=int, default=200000)
    ap.add_argument("--skip-pit", action="store_true")
    ap.add_argument("--prescreen-csv", default="results/prescreen/prescreen-20261001-a/candidates.csv")
    ap.add_argument("--admission-csv", default="results/admission/admission-20261002/candidates.csv")
    ap.add_argument("--admission-meta", default="results/admission/admission-20261002/meta.json")
    ap.add_argument("--real-cache", default="data/real")
    ap.add_argument("--real-check-meta", default="results/real-check/real-check-20261004b/meta.json")
    ap.add_argument("--real-ref-run", default="results/real-ref/real-ref-20261029")
    ap.add_argument("--redteam-meta", default="results/redteam/redteam-20261004/meta.json")
    ap.add_argument("--docker-inspect", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--self-test", action="store_true")
    return ap


# =================================================================================================================
# --self-test (synthetic files; never official)
# =================================================================================================================
def _brute_round4(a: float) -> Decimal:
    d = Decimal(a)  # the exact binary value
    if d == 0:
        return d
    return d.quantize(Decimal(1).scaleb(d.adjusted() - 3), rounding=ROUND_HALF_EVEN)


def _brute_vote_correct(y: list, P: list) -> int:
    n = len(y)
    kept = []
    for q, row in enumerate(P):
        cnt = sum(1 for i in range(n) if row[i] == y[i])
        r = _brute_round4(cnt / n)
        if r > Decimal("0.5"):
            kept.append((q, Fraction(r) - Fraction(1, 2)))
    correct = 0
    for i in range(n):
        s1 = sum((w for q, w in kept if P[q][i] == 1), Fraction(0))
        s0 = sum((w for q, w in kept if P[q][i] == 0), Fraction(0))
        vote = 1 if s1 > s0 else 0
        correct += int(vote == y[i])
    return correct


def _binom_tail_fraction(n: int, m: int) -> Fraction:
    """P(X <= m), X ~ Bin(n, 1/2), by the pmf recurrence in Fractions."""
    pmf = Fraction(1, 2 ** n)
    total = Fraction(0)
    for k in range(m + 1):
        total += pmf
        pmf = pmf * (n - k) / (k + 1)
    return total


def selftest() -> int:
    results = []

    def case(name: str, ok) -> None:
        results.append(bool(ok))
        print(f"{'pass' if ok else 'FAIL'} {name}")

    with tempfile.TemporaryDirectory() as tdn:
        td = Path(tdn)

        # --- diag: three statuses, a duplicate, different prompt sets
        recs = [("v10", "l1/a0001", "valid"), ("v10", "l1/a0002", "failed"), ("v10", "l1/a0003", "api_error"),
                ("v12", "l1/a0001", "failed"), ("v12", "l1/a0002", "valid"), ("v12", "l1/a0004", "api_error"),
                ("v11l", "l1/a0009", "valid")]
        f = td / "units.jsonl"
        f.write_bytes(b"".join(json.dumps({"unit": f"{v}/{p}", "variant": v, "prompt": p, "status": s, "dT_ll": 0.1})
                               .encode() + b"\n" for v, p, s in recs))
        units, probs = diag_units(parse_jsonl(f.read_bytes()))
        res = diag_compute({"diag-20261021b": (units, probs), "diag-20261007": None, "diag-20261008h": None})
        case("diag counts with all three statuses", res["values"].get("A4.sp_glm_low_fail") == 2
             and res["values"].get("A4.sp_haiku_fail") == 2 and res["values"].get("A4.sp_prompts") == 3)
        case("diag different prompt sets flagged", res["checks"]["a4_v10_same_prompt_set"] is False
             and res["checks"]["a4_prompts_eq_d3_sample"] is False)
        case("diag D6 b/c on shared prompts", res["side"]["d6"]["b"] == 1 and res["side"]["d6"]["c"] == 1
             and res["side"]["d6"]["shared_prompts"] == 2)
        case("diag missing runs refuse C79", "C79.luna_n" in res["refused"] and "C79.haiku_fail" in res["refused"])
        dup = recs + [("v12", "l1/a0002", "failed")]
        units2, probs2 = diag_units([{"unit": f"{v}/{p}", "variant": v, "prompt": p, "status": s} for v, p, s in dup])
        res2 = diag_compute({"diag-20261021b": (units2, probs2)})
        case("diag duplicated (variant, prompt) refused", "A4.sp_prompts" in res2["refused"]
             and "D6.p_two" in res2["refused"])
        olds = [("v8s", "l1/a0001", "valid"), ("v8s", "l1/a0002", "failed"), ("v8s", "l1/a0003", "api_error")]
        u3, p3 = diag_units([{"unit": f"{v}/{p}", "variant": v, "prompt": p, "status": s} for v, p, s in olds])
        u4, p4 = diag_units([{"unit": f"{v}/{p}", "variant": v, "prompt": p, "status": s}
                             for v, p, s in [("v9s", "l1/a0001", "failed"), ("v9s", "l1/a0002", "failed")]])
        res3 = diag_compute({"diag-20261007": (u3, p3), "diag-20261008h": (u4, p4)})
        case("C79 counts leave api_error out", res3["values"]["C79.luna_fail"] == 1 and res3["values"]["C79.luna_n"]
             == 2 and res3["values"]["C79.haiku_fail"] == 2 and res3["values"]["C79.haiku_n"] == 2
             and res3["extra"]["api_error_units"]["diag-20261007/v8s"] == 1
             and res3["checks"]["c79_v9s_prompts_eq_v8s"] is False)

        # --- McNemar against Fraction tails
        ok = True
        for b, c in [(0, 0), (1, 0), (0, 1), (1, 1), (3, 3), (5, 2), (2, 9), (10, 10), (0, 7), (13, 4), (30, 12),
                     (60, 41)]:
            n = b + c
            want = 1.0 if n == 0 else float(min(Fraction(1), 2 * _binom_tail_fraction(n, min(b, c))))
            ok = ok and mcnemar_two_sided(b, c) == want
        case("McNemar p against Fraction tails (incl. b+c=0, b=c)", ok)
        case("McNemar b=c capped at 1", mcnemar_two_sided(4, 4) == 1.0 and mcnemar_two_sided(0, 0) == 1.0)

        # --- K1 pooling
        meta = {"params": {"instances": ["a", "b"], "ns": [200, 2000, 20000], "runs_per_cell": 30}, "complete": True,
                "sessions": [{"exit_reason": "completed"}]}
        cells = []
        for inst, m, se in (("a", 1.0, 0.5), ("b", 2.0, 1.0)):
            for n in (200, 2000, 20000):
                cells.append({"instance": inst, "n": n, "acc_mean": m + (n == 20000), "acc_se": se})
        r = k1_compute(cells, meta)
        case("K1 known pooled mean and SE", abs(r["values"]["C06.acc_200"] - 1.2) < 1e-15
             and abs(r["values"]["C06.acc_200_se"] - 1 / math.sqrt(5)) < 1e-15
             and abs(r["values"]["C06.acc_20000"] - 2.2) < 1e-15 and r["values"]["C06.runs"] == 30)
        case("K1 cell max/min and arg", r["values"]["C06.cell_max"] == 3.0 and r["values"]["C06.cell_min"] == 1.0
             and r["side"]["argmax"] == {"instance": "b", "n": 20000})
        r2 = k1_compute(cells[:-1], meta)
        case("K1 missing cell refused (runs kept)", "C06.acc_200" in r2["refused"] and "C06.cell_max" in r2["refused"]
             and r2["values"].get("C06.runs") == 30)
        cz = [dict(c) for c in cells]
        cz[0]["acc_se"] = 0.0
        r3 = k1_compute(cz, meta)
        case("K1 acc_se <= 0 refused at that n", "C06.acc_200" in r3["refused"] and "C06.acc_2000" in r3["values"])

        # --- simulation rules against brute force
        rng = np.random.default_rng(12345)
        ok = True
        for n in (7, 8, 13, 32, 64, 200):
            for _ in range(40):
                y = rng.integers(0, 2, size=n, dtype=np.int8)
                P = rng.integers(0, 2, size=(9, n), dtype=np.int8)
                ok = ok and vote_correct(y, P) == _brute_vote_correct(y.tolist(), P.tolist())
        case("vote against brute force on random small matrices", ok)
        y = np.zeros(32, dtype=np.int8)
        p1 = np.zeros(32, dtype=np.int8)
        p1[17:] = 1  # 17 of 32 correct: 0.53125 -> 0.5312 (half to even)
        case("rounding half to even (0.53125 -> 0.5312)", round4_weight(17, 32) == 312
             and _brute_round4(17 / 32) == Decimal("0.5312"))
        p2 = p1.copy()  # same accuracy, disagreeing on rows 0-1 and 17-18
        p2[0:2] = 1
        p2[17:19] = 0
        P = np.vstack([p1, p2])
        case("tie goes to class 0 (hand-made)", vote_correct(y, P) == _brute_vote_correct(y.tolist(), P.tolist()))
        half = np.zeros((1, 8), dtype=np.int8)
        half[0, :4] = 1  # accuracy exactly 0.5: not kept, no kept probe, vote 0 everywhere
        yy = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
        case("no kept probe votes class 0", vote_correct(yy, half) == 4 == _brute_vote_correct(yy.tolist(),
                                                                                          half.tolist()))
        su = sim_runs(200, 3, sim_rng(200))
        case("simulation is reproducible from its seed", su == sim_runs(200, 3, sim_rng(200)))

        # --- loop sample with an odd D
        cells_s = {("i1", 200): {d: [f"i1-n200-d{d}"] for d in range(5)},
                   ("i2", 2000): {d: [f"i2-n2000-d{d}"] for d in range(4)},
                   ("i3", 200): {d: [f"i3-n200-d{d}"] for d in range(3)}}
        got = loop_sample(cells_s, "seed-x")
        want = set()
        for (inst, n), draws in cells_s.items():
            hx = sorted((hashlib.new("sha256", ("seed-x|%s|%d|%d" % (inst, n, d)).encode()).hexdigest(), d)
                        for d in draws)
            k = len(draws) // 2
            if len(draws) % 2 and int(hashlib.new("sha256", ("seed-x|cell|%s|%d" % (inst, n)).encode())
                                      .hexdigest()[-1], 16) % 2:
                k += 1
            want.update(draws[d][0] for _, d in hx[:k])
        case("loop sample rule with odd D", got == want)
        case("share string", share_string(5, 10) == ("50%", False) and share_string(1, 8) == ("12%", True))

        # --- criterion 4
        pairs = [{"namespace": "main", "instance_id": "p1", "draw": 0, "card_hash": "h1", "status": "ok",
                  "R_ref": 0.30, "T_start": 0.25, "_source": "s"},
                 {"namespace": "main", "instance_id": "p2", "draw": 0, "card_hash": "h2", "status": "ok",
                  "R_ref": 0.20, "T_start": 0.40, "_source": "s"}]
        lk = ref_lookup(pairs, "main", "p1", 0, "h1")
        case("criterion 4 non-positive headroom is undefined",
             lk["status"] == "ok" and criterion4(lk["R_ref"], 0.28, lk["T_start"]) is None)
        case("criterion 4 card-hash mismatch", ref_lookup(pairs, "main", "p2", 0, "hX")["status"] == "card mismatch")
        lk2 = ref_lookup(pairs, "main", "p2", 0, "h2")
        case("criterion 4 value", abs(criterion4(lk2["R_ref"], 0.22, lk2["T_start"]) - (-0.1)) < 1e-12
             and ref_lookup(pairs, "main", "p3", 0, "h")["status"] == "pending")

        # --- pre-screen CSV with nan, inf, empty
        hdr = ["candidate_id", "metric", "starter", "headroom", "h_over_se_paired", "max_closure", "se2000_paired",
               "closure_hgb_default", "closure_rf_default", "closure_mlp_default"]
        rows = [["c1", "log_loss", "logistic", "0.1", "inf", "0.3", "0", "0.3", "nan", ""],
                ["c2", "log_loss", "logistic", "-0.1", "10", "0.1", "0.01", "0.1", "0.05", "0.0"],
                ["c3", "log_loss", "logistic", "0.2", "10", "", "0.02", "", "nan", ""],
                ["c4", "log_loss", "logistic", "0.2", "nan", "0.2", "0", "0.2", "", ""],
                ["c5", "log_loss", "logistic", "0.2", "5.0", "0.6", "0.04", "0.6", "0.1", "0.2"],
                ["c1", "error", "logistic", "0.1", "1", "0.3", "0", "0.3", "", ""],
                ["c1", "log_loss", "logistic_c0.01", "0.1", "1", "0.3", "0", "0.3", "", ""]]
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(hdr)
        w.writerows(rows)
        pr = prescreen_compute(parse_csv(buf.getvalue().encode()))
        case("pre-screen rules 1-2 with nan, inf and empty cells", pr["values"]["S3.prescreen.candidates"] == 5
             and pr["values"]["S3.prescreen.admit"] == 2 / 5 and pr["checks"]["prescreen_max_closure"]
             and pr["checks"]["prescreen_h_over_se"])
        buf2 = io.StringIO(newline="")
        w2 = csv.writer(buf2, lineterminator="\n")
        w2.writerow(hdr)
        w2.writerows(rows[:5] + [rows[0]])
        pr2 = prescreen_compute(parse_csv(buf2.getvalue().encode()))
        case("pre-screen duplicate candidate refused", "S3.prescreen.admit" in pr2["refused"])

        # --- admission CSV: a missing family, quoted closures_json
        ahdr = ["candidate_id", "admitted", "card_hash", "n_nodes", "max_single_family_closure"] + list(FAM_COLS) + [
            "closures_json"]
        cj1 = json.dumps({"starter": 0.0, "hgb_default": 0.41234, "rf_default": 0.2, "mlp_a": None,
                          "spline_k8": 0.5, "poly2_C1.0": 0.3, "power_logistic_C1.0": 0.1, "combo_x": 0.9,
                          "logistic_c": 0.95, "weird_name": 0.99})
        arows = [["pool-000", "True", "h0", "5", "0.5", "0.412340", "0.2", "", "0.5", "0.3", "0.1", cj1],
                 ["pool-002", "True", "h2", "6", "", "", "nan", "", "", "", "", "{}"],
                 ["pool-003", "False", "h3", "6", "0.1", "0.1", "", "", "", "", "", "{}"]]
        buf3 = io.StringIO(newline="")
        w3 = csv.writer(buf3, lineterminator="\n")
        w3.writerow(ahdr)
        w3.writerows(arows)
        text3 = buf3.getvalue()
        from bottomless.references import family_v3

        ac = admission_closures(parse_csv(text3.encode()), ("pool-000", "pool-002", "pool-003", "pool-004"),
                                family_v3)
        case("admission: quoted closures_json survives the CSV reader", '"{""starter""' in text3
             and ac["checks"].get("t1_closures_json.pool-000") is True)
        case("admission: largest family closure with a missing family", ac["values"].get("T1.closure.pool-000")
             == 0.5 and ac["checks"].get("t1_closure_eq_max_single.pool-000") is True)
        case("admission: all families missing refused; not admitted refused; no row refused",
             "T1.closure.pool-002" in ac["refused"] and "T1.closure.pool-003" in ac["refused"]
             and "T1.closure.pool-004" in ac["refused"])

        # --- tiny ARFF files
        good = ("% a comment\n@relation 'tiny test'\n@attribute 'a b' numeric\n@ATTRIBUTE c {'x y', z, \"w\"}\n"
                "@attribute class {yes,no}\n@data\n% data comment\n1.5,'x y',yes\n?,z,no\n  ?, z ,no\n-0.0,w,yes\n"
                "0.0,\"w\",yes\n2,z,yes\n2,z,no\n\nnan,z,no\n3,w,yes\n")
        arf = parse_arff(good)
        cnt = real_counts(arf, "class", "yes")
        case("ARFF quoted values, comments, ? and NaN/-0.0 duplicates", arf["rows"] == 9 and cnt["rows_raw"] == 9
             and cnt["rows_dedup"] == 6 and cnt["features_with_both_labels"] == 1)
        case("ARFF raw-label alternative count", cnt["rows_dedup_raw_label"] == 6)
        maj = real_counts(arf, "class", None)
        case("ARFF majority label (no tie)", maj["rows_dedup"] == 6)
        for label, bad_text in (("sparse row refused", "@relation r\n@attribute a numeric\n@data\n{0 1}\n"),
                                ("field-count error refused", "@relation r\n@attribute a numeric\n@attribute b "
                                                              "numeric\n@data\n1,2,3\n"),
                                ("undeclared nominal refused", "@relation r\n@attribute a {p,q}\n@data\nr\n"),
                                ("string type refused", "@relation r\n@attribute a string\n@data\nx\n")):
            try:
                parse_arff(bad_text)
                case(f"ARFF {label}", False)
            except ArffError:
                case(f"ARFF {label}", True)
        try:
            real_counts(parse_arff("@relation r\n@attribute a numeric\n@attribute class {p,q}\n@data\n1,p\n2,?\n"),
                        "class", "p")
            case("ARFF missing target label refused", False)
        except ArffError:
            case("ARFF missing target label refused", True)
        try:
            real_counts(parse_arff("@relation r\n@attribute a numeric\n@attribute class {p,q}\n@data\n1,p\n2,q\n"),
                        "class", None)
            case("ARFF majority tie refused", False)
        except ArffError:
            case("ARFF majority tie refused", True)

        # --- real pair repeats
        base = {"pair": "real/x/d0", "dataset": "x", "status": "ok", "R_ref": 0.3, "T_start": 0.4, "headroom": 0.1,
                "finished_utc": "2026-10-29T00:00:00Z"}
        rep_same = dict(base, finished_utc="2026-10-30T00:00:00Z")
        rep_diff = dict(base, dataset="y", R_ref=0.31)
        pairs_r, bad_r = real_pairs_by_dataset([base, rep_same, dict(base, dataset="y"), rep_diff])
        case("real pairs: identical repeat counts once, differing repeat refused", "x" in pairs_r and "y" in bad_r
             and "x" not in bad_r)

        # --- KS on a small sample
        u = np.array([0.1, 0.4, 0.45, 0.8, 0.95, 0.33, 0.71])
        D, p = ks_uniform(u)
        xs = sorted(u.tolist())
        Dd = 0.0
        for i, x in enumerate(xs, start=1):
            Dd = max(Dd, i / len(xs) - x, x - (i - 1) / len(xs))
        kt = stats.kstest(u, "uniform", method="exact")
        case("KS D and p against a direct computation", abs(D - Dd) < 1e-15 and abs(D - kt.statistic) < 1e-15
             and abs(p - kt.pvalue) < 1e-12)
    n_fail = results.count(False)
    print(f"self-test: {len(results) - n_fail} pass, {n_fail} fail")
    return 0 if n_fail == 0 else 1


def main(argv=None) -> int:
    ap = build_parser()
    o = ap.parse_args(argv)
    if o.self_test:
        try:
            return selftest()
        except Exception as e:  # never print a value
            print(f"error: {type(e).__name__}", file=sys.stderr)
            return 3
    if not o.out:
        ap.error("--out is required (except with --self-test)")
    warnings.simplefilter("ignore")
    try:
        return run(o)
    except BaseException as e:  # exit 3: the exception's type only
        print(f"error: {type(e).__name__}", file=sys.stderr)
        if os.environ.get("EARLY_DEBUG_LOC") == "1":
            for fr in traceback.extract_tb(e.__traceback__):
                print(f"  at {Path(fr.filename).name}:{fr.lineno} in {fr.name}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
