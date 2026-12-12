"""The `gated` group's second program (sheet ``docs/rederive/gated.md``), written blind to the original code.

Two descriptive readings about M3's online gated arms, ``F1-fresh-seed`` and ``F1-train-cv``:

- **R32** (sheet D1-D3): per gated arm and n, over the gated loops' own proposal records, the proposals the gate judged,
  those it accepted and those with a failed gate unit; the pooled shares "gate accepted / judged" and "with a failed
  unit / judged", and the count of judged proposals with a failed unit.
- **R26** (sheet D4-D11): per gated arm at SCM n = 200, SCM n = 2,000 and real n = 200, D = FPR_online - FPR_offline on
  the shared cells whose greedy loop is in the shared loop sample, with a two-stage cluster-bootstrap 95% interval
  (B = 2,000, the interface 6.1 generator with the parts ``inference``, ``offline-online``, place, gate, ``n<n>``).

    uv run python -m analysis.rederive.gated --out DIR [--loops-out DIR_L] [--edits-out DIR_E]
        [--raw-root results/raw/loops] [--committed-root results/loops]
        [--runlist results/g3-runlist/g3-runlist-20261127/runlist.json]
        [--real-eval results/g3-runlist/g3-real-eval-20261127/real_eval.json]
        [--B 2000] [--pins PATH ...] [--try] [--try-online-from-partner] [--try-gated-root DIR]

Inputs: the loop reader's ``DIR_L/loops.jsonl`` and ``runs.jsonl``; the edit program's tables ``DIR_E/scm`` and
``DIR_E/real`` (``edits.jsonl``, ``sample.json``, ``table.json``, ``loops.jsonl``); the gated (and, in a try, the
partner) loops' raw ``proposals.jsonl``; the run-id list and the real-evaluation file. Outputs ``DIR/values.json``,
``DIR/details.json`` and ``DIR/meta.json`` (sheet section 8). A stop writes ``refused: <code>`` on stderr, exits 2 and
writes ``meta.json`` only.

Single-threaded. It imports numpy, the standard library, ``harness.records.read_jsonl``'s reading rules (restated
here, so a file is hashed and parsed from one read), ``harness.rules.GATED_ARMS`` and ``bottomless.draws.NAMESPACES``.
It reads raw records only through code and prints only counts, paths and sha256s.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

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

from bottomless.draws import NAMESPACES as SCM_NAMESPACES  # noqa: E402
from harness.rules import GATED_ARMS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "gated"
SHEET = "docs/rederive/gated.md"
OUTPUT_NAMES = ("values.json", "details.json", "meta.json")

# ---- settings from the sheet -----------------------------------------------------------------------------------
# D1: the gated runs and their data kinds; the gated arms and their gates come from harness.rules.GATED_ARMS.
GATED_RUNS = ("m3-online-confirmation", "m3-real-online")
RUN_TAG = {"m3-online-confirmation": "scm", "m3-real-online": "real"}
ARM_TAG = {"F1-fresh-seed": "fs", "F1-train-cv": "cv"}
EVAL_GATE = {"fresh-seed": "fresh_seed", "train-cv": "train_cv"}  # D7: harness gate name -> stored results' name
REF_GATE = "effect_size_k1"  # D9: the reference gate
READ_K = 100  # D5, D6
B_OFFICIAL = 2000  # section 6
LEVEL = 0.95  # D11
SEED_ROOT = 20261016  # section 6
SELECTIONS = ("luna", "online_rank1", "online_rank2", "real_greedy", "real_online_rank1", "real_online_rank2")
PLACES = (("scm", 200), ("scm", 2000), ("real", 200))  # D7, in this order per gated arm
PLACE = {
    "scm": {"online": ("online_rank1", "online_rank2"), "partner": "luna", "table": "scm",
            "namespaces": tuple(SCM_NAMESPACES)},
    "real": {"online": ("real_online_rank1", "real_online_rank2"), "partner": "real_greedy", "table": "real",
             "namespaces": ("real",)},
}
ROW_FIELDS = ("run_id", "loop_id", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K",
              "proposer_label")

# ---- pins (sheet 3.6) -------------------------------------------------------------------------------------------
PIN_RUNLIST = "2ac47b1f5860922ecd9fb8a373dd4e46dff48bcf0f720754918b52da162e48db"
PIN_REAL_EVAL = "20f2a8d6bad7dbb310c80690178c96627271b3b7dd3694379af1fcda54e1c3bf"
DESIGN = {"scm": ("harness/configs/m2-f1-grid.json",
                  "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353"),
          "real": ("harness/configs/m3-real-greedy.json",
                   "e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9")}
# table -> evaluator gate -> (stored run name, official path under results/raw/gates-eval/, sha256)
STORED = {
    "scm": {"fresh_seed": ("m2-fresh-seed", "m2-eval-scm/inputs/m2-fresh-seed/results.jsonl",
                           "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66"),
            "train_cv": ("m2-train-cv", "m2-eval-scm/inputs/m2-train-cv/results.jsonl",
                         "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c")},
    "real": {"fresh_seed": ("m3-real-fresh-seed", "m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl",
                            "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba"),
             "train_cv": ("m3-real-train-cv", "m3-eval-real/inputs/m3-real-train-cv/results.jsonl",
                          "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61")},
}
SAMPLE_SEED = {"scm": "bottomless-gates-loop-sample-v1", "real": "bottomless-gates-loop-sample-real-v1"}
KEYS_PINS = {
    "luna": "0d16df83236f0703cd9121a0bff1e23f2d42dc0c39817ab1b1cfcf5834139fc2",
    "online_rank1": "aa1ef6f25daf86996a3cd5094226ea57f2f119eecbe4c6c63f5906e302edec85",
    "online_rank2": "09ca3a8057c92b8004767a39771b03f6b9c4165e31a1a978f978a7cca97563ae",
    "real_greedy": "728747c9c1ac61c7ac0b0e7041bf68eeb5d93b32bdd0bd24ef91e699bf8ce547",
    "real_online_rank1": "5780d5aa25b52d4efcc920c5df3783e06c19dd49ca40091197a02c2d84758346",
    "real_online_rank2": "4c8c6d92ac2f7be69dde739793861ee6e0f110ecdd50e32aa8cbacddafa20974",
}
GATED_RECORD_PINS = {
    "m3-online-confirmation": {
        "meta.json": "7f3e8e909512e8d16e6787bb8b0e520e9d4e5d9100eff18413405b602676dbe5",
        "partition.json": "66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1",
        "sessions.jsonl": "929c684d05361ad8aa984632a396b75c4db8e9bc77a1708b1c156694f9ac6032"},
    "m3-real-online": {
        "meta.json": "cd0fd41802ed52c9c77655ca89459a1319053c5b783432da016f5db6baa6d98f",
        "partition.json": "340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e",
        "sessions.jsonl": "d1e87d5b257b2f0b6db31a18ad54e0d2edb52b921a79e32d19abdc58ee80a177"},
}
LEDGER_PINS = {"m3-online-confirmation": "7684553aa42b9b6c53e9e8bb4139540f878d3363c3e0f528fd2b8c9c65b37a77",
               "m3-real-online": "5c7b103b21d1d19d17861edce86d1b2bc6c54f6e3593f22fc60cc3b8f959be31"}

# ---- tokens (sheet section 5) -----------------------------------------------------------------------------------
# R32: token -> ((run_id, arm, n_val), quantity)
R32_TOKENS = {
    "C65.cv_real200": (("m3-real-online", "F1-train-cv", 200), "gate_accepted_of_greedy_accepted"),
    "C65.fail_fs_real200": (("m3-real-online", "F1-fresh-seed", 200), "with_failed_units_of_greedy_accepted"),
    "C65.failed_edits_fs_real200": (("m3-real-online", "F1-fresh-seed", 200), "sum:with_failed_units"),
    "C65.fs_real200": (("m3-real-online", "F1-fresh-seed", 200), "gate_accepted_of_greedy_accepted"),
    "C65.cv_scm200": (("m3-online-confirmation", "F1-train-cv", 200), "gate_accepted_of_greedy_accepted"),
    "C65.cv_scm2000": (("m3-online-confirmation", "F1-train-cv", 2000), "gate_accepted_of_greedy_accepted"),
    "C65.fs_scm200": (("m3-online-confirmation", "F1-fresh-seed", 200), "gate_accepted_of_greedy_accepted"),
    "C65.fs_scm2000": (("m3-online-confirmation", "F1-fresh-seed", 2000), "gate_accepted_of_greedy_accepted"),
}


def r26_tokens(arm: str, place: str, n: int) -> dict[str, str]:
    """The R26 tokens of one comparison: token id -> quantity (``D``, ``ci95_hi``, ``ci95_lo``, counts)."""
    base = f"C64.{ARM_TAG[arm]}_{place}{n}"
    out = {base: "D", base + "_hi": "ci95_hi", base + "_lo": "ci95_lo"}
    if (arm, place, n) == ("F1-fresh-seed", "scm", 200):
        out[base + "_cells"] = "cells_used"
        out[base + "_shared"] = "shared_cells"
    return out


ALL_TOKENS = sorted(list(R32_TOKENS) + [t for arm in GATED_ARMS for place, n in PLACES
                                        for t in r26_tokens(arm, place, n)])


# ---- small helpers ----------------------------------------------------------------------------------------------
class Stop(Exception):
    """A stop of the official run (sheet D12): ``refused: <code>``, exit 2."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


class NotComputed(Exception):
    """A try-mode gap: the tokens that need the missing input go to ``not_computed`` with this reason."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def rel(p: Path | str) -> str:
    """Relative to the repository root with forward slashes; outside it absolute, home replaced by '~'."""
    p = Path(os.path.abspath(p))
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        s, home = p.as_posix(), Path(os.path.abspath(Path.home())).as_posix()
        return "~" + s[len(home):] if s == home or s.startswith(home + "/") else s


def parse_jsonl(data: bytes, what: str) -> list[dict]:
    """The record library's reading rules (``harness/records.py:307-323``): complete lines only (a last line without a
    final LF is a torn write and is ignored); a complete line that is not a JSON object stops the run."""
    out = []
    for line in data[:data.rfind(b"\n") + 1].split(b"\n")[:-1]:
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Stop("records", f"{what}: a damaged line") from None
        if not isinstance(rec, dict):
            raise Stop("records", f"{what}: a line is not a JSON object")
        out.append(rec)
    return out


def clean(obj):
    """JSON-ready: numpy scalars to Python, non-finite floats to null, tuples to lists."""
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


def write_json(path: Path, obj) -> str:
    """Write JSON with LF line endings; return the file's sha256."""
    data = (json.dumps(clean(obj), indent=1, allow_nan=False) + "\n").encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


def ratio(num: int, den: int) -> float | None:
    """A pooled share of integer sums, unrounded; none when the denominator is 0."""
    return None if den == 0 else num / den


def nonzero(v) -> bool:
    """A failed-unit count that is a nonzero number (D2)."""
    return isinstance(v, (int, float)) and v != 0


def arm_key(row: dict) -> str:
    return f"{row.get('arm')}/{row.get('disclosure')}/K{row.get('K')}/{row.get('proposer_label')}"


def cell4(row: dict) -> tuple:
    return (row.get("namespace"), row.get("instance_id"), row.get("draw"), row.get("n_val"))


def generator(parts: tuple[str, ...]) -> np.random.Generator:
    """Interface 6.1: ``default_rng(SeedSequence([20261016, crc32(p_1), ...]))``, crc32 of each part's UTF-8 text."""
    return np.random.default_rng(np.random.SeedSequence(
        [SEED_ROOT] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]))


def multiplicities(labels: list, B: int, G: np.random.Generator) -> np.ndarray:
    """D11 / interface 6.2: the (B, U) two-stage multiplicity matrix. Groups by label in order of first appearance;
    per replicate, the group draw ``G.integers(0, I, I)`` when I > 1, then ``G.integers(0, s, s)`` per taken group."""
    U = len(labels)
    W = np.zeros((B, U), dtype=np.int64)
    if U == 0:
        return W
    order: list = []
    members: dict = {}
    for i, lab in enumerate(labels):
        if lab not in members:
            members[lab] = []
            order.append(lab)
        members[lab].append(i)
    groups = [np.asarray(members[lab], dtype=np.int64) for lab in order]
    I = len(groups)
    for b in range(B):
        taken = (0,) if I == 1 else G.integers(0, I, I)
        row = W[b]
        for g in taken:
            idx = groups[int(g)]
            s = len(idx)
            drawn = G.integers(0, s, s)
            np.add.at(row, idx[drawn], 1)
    return W


def percentile_interval(reps: np.ndarray, level: float = LEVEL) -> tuple[float | None, float | None]:
    """D11: the percentile interval over the defined replicates (NaN dropped), numpy's default linear quantile;
    (None, None) when no replicate is defined."""
    defined = reps[~np.isnan(reps)]
    if defined.size == 0:
        return None, None
    q = (1.0 - level) / 2.0
    lo = float(np.quantile(defined, q))
    hi = float(np.quantile(defined, 1.0 - q))
    return (lo if math.isfinite(lo) else None), (hi if math.isfinite(hi) else None)


def edit_set_sha256(pairs) -> str:
    """edits.md D13: lines ``"<loop_id>\\t<a>"`` sorted as strings, each followed by LF, UTF-8, lowercase hex."""
    lines = sorted(f"{lid}\t{int(a)}" for lid, a in pairs)
    return sha256_text("".join(line + "\n" for line in lines))


# ---- D2 and D6: per-loop counts from the raw records ------------------------------------------------------------
def gate_counts(recs: list[dict]) -> dict:
    """D2, over every record of a gated loop (index 0 included)."""
    judged = [r for r in recs if r.get("gate_accept") is True or r.get("gate_accept") is False]
    return {
        "greedy_accepted": len(judged),
        "gate_accepted": sum(1 for r in judged if r.get("gate_accept") is True),
        "gate_blocked": sum(1 for r in recs if r.get("gate_blocked") is True),
        "with_failed_units": sum(1 for r in judged if isinstance(r.get("gate_failures"), dict)
                                 and any(nonzero(v) for v in r["gate_failures"].values())),
        "gate_cpu_seconds": float(sum(float(r.get("gate_cpu_seconds") or 0.0) for r in recs)),
        "gate_fits": int(sum(int(r.get("gate_fits") or 0) for r in recs)),
    }


def invariant_counts(recs: list[dict]) -> dict:
    """D2's record invariants (``harness/records.py:577-590``): violations counted, never a stop."""
    inv = {"records": len(recs), "inv1_blocked_iff_rejected": 0, "inv2_verdict_where_not_allowed": 0,
           "inv3_missing_verdict": 0, "gate_accept_not_bool": 0, "gate_failures_non_numeric": 0}
    for r in recs:
        ga = r.get("gate_accept")
        if (r.get("gate_blocked") is True) != (ga is False):
            inv["inv1_blocked_iff_rejected"] += 1
        eligible = (isinstance(r.get("a"), int) and r.get("a") > 0 and r.get("status") == "valid"
                    and r.get("would_accept") is True and r.get("accept_blocked") is None)
        if ga is not None:
            if not isinstance(ga, bool):
                inv["gate_accept_not_bool"] += 1
            if not (eligible and r.get("accepted") == ga and isinstance(r.get("accepted"), bool)):
                inv["inv2_verdict_where_not_allowed"] += 1
        elif eligible:
            inv["inv3_missing_verdict"] += 1
        gf = r.get("gate_failures")
        if isinstance(gf, dict) and any(not isinstance(v, (int, float)) and v is not None for v in gf.values()):
            inv["gate_failures_non_numeric"] += 1
    return inv


def online_counts(recs: list[dict]) -> dict:
    """D6 (interface 8): accepted edits by the read at K = 100 and their resolved and false counts."""
    if not recs:
        return {"n_accepted": 0, "n_resolved": 0, "n_false": 0, "n_records_read": 0}
    last_k = recs[-1].get("k")
    if isinstance(last_k, (int, float)) and READ_K <= last_k:
        made = [r for r in recs if isinstance(r.get("k"), (int, float)) and r["k"] <= READ_K]
    else:
        made = list(recs)
    acc = [r for r in made if isinstance(r.get("a"), int) and r["a"] > 0 and r.get("status") == "valid"
           and r.get("accepted") is True]
    n_res = n_false = 0
    for r in acc:
        if r.get("label_status") != "resolved":
            continue
        lab = r.get("label")
        if isinstance(lab, bool):
            n_res += 1
            n_false += lab is False
        elif lab is not None:
            raise Stop("label", "a resolved accepted edit whose label is not a boolean")
    return {"n_accepted": len(acc), "n_resolved": n_res, "n_false": n_false, "n_records_read": len(made)}


# ---- the run ----------------------------------------------------------------------------------------------------
class Program:
    def __init__(self, args: argparse.Namespace, argv: list[str]):
        self.args = args
        self.try_mode = bool(args.try_mode)
        self.official = not self.try_mode
        self.out = Path(args.out)
        self.loops_out = Path(args.loops_out) if args.loops_out else self.out.parent / "loops"
        self.edits_out = Path(args.edits_out) if args.edits_out else self.out.parent / "edits"
        self.raw_root = Path(args.raw_root)
        self.committed_root = Path(args.committed_root)
        self.B = int(args.B)
        self.t0_wall = time.time()
        self.t0_cpu = time.process_time()
        self.inputs: dict[str, str | None] = {}
        self.proposal_files: dict[str, str | None] = {}
        self.records_cache: dict[str, list[dict]] = {}
        self.pins: list[dict] = []
        self.loop_pins: list[dict] = []
        self.recorded: dict = {}
        self.values: dict = {}
        self.notes: dict = {}
        self.not_computed: dict = {}
        self.details: dict = {"r32": {}, "r26": {}}
        self.meta: dict = {
            "unit": UNIT, "sheet": SHEET, "mode": "try" if self.try_mode else "official",
            "command": [sys.executable.replace(str(Path.home()), "~"), "-m", "analysis.rederive.gated", *argv],
            "started_utc": datetime.now(timezone.utc).isoformat(), "B": self.B,
            "roots": {"loops_out": rel(self.loops_out), "edits_out": rel(self.edits_out),
                      "raw_root": rel(self.raw_root), "committed_root": rel(self.committed_root),
                      "try_gated_root": rel(args.try_gated_root) if args.try_gated_root else None},
            "flags": {"try": self.try_mode, "try_online_from_partner": bool(args.try_online_from_partner)},
        }
        self.tables: dict[str, dict] = {}

    # -- files and pins --
    def read_file(self, path: Path) -> bytes | None:
        try:
            data = Path(path).read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            self.inputs[rel(path)] = None
            return None
        self.inputs[rel(path)] = sha256_bytes(data)
        return data

    def read_json(self, path: Path):
        data = self.read_file(path)
        if data is None:
            return None
        return json.loads(data.decode("utf-8"))

    def pin(self, name: str, path: str | None, expected: str | None, found: str | None, enforce: bool) -> bool:
        match = found is not None and found == expected
        entry = {"name": name, "path": path, "expected": expected, "found": found, "match": match,
                 "enforced": enforce}
        if entry not in self.pins:
            self.pins.append(entry)
        if not match and enforce:
            raise Stop("pin", name)
        return match

    def records(self, root: Path, run_id: str, loop_id: str) -> list[dict]:
        """Section 3.4: a loop's records sorted by ``a``, the first ``a`` = 0; a missing file reads as none."""
        path = root / run_id / "loops" / loop_id / "proposals.jsonl"
        key = rel(path)
        if key in self.records_cache:
            return self.records_cache[key]
        try:
            data = path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            self.proposal_files[key] = None
            self.records_cache[key] = []
            return []
        self.proposal_files[key] = sha256_bytes(data)
        recs = parse_jsonl(data, "proposals.jsonl")
        if any(not isinstance(r.get("a"), int) or isinstance(r.get("a"), bool) for r in recs):
            raise Stop("records", "a record without an integer attempt index")
        recs.sort(key=lambda r: r["a"])
        if recs and recs[0]["a"] != 0:
            raise Stop("records", "the first record is not index 0")
        self.records_cache[key] = recs
        return recs

    # -- section 3.6: committed inputs and per-loop pins --
    def check_committed(self) -> None:
        runlist_path, real_eval_path = Path(self.args.runlist), Path(self.args.real_eval)
        data = self.read_file(runlist_path)
        self.pin("runlist.json", rel(runlist_path), PIN_RUNLIST, sha256_bytes(data) if data else None, True)
        self.runlist = json.loads(data.decode("utf-8"))
        data = self.read_file(real_eval_path)
        self.pin("real_eval.json", rel(real_eval_path), PIN_REAL_EVAL, sha256_bytes(data) if data else None, True)
        self.real_eval = json.loads(data.decode("utf-8"))
        for table, (path, sha) in DESIGN.items():
            data = self.read_file(REPO_ROOT / path)
            self.pin(f"design config ({table})", path, sha, sha256_bytes(data) if data else None, True)
        # the stored offline verdicts' pins, as the two committed files also record them
        copies = {"scm": (self.runlist.get("b6") or {}).get("copies") or {}, "real": self.real_eval.get("copies") or {}}
        for table, gates in STORED.items():
            for gate, (run, _path, sha) in gates.items():
                self.pin(f"committed copy {run}/results.jsonl ({table})", None, sha,
                         copies[table].get(f"{run}/results.jsonl"), True)
        # the gated runs' committed run records: hashed, never parsed
        for run, files in GATED_RECORD_PINS.items():
            for name, sha in files.items():
                p = self.committed_root / run / name
                data = self.read_file(p)
                self.pin(f"committed {run}/{name}", rel(p), sha, sha256_bytes(data) if data else None, True)
        # the ledgers: hashed as a check when present (the program needs none)
        self.recorded["ledgers"] = {}
        for run, sha in LEDGER_PINS.items():
            p = self.raw_root / run / "ledger.jsonl"
            data = self.read_file(p)
            if data is None:
                self.recorded["ledgers"][run] = "absent here (not needed by any count)"
                continue
            self.pin(f"ledger {run}", rel(p), sha, sha256_bytes(data), self.official)

    def check_loop_pins(self) -> None:
        """``--pins``: every ``inputs[].path``/``inputs[].sha256`` pair hashed and compared."""
        summary = []
        for pin_file in self.args.pins or []:
            obj = self.read_json(Path(pin_file))
            if obj is None:
                raise Stop("pin", "a --pins file is missing")
            entries = obj.get("inputs") if isinstance(obj, dict) else None
            if not isinstance(entries, list):
                raise Stop("pin", "a --pins file has no inputs list")
            n_checked = n_match = 0
            for e in entries:
                if not isinstance(e, dict) or "path" not in e or "sha256" not in e:
                    continue
                path, expected = str(e["path"]), e["sha256"]
                if path.startswith("<raw-root>/"):
                    p = self.raw_root / path[len("<raw-root>/"):]
                elif path.startswith("<committed-root>/"):
                    p = self.committed_root / path[len("<committed-root>/"):]
                elif path.startswith("<"):
                    p = None
                else:
                    p = REPO_ROOT / path
                found = None
                if p is not None:
                    try:
                        found = sha256_bytes(p.read_bytes())
                    except (FileNotFoundError, NotADirectoryError, PermissionError):
                        found = None
                match = found is not None and found == expected
                n_checked += 1
                n_match += match
                self.loop_pins.append({"pin_file": rel(pin_file), "path": path, "expected": expected,
                                       "found": found, "match": match})
            summary.append({"pin_file": rel(pin_file), "checked": n_checked, "matched": n_match})
        self.meta["loop_pins_summary"] = summary
        if self.official and any(not e["match"] for e in self.loop_pins):
            raise Stop("pin", "a per-loop pin does not match")

    # -- inputs from the shared programs --
    def load_lines(self) -> None:
        lp, rp = self.loops_out / "loops.jsonl", self.loops_out / "runs.jsonl"
        data = self.read_file(lp)
        if data is None:
            raise Stop("inputs", "the loop reader's loops.jsonl is missing")
        self.lines = parse_jsonl(data, "loops.jsonl")
        data = self.read_file(rp)
        if data is None:
            raise Stop("inputs", "the loop reader's runs.jsonl is missing")
        self.runs = {r.get("run_id"): r for r in parse_jsonl(data, "runs.jsonl")}
        self.meta["loop_lines"] = {"lines": len(self.lines), "runs_read": sorted(self.runs)}

    def load_table(self, table: str) -> dict:
        """``DIR_E/<table>/``: ``edits.jsonl``, ``sample.json``, ``table.json`` and ``loops.jsonl``, with the table-level
        checks of section 3.6 (design config, sample seed) and the stored-file stops of D12."""
        if table in self.tables:
            t = self.tables[table]
            if "missing" in t:
                raise NotComputed(t["missing"])
            return t
        d = self.edits_out / table
        names = ("edits.jsonl", "sample.json", "table.json", "loops.jsonl")
        if not all((d / n).is_file() for n in names):
            reason = f"edit table '{table}' not found under {rel(self.edits_out)}"
            if self.official:
                raise Stop("inputs", f"edit table {table} missing")
            self.tables[table] = {"missing": reason}
            raise NotComputed(reason)
        tj = self.read_json(d / "table.json")
        sample = self.read_json(d / "sample.json")
        edits = parse_jsonl(self.read_file(d / "edits.jsonl"), "edits.jsonl")
        eval_loops = parse_jsonl(self.read_file(d / "loops.jsonl"), "edits loops.jsonl")
        settings = tj.get("settings") or {}
        dc = settings.get("design_config") or {}
        exp_path, exp_sha = DESIGN[table]
        self.pin(f"table {table}: design config", dc.get("path"), exp_sha, dc.get("sha256"), True)
        if dc.get("path") != exp_path:
            raise Stop("pin", f"table {table}: design config path")
        self.pin(f"table {table}: sample seed", None, SAMPLE_SEED[table], sample.get("seed"), self.official)
        stored = settings.get("stored_files") or []
        not_read = tj.get("not_read") or []
        not_read_runs = set()
        for e in not_read:
            if isinstance(e, dict):
                not_read_runs.add(e.get("run") or Path(str(e.get("path", ""))).parent.name)
            else:
                not_read_runs.add(Path(str(e)).parent.name)
        stored_status = []
        for e in stored:
            run = e.get("run") or Path(str(e.get("path", ""))).parent.name
            ok = e.get("read", True) is not False and run not in not_read_runs and e.get("sha256") is not None
            stored_status.append({"run": run, "path": e.get("path"), "sha256": e.get("sha256"), "read": ok})
        self.recorded.setdefault("stored_files", {})[table] = stored_status
        if self.official and (any(not s["read"] for s in stored_status) or not_read):
            raise Stop("stored-file", f"table {table}: a stored file was not read")
        nc = tj.get("not_computed") or {}
        t = {"table_json": tj, "sample": sample, "sample_loops": set(sample.get("loops") or []), "edits": edits,
             "eval_loops": {x.get("loop_id") for x in eval_loops}, "stored": stored_status, "not_computed": nc,
             "mode": tj.get("mode"), "input_runs": settings.get("input_runs")}
        self.tables[table] = t
        self.meta.setdefault("tables", {})[table] = {
            "path": rel(d), "mode": tj.get("mode"), "input_runs": settings.get("input_runs"), "edits": len(edits),
            "evaluated_loops": len(eval_loops), "sampled_loops": len(t["sample_loops"])}
        print(f"edit table {table}: {len(eval_loops)} evaluated loops, {len(t['sample_loops'])} sampled loops "
              f"({rel(d)})")
        return t

    def check_gate_in_table(self, table: str, t: dict, egate: str) -> None:
        """D12: the gate's stored file was read with its pinned sha256, and neither the gate nor the reference gate
        is listed under ``not_computed``."""
        run, official_path, sha = STORED[table][egate]
        entry = next((s for s in t["stored"] if s["run"] == run), None)
        if entry is None or not entry["read"]:
            if self.official:
                raise Stop("stored-file", f"table {table}: {run} not read")
            raise NotComputed(f"stored results {run} not read by edit table '{table}' here")
        self.pin(f"table {table}: stored {run}/results.jsonl", entry["path"], sha, entry["sha256"], self.official)
        self.recorded.setdefault("stored_paths_official", {})[f"{table}/{run}"] = {
            "path": entry["path"], "official_path": "results/raw/gates-eval/" + official_path,
            "same": entry["path"] == "results/raw/gates-eval/" + official_path}
        for g in (egate, REF_GATE):
            if g in t["not_computed"]:
                if self.official:
                    raise Stop("stored-file", f"table {table}: gate {g} not computed")
                raise NotComputed(f"gate {g} not computed in edit table '{table}' here")

    # -- D4: selections --
    @staticmethod
    def matches(sel: dict, line: dict) -> bool:
        for key in ("namespace", "arm", "disclosure", "K"):
            v = sel.get(key)
            if v is not None and line.get(key) != v:
                return False
        for key, field in (("n", "n_val"), ("instances", "instance_id"), ("draws", "draw")):
            v = sel.get(key)
            if v is not None and line.get(field) not in v:
                return False
        prop = sel.get("proposer") or {}
        for key, field in (("label", "proposer_label"), ("kind", "proposer_kind"), ("model", "model_requested")):
            v = prop.get(key)
            if v is not None and line.get(field) != v:
                return False
        return True

    def selections(self) -> None:
        rl = self.runlist
        if rl.get("replacements"):
            raise Stop("replacements")
        excluded = set(rl.get("excluded") or [])
        self.sel: dict[str, dict] = {}
        counts = {}
        for name in SELECTIONS:
            sel = (rl.get("selections") or {}).get(name)
            if sel is None:
                raise Stop("selection-count", f"selection {name} missing from the run-id list")
            if sel.get("spec_fields"):
                raise Stop("spec-fields")
            runs = list(sel.get("runs") or [])
            missing_runs = [r for r in runs if r not in self.runs]
            cands = [ln for ln in self.lines if ln.get("run_id") in runs
                     and f"{ln.get('run_id')}/{ln.get('loop_id')}" not in excluded]
            matched = [ln for ln in cands if self.matches(sel, ln)]
            not_done = [x.get("loop") for x in (sel.get("not_done") or [])]
            never_started = {f"{r}/{lid}" for r in runs if r in self.runs
                             for lid in (self.runs[r].get("not_started") or [])}
            nd_never = [k for k in not_done if k in never_started]
            count = len(matched) + len(nd_never)
            expected = sel.get("expected_loops")
            count_ok = count == expected
            if not count_ok and self.official:
                raise Stop("selection-count", f"selection {name}")
            entered, left_out = [], []
            matched_by_key = {f"{ln['run_id']}/{ln['loop_id']}": ln for ln in matched}
            for key, ln in matched_by_key.items():
                if ln.get("done") is True:
                    entered.append(ln)
                elif key in not_done:
                    left_out.append(ln)
                else:
                    raise Stop("unlisted-not-done", f"selection {name}")
            for key in not_done:
                ln = matched_by_key.get(key)
                if (ln is not None and ln.get("done") is True) or (ln is None and key not in never_started):
                    raise Stop("not-done-list", f"selection {name}")
            keys = sorted((ln["run_id"], ln["loop_id"]) for ln in entered)
            keys_sha = sha256_text("\n".join(f"{r}/{lid}" for r, lid in keys))
            self.pin(f"selection {name}: keys_sha256", None, KEYS_PINS[name], keys_sha, self.official)
            rows = []
            for ln in entered:  # D5: one row per done line, read at K = 100
                read = next((r for r in (ln.get("reads") or []) if r.get("K") == READ_K), None)
                s0 = ln.get("sigma0_ll")
                if read is None or read.get("T_K") is None or s0 is None or s0 == 0:
                    raise Stop("no-row", f"selection {name}")
                rows.append({k: ln.get(k) for k in ROW_FIELDS})
            available = not missing_runs
            self.sel[name] = {"sel": sel, "rows": rows, "available": available,
                              "missing_runs": missing_runs, "count_ok": count_ok}
            counts[name] = {"runs": runs, "runs_missing_here": missing_runs, "matched": len(matched),
                            "done_entered": len(entered), "left_out_not_done": len(left_out),
                            "never_started_listed": len(nd_never), "counted": count, "expected_loops": expected,
                            "count_ok": count_ok, "keys_sha256": keys_sha, "rows": len(rows)}
            print(f"selection {name}: {len(matched)} matched, {len(entered)} done, {len(left_out)} left out"
                  + ("" if count_ok else " (count differs from expected; recorded)" if self.try_mode else ""))
        self.meta["selections"] = counts

    # -- D1-D3: R32 --
    def gated_loops(self) -> list[dict]:
        """D1: every started gated loop (from the loop lines, or in a try from the hand-made fixture)."""
        root = self.args.try_gated_root
        if not root:
            return [{"run_id": ln.get("run_id"), "loop_id": ln.get("loop_id"), "arm": ln.get("arm"),
                     "n_val": ln.get("n_val"), "namespace": ln.get("namespace"), "done": ln.get("done") is True,
                     "root": self.raw_root}
                    for ln in self.lines if ln.get("run_id") in GATED_RUNS and ln.get("arm") in GATED_ARMS]
        root = Path(root)
        out = []
        for run in GATED_RUNS:
            d = root / run / "loops"
            if not d.is_dir():
                continue
            for lp in sorted(p for p in d.iterdir() if p.is_dir()):
                spec = self.read_json(lp / "spec.json")
                if spec is None:
                    continue
                if spec.get("arm") not in GATED_ARMS:
                    continue
                lj = self.read_json(lp / "loop.json")
                recs = self.records(root, run, lp.name)
                out.append({"run_id": run, "loop_id": lp.name, "arm": spec.get("arm"), "n_val": spec.get("n_val"),
                            "namespace": spec.get("namespace"),
                            "done": bool(lj is not None and lj.get("done") is True and recs), "root": root})
        return out

    def r32(self) -> None:
        loops = self.gated_loops()
        source = "fixture (--try-gated-root)" if self.args.try_gated_root else "loop lines"
        for run in GATED_RUNS:
            nss = {g["namespace"] for g in loops if g["run_id"] == run}
            if len(nss) > 1:
                raise Stop("namespace", f"run {run}")
        groups: dict[tuple, dict] = {}
        invariants: dict[str, dict] = {}
        keys = ("greedy_accepted", "gate_accepted", "gate_blocked", "with_failed_units", "gate_cpu_seconds",
                "gate_fits")
        for g in loops:
            recs = self.records(g["root"], g["run_id"], g["loop_id"])
            c = gate_counts(recs)
            inv = invariant_counts(recs)
            run_inv = invariants.setdefault(g["run_id"], {k: 0 for k in inv})
            for k, v in inv.items():
                run_inv[k] += v
            gk = (g["run_id"], g["arm"], GATED_ARMS[g["arm"]], g["n_val"])
            grp = groups.setdefault(gk, {"loops": 0, "loops_done": 0, "namespace": g["namespace"],
                                         "sums": {k: 0 for k in keys}, "sums_done": {k: 0 for k in keys}})
            grp["loops"] += 1
            grp["loops_done"] += g["done"]
            for k in keys:
                grp["sums"][k] += c[k]
                if g["done"]:
                    grp["sums_done"][k] += c[k]
        for gk, grp in groups.items():
            for which in ("sums", "sums_done"):
                s = grp[which]
                grp["shares" if which == "sums" else "shares_done"] = {
                    "gate_accepted_of_greedy_accepted": ratio(s["gate_accepted"], s["greedy_accepted"]),
                    "with_failed_units_of_greedy_accepted": ratio(s["with_failed_units"], s["greedy_accepted"]),
                    "gate_blocked_of_greedy_accepted": ratio(s["gate_blocked"], s["greedy_accepted"])}
            self.details["r32"]["/".join([gk[0], gk[1], gk[2], f"n{gk[3]}"])] = {
                "run_id": gk[0], "arm": gk[1], "gate": gk[2], "n_val": gk[3], **grp}
        self.meta["r32"] = {"source": source, "gated_loops": len(loops),
                            "groups": len(groups), "invariants_per_run": invariants}
        print(f"R32: {len(loops)} gated loops ({source}), {len(groups)} groups")
        for tok, ((run, arm, n), qty) in R32_TOKENS.items():
            grp = groups.get((run, arm, GATED_ARMS[arm], n))
            if grp is None:
                why = ("no gated loop of this group here: the gated runs' records exist only on the 285H"
                       if self.try_mode else "no gated loop in the group")
                self.not_computed[tok] = why
                continue
            if qty.startswith("sum:"):
                val = int(grp["sums"][qty[4:]])
            else:
                val = grp["shares"][qty]
            if val is None:
                self.not_computed[tok] = "zero denominator: no proposal judged by the gate in the group"
                continue
            self.values[tok] = val
            self.notes[tok] = (f"group {run}/{arm}/n={n}: {grp['loops']} loops, {grp['loops_done']} done"
                               + ("; try (hand-made fixture)" if self.try_mode and self.args.try_gated_root else ""))

    # -- D7-D11: R26 --
    def r26(self) -> None:
        ga = list(self.runlist.get("gated_arms") or [])
        if sorted(ga) != sorted(GATED_ARMS) or len(ga) != len(GATED_ARMS):
            raise Stop("gated-arms", "the run-id list's gated_arms")
        self.meta["r26"] = {}
        for arm in GATED_ARMS:
            for place, n in PLACES:
                toks = r26_tokens(arm, place, n)
                try:
                    res = self.comparison(arm, place, n)
                except NotComputed as e:
                    for tok in toks:
                        self.not_computed[tok] = str(e)
                    continue
                note = f"seed {res['seed_string']}; B {res['B']}; undefined replicates {res['undefined']}"
                if self.try_mode:
                    note += "; try" + (" (gated side read from the greedy partner loops)"
                                       if self.args.try_online_from_partner else "")
                for tok, qty in toks.items():
                    if qty == "D":
                        val = res["D"]
                    elif qty == "ci95_lo":
                        val = res["ci95"][0]
                    elif qty == "ci95_hi":
                        val = res["ci95"][1]
                    else:
                        val = res["counts"][qty]
                    if val is None:
                        self.not_computed[tok] = ("zero denominator (FPR_online or FPR_offline is none)"
                                                  if qty == "D" else "no defined replicate: the interval is unbounded")
                        continue
                    self.values[tok] = val
                    self.notes[tok] = note

    def comparison(self, arm: str, place: str, n: int) -> dict:
        gate = GATED_ARMS[arm]
        egate = EVAL_GATE[gate]
        setup = PLACE[place]
        name = f"{arm}/{place}/n{n}"
        parts = ("inference", "offline-online", place, gate, f"n{n}")
        seed_string = "/".join([str(SEED_ROOT), *parts])
        online = [s for s in setup["online"] if (self.runlist["selections"][s] or {}).get("arm") == arm]
        if len(online) != 1:
            raise Stop("gated-arms", f"comparison {name}")
        online, partner = online[0], setup["partner"]
        from_partner = bool(self.args.try_online_from_partner)
        rec = {"arm": arm, "place": place, "n": n, "gate": gate, "evaluator_gate": egate, "online_selection": online,
               "partner_selection": partner, "seed_string": seed_string, "B": self.B,
               "gated_side": "partner (try)" if from_partner else online}
        self.meta["r26"][name] = rec
        p = self.sel[partner]
        if not p["available"]:
            raise NotComputed(f"partner runs not read here: {', '.join(p['missing_runs'])}")
        o = p if from_partner else self.sel[online]
        if not o["available"]:
            raise NotComputed(f"gated runs not read here (inputs only on the 285H): {', '.join(o['missing_runs'])}")
        gated_rows = [r for r in o["rows"] if r.get("n_val") == n]
        greedy_rows = [r for r in p["rows"] if r.get("n_val") == n]
        for side in (gated_rows, greedy_rows):
            if len({arm_key(r) for r in side}) > 1:
                raise Stop("comparison", f"{name}: two arm keys on one side")
            cells = [cell4(r) for r in side]
            if len(set(cells)) != len(cells):
                raise Stop("comparison", f"{name}: a cell twice on one side")
            if any(r.get("namespace") not in setup["namespaces"] for r in side):
                raise Stop("comparison", f"{name}: a namespace outside the place")
        gated_counts = {}
        for r in gated_rows:
            c = online_counts(self.records(self.raw_root, r["run_id"], r["loop_id"]))
            if not (0 <= c["n_false"] <= c["n_resolved"] <= c["n_accepted"]):
                raise Stop("comparison", f"{name}: online counts out of order")
            gated_counts[cell4(r)] = (r, c)
        greedy_by_cell = {cell4(r): r for r in greedy_rows}
        shared = [c for c in gated_counts if c in greedy_by_cell]
        only_gated = sum(1 for c in gated_counts if c not in greedy_by_cell)
        only_greedy = sum(1 for c in greedy_by_cell if c not in gated_counts)
        # D8: the table, its sample and the used cells
        t = self.load_table(setup["table"])
        self.check_gate_in_table(setup["table"], t, egate)
        sample_loops = t["sample_loops"]
        sort_key = lambda c: (str(c[1]), str(c[0]), int(c[2]))  # noqa: E731  (instance_id, namespace, draw)
        shared.sort(key=sort_key)
        used = [c for c in shared if greedy_by_cell[c]["loop_id"] in sample_loops]
        # D9: the offline per-edit points
        points = []
        for e in t["edits"]:
            if e.get("n") != n or e.get("resolved") is not True:
                continue
            accepts = e.get("accepts") or {}
            if egate not in accepts:
                continue
            if REF_GATE not in accepts:
                raise Stop("points", f"{name}: an edit without the reference gate")
            points.append(e)
        for e in points:
            if e.get("loop_id") not in sample_loops or e.get("in_loop_sample") is not True:
                raise Stop("points", f"{name}: a point outside the loop sample")
            if e.get("namespace") not in setup["namespaces"]:
                raise Stop("comparison", f"{name}: a point's namespace outside the place")
        computed_es = edit_set_sha256((e["loop_id"], e["a"]) for e in points)
        stratum = ((t["table_json"].get("strata") or {}).get(f"n={n}") or {})
        table_es = ((stratum.get("gates") or {}).get(egate) or {}).get("edit_set_sha256")
        es_equal = (computed_es == table_es) if table_es is not None else (len(points) == 0)
        self.meta.setdefault("edit_set_checks", {})[name] = {"computed": computed_es, "table": table_es,
                                                             "equal": es_equal}
        if not es_equal:
            raise Stop("edit-set", name)
        per_loop: dict[str, list[int]] = {}
        for e in points:
            acc = 1 if (e.get("accepts") or {}).get(egate) is True else 0
            y = 1 if e.get("label") is True else 0
            v = per_loop.setdefault(e["loop_id"], [0, 0, 0])
            v[0] += acc * (1 - y)
            v[1] += acc
            v[2] += 1
        # D10: the statistic
        f_on = np.array([gated_counts[c][1]["n_false"] for c in used], dtype=np.int64)
        r_on = np.array([gated_counts[c][1]["n_resolved"] for c in used], dtype=np.int64)
        f_off = np.array([per_loop.get(greedy_by_cell[c]["loop_id"], [0, 0, 0])[0] for c in used], dtype=np.int64)
        a_off = np.array([per_loop.get(greedy_by_cell[c]["loop_id"], [0, 0, 0])[1] for c in used], dtype=np.int64)
        sum_r_on, sum_a_off = int(r_on.sum()), int(a_off.sum())
        fpr_on = ratio(int(f_on.sum()), sum_r_on)
        fpr_off = ratio(int(f_off.sum()), sum_a_off)
        D = None if fpr_on is None or fpr_off is None else fpr_on - fpr_off
        all_f = sum(gated_counts[c][1]["n_false"] for c in shared)
        all_r = sum(gated_counts[c][1]["n_resolved"] for c in shared)
        # D11: the interval
        G = generator(parts)
        labels = [c[1] for c in used]
        W = multiplicities(labels, self.B, G)
        if used:
            num_on, den_on = W @ f_on, W @ r_on
            num_off, den_off = W @ f_off, W @ a_off
            ok = (den_on > 0) & (den_off > 0)
            reps = np.full(self.B, np.nan)
            reps[ok] = num_on[ok] / den_on[ok] - num_off[ok] / den_off[ok]
        else:
            reps = np.full(self.B, np.nan)
        undefined = int(np.isnan(reps).sum())
        ci = percentile_interval(reps)
        not_eval = sum(1 for c in used if greedy_by_cell[c]["loop_id"] not in t["eval_loops"])
        self.recorded.setdefault("used_greedy_loops_not_evaluated", {})[name] = not_eval
        n_points_used = sum(per_loop.get(greedy_by_cell[c]["loop_id"], [0, 0, 0])[2] for c in used)
        cells_table = []
        for c in shared:
            gr, gc = gated_counts[c]
            pl = per_loop.get(greedy_by_cell[c]["loop_id"], [0, 0, 0])
            cells_table.append({"instance_id": c[1], "namespace": c[0], "draw": c[2],
                                "gated_loop_id": gr["loop_id"], "greedy_loop_id": greedy_by_cell[c]["loop_id"],
                                "n_false": gc["n_false"], "n_resolved": gc["n_resolved"], "n_accepted": gc["n_accepted"],
                                "acc_false": pl[0], "acc": pl[1], "n_points": pl[2],
                                "in_sample": greedy_by_cell[c]["loop_id"] in sample_loops})
        counts = {"cells_used": len(used), "shared_cells": len(shared), "only_gated": only_gated,
                  "only_greedy": only_greedy}
        self.details["r26"][name] = {
            "arm": arm, "place": place, "n": n, "gate": gate, "evaluator_gate": egate,
            "online_selection": online, "partner_selection": partner, "table": setup["table"],
            "gated_side": rec["gated_side"],
            "D": D, "FPR_online": fpr_on, "FPR_offline": fpr_off, "FPR_online_all_shared": ratio(all_f, all_r),
            "ci95": list(ci), "B": self.B, "undefined": undefined, "undefined_share": undefined / self.B,
            "seed_string": seed_string, "counts": counts,
            "gated_loops": len(gated_rows), "greedy_loops": len(greedy_rows),
            "instances_used": sorted({c[1] for c in used}), "n_instances_used": len({c[1] for c in used}),
            "sum_n_resolved_used": sum_r_on, "sum_n_resolved_all_shared": all_r,
            "sum_n_false_used": int(f_on.sum()), "sum_acc_false_used": int(f_off.sum()),
            "points_used": n_points_used, "sum_acc_used": sum_a_off, "points_all": len(points),
            "points_edit_set_sha256": computed_es, "cells": cells_table}
        rec.update({"gated_loops": len(gated_rows), "greedy_loops": len(greedy_rows), **counts,
                    "points_all": len(points), "undefined": undefined})
        print(f"R26 {name}: {len(gated_rows)} gated and {len(greedy_rows)} greedy loops read, seed {seed_string}")
        return {"D": D, "ci95": ci, "undefined": undefined, "seed_string": seed_string, "B": self.B,
                "counts": counts}

    # -- driver --
    def run(self) -> None:
        self.check_committed()
        self.check_loop_pins()
        self.load_lines()
        self.selections()
        self.r26()
        self.r32()

    def finish_meta(self, refused: str | None, detail: str | None) -> dict:
        m = self.meta
        m["git"] = git_state()
        m["versions"] = {"python": platform.python_version(), "numpy": np.__version__}
        m["module_sha256"] = sha256_bytes(Path(__file__).read_bytes())
        sheet = REPO_ROOT / SHEET
        m["sheet_sha256"] = sha256_bytes(sheet.read_bytes()) if sheet.is_file() else None
        m["seed_scheme"] = {"scheme": "reproduced", "root": SEED_ROOT, "parts": ["inference", "offline-online",
                                                                                 "<scm|real>", "<fresh-seed|train-cv>",
                                                                                 "n<n>"], "B": self.B}
        m["inputs"] = {k: v for k, v in sorted(self.inputs.items())}
        lines = sorted(f"{p} {s}" for p, s in self.proposal_files.items())
        m["proposals_jsonl"] = {"count": len(self.proposal_files),
                                "missing": sum(1 for s in self.proposal_files.values() if s is None),
                                "digest": sha256_text("".join(x + "\n" for x in lines)),
                                "digest_rule": "sha256 of the sorted '<path> <sha256>' lines, each followed by LF"}
        m["pins"] = self.pins
        m["loop_pins"] = {"checked": len(self.loop_pins), "matched": sum(e["match"] for e in self.loop_pins),
                          "entries": self.loop_pins}
        m["recorded_checks"] = self.recorded
        m["ended_utc"] = datetime.now(timezone.utc).isoformat()
        m["cpu_seconds"] = time.process_time() - self.t0_cpu
        m["wall_seconds"] = time.time() - self.t0_wall
        m["refused"] = refused
        if detail:
            m["refused_detail"] = detail
        m["exit"] = 2 if refused else 0
        return m


def git_state() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": head.strip() if head else None, "dirty": bool(status.strip()) if status is not None else None}


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="analysis.rederive.gated", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops-out", default=None)
    ap.add_argument("--edits-out", default=None)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--committed-root", default="results/loops")
    ap.add_argument("--runlist", default="results/g3-runlist/g3-runlist-20261127/runlist.json")
    ap.add_argument("--real-eval", default="results/g3-runlist/g3-real-eval-20261127/real_eval.json")
    ap.add_argument("--B", type=int, default=B_OFFICIAL)
    ap.add_argument("--pins", action="append", default=[])
    ap.add_argument("--try", dest="try_mode", action="store_true")
    ap.add_argument("--try-online-from-partner", action="store_true")
    ap.add_argument("--try-gated-root", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    out = Path(args.out)
    if any((out / name).exists() for name in OUTPUT_NAMES):
        print("refused: out-exists", file=sys.stderr)
        return 2
    prog = Program(args, argv)
    refused, detail = None, None
    if (args.try_online_from_partner or args.try_gated_root) and not args.try_mode:
        refused, detail = "args", "--try-online-from-partner and --try-gated-root need --try"
    elif prog.official and prog.B != B_OFFICIAL:
        refused, detail = "B", "an official run takes B = 2000 only"
    elif prog.B < 1:
        refused, detail = "B", "B must be positive"
    if refused is None:
        try:
            prog.run()
        except Stop as e:
            refused, detail = e.code, e.detail
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    if refused is None:
        missing = [t for t in ALL_TOKENS if t not in prog.values and t not in prog.not_computed]
        for t in missing:
            prog.not_computed[t] = "not reached (internal)"
        both = [t for t in ALL_TOKENS if t in prog.values and t in prog.not_computed]
        for t in both:
            del prog.not_computed[t]
        values = {"unit": UNIT,
                  "values": {t: prog.values[t] for t in ALL_TOKENS if t in prog.values},
                  "notes": {t: prog.notes[t] for t in ALL_TOKENS if t in prog.notes},
                  "not_computed": {t: prog.not_computed[t] for t in ALL_TOKENS if t in prog.not_computed},
                  "seed_scheme": "reproduced", "se": {}}
        details = {"unit": UNIT, **prog.details}
        if prog.try_mode:
            values["try"] = True
            details["try"] = True
        outputs["values.json"] = write_json(out / "values.json", values)
        outputs["details.json"] = write_json(out / "details.json", details)
    meta = prog.finish_meta(refused, detail)
    meta["outputs"] = outputs
    meta["tokens"] = {"total": len(ALL_TOKENS), "values": len(prog.values) if refused is None else 0,
                      "not_computed": len(prog.not_computed) if refused is None else 0}
    meta_sha = write_json(out / "meta.json", meta)
    if refused is not None:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    print(f"wrote {rel(out / 'values.json')} ({outputs['values.json']})")
    print(f"wrote {rel(out / 'details.json')} ({outputs['details.json']})")
    print(f"wrote {rel(out / 'meta.json')} ({meta_sha})")
    print(f"tokens: {len(values['values'])} computed, {len(values['not_computed'])} not computed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
