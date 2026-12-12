"""The shadow-split replay (first-stage program), written blind from its sheet, `docs/rederive/replay.md`.

For every done loop of a replay (one original ``analysis.loop_replay`` invocation: a list of runs read together, the
sheet's table 3B) this re-runs definition 8's logged replay. At each nested read K and for each of the four candidate
sets it writes the optimism O_K (full set and common rows), the selection on noise S_K from the shadow validation sets,
the loop adaptivity A_K = O_K_common - S_K, the V' placebo pair and the mixed-rows diagnostic, in nats and in SU. Per
replay it also writes C2's "~ 0" check, the paired C5 calibration table and the loops whose logged path the rule does
not reproduce.

The per-loop arithmetic is the G1 second implementation, ``tests/reference_replay.py``, imported unchanged after its
pin check (sheet 3C); this driver adds what the reference lacks (sheet 4H-4N): the reads' bookkeeping and the reads
with a null incumbent, ``n_candidates``, ``N_acc``, ``S_K_sd`` (from its own per-set replays through the reference's
``accepts``, checked against the reference's ``S_K``), the SU forms, the real-path check, the loop-level fields, and
the replay-level summary.

Command (sheet section 8)::

    uv run python -m analysis.rederive.replay --out DIR [--raw-root results/raw/loops] [--committed-root results/loops]
        [--replay NAME ...] [--max-minutes M]

Outputs per replay: ``DIR/<replay>/replay_loops.jsonl`` and ``DIR/<replay>/replay_summary.json``; resumable through
``DIR/<replay>/replay_loops.partial.jsonl``; ``DIR/meta.json`` for the whole folder. The console shows only counts,
paths and sha256s. Exit code 2 on a refusal (sheet section 8), 1 on an internal check failure, else 0.
"""

from __future__ import annotations

import os

# single-threaded (sheet section 8): set before numpy loads
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PATH = REPO_ROOT / "tests" / "reference_replay.py"
REFERENCE_SHA256 = "4942e496491f087c5c69be4256d8d5005b01d47a89e10e58c28efc60aec690ef"

# the replay table (sheet 3B): runs in order, the exploratory flag, the machine of the official run
REPLAYS: dict[str, dict] = {
    "f1-controls": {"runs": ("m2-f1-grid", "m2-controls", "m2-c5-mixes"), "exploratory": False, "machine": "285H"},
    "c3r-2k-20k": {"runs": ("m2-controls-c3r-2k-20k",), "exploratory": False, "machine": "285H"},
    "f0f3": {"runs": ("m2-f0f3", "m2-f0f3-d89", "m2-c5-f0f3"), "exploratory": False, "machine": "285H"},
    "k300": {"runs": ("m2-k300",), "exploratory": False, "machine": "285H"},
    "d2": {"runs": ("m2-d2",), "exploratory": False, "machine": "285H"},
    "glm": {"runs": ("m3-second-proposer",), "exploratory": False, "machine": "285H"},
    "sonnet-joint": {"runs": ("m4-sonnet-pilot-20261130", "m4-sonnet-opt2-20261130"), "exploratory": True,
                     "machine": "285H"},
    "pilot-luna-20261010": {"runs": ("pilot-luna-20261010",), "exploratory": False, "machine": "N100"},
    "pilot-controls-20261010": {"runs": ("pilot-controls-20261010",), "exploratory": False, "machine": "N100"},
    "pilot-c2-20261014": {"runs": ("pilot-c2-20261014",), "exploratory": False, "machine": "N100"},
    "dryrun-20261006": {"runs": ("dryrun-20261006",), "exploratory": False, "machine": "N100"},
    "shakedown-20261006": {"runs": ("shakedown-20261006",), "exploratory": False, "machine": "N100"},
}
OFFICIAL_REPLAYS = ("f1-controls", "c3r-2k-20k", "f0f3", "k300", "d2", "glm", "sonnet-joint")

# committed run records (sheet 3C): partition.json pins
PARTITION_SHA256: dict[str, str] = {
    "m2-f1-grid": "55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79",
    "m2-controls": "e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f",
    "m2-c5-mixes": "a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77",
    "m2-controls-c3r-2k-20k": "9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f",
    "m2-f0f3": "252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23",
    "m2-f0f3-d89": "65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c",
    "m2-c5-f0f3": "9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184",
    "m2-k300": "fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73",
    "m2-d2": "d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8",
    "m3-second-proposer": "84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3",
    "m4-sonnet-pilot-20261130": "6fecd870b6775b2e5d895a88b01dc1edf3fd9d748237d15c341393ce0f006bd1",
    "m4-sonnet-opt2-20261130": "514ffbb40757932d214748fef1a5cd8fe46d1793fca37093744d87be7583916f",
    "pilot-luna-20261010": "d4bad96c6ff5573b06153843a94a69208d2b1254dc346b89c8a887788c3cba50",
    "pilot-controls-20261010": "4bb27a837795c33cb916d0b3c44c72cf7fc09fc892fc32e3caee43c845ec53d0",
    "pilot-c2-20261014": "23ff48a26ef6e0134761b37bcf3d29a13571562a74b20536dde3c9a304118121",
    "dryrun-20261006": "989780a5692a2561672adaa765d847aa0337b1f5af5caad8d6bed77efab9c86f",
    "shakedown-20261006": "f1945d22e7cd2737a653bcb74b7ffe608ebe3d72047dad6f7d14f9181eddadba",
}

ALLOWED_ARMS = {"F1": "greedy", "F0": "cv_greedy", "F3": "ladder"}  # sheet 4F's rule names; any other arm is refused
CANDIDATE_SETS: dict[str, tuple[str, ...]] = {
    "valid": ("valid",),
    "valid+impure": ("valid", "impure"),
    "valid+completion": ("valid", "completion"),
    "all_scored": ("valid", "impure", "completion"),
}
QUANTITIES = ("O_K", "O_K_common", "S_K", "A_K", "S_K_mixed", "A_K_mixed", "Op_K", "Ap_K")
C2_SUBSETS = ("all", "no_truncated_loops", "no_truncated_reads")
CALIBRATION_FIELDS = ("corr_v_parent", "sd_dV_over_sigma0", "dT_common")
E_TOL = 1e-9  # the plan's E rule, used for the driver's own S_K check (sheet 4J)

PARTIAL_NAME = "replay_loops.partial.jsonl"
LINES_NAME = "replay_loops.jsonl"
SUMMARY_NAME = "replay_summary.json"


class Refusal(Exception):
    """A refusal (sheet section 8): a message naming the loop or file, exit code two, no final file for the replay."""


class InternalCheckFailed(Exception):
    """The driver's own consistency checks against the reference failed (exit code one)."""


# small helpers ---------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def show(path: Path) -> str:
    """A path for meta.json and the console: relative to the working folder where possible, with forward slashes."""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def clean(obj):
    """JSON-ready copy: numpy scalars to Python, a non-finite float to null (sheet 4O)."""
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


def dump_line(obj: dict) -> str:
    return json.dumps(clean(obj), separators=(",", ":"), allow_nan=False) + "\n"


def write_text_lf(path: Path, text: str) -> str:
    """Write text with LF line endings (bytes); returns the file's sha256."""
    data = text.encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


def dedup(seq) -> list:
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# inputs ledger (meta.json ``inputs``) ----------------------------------------------------------------------------
class Ledger:
    """Every partition.json, spec.json, loop.json and proposals.jsonl read, with sha256; per loop, the number of
    arrays.npz files read and one combined sha256. Kept across resumed sessions; a changed hash is listed."""

    def __init__(self, previous: dict | None):
        prev = previous or {}
        self.files: dict[str, str] = dict(prev.get("files", {}))
        self.arrays: dict[str, dict] = dict(prev.get("arrays", {}))
        self.changed: list[str] = list(prev.get("changed_since_earlier_session", []))

    def read(self, path: Path) -> bytes:
        data = Path(path).read_bytes()
        key = show(path)
        sha = sha256_bytes(data)
        old = self.files.get(key)
        if old is not None and old != sha and key not in self.changed:
            self.changed.append(key)
        self.files[key] = sha
        return data

    def loop_arrays(self, run: str, loop_id: str, entries: list[tuple[str, str]]) -> None:
        lines = sorted({f"{p} {h}" for p, h in entries})
        combined = sha256_bytes("".join(line + "\n" for line in lines).encode("utf-8"))
        key = f"{run}/{loop_id}"
        old = self.arrays.get(key)
        if old is not None and old.get("sha256") != combined and key + " (arrays)" not in self.changed:
            self.changed.append(key + " (arrays)")
        self.arrays[key] = {"files": len(lines), "sha256": combined}

    def to_json(self) -> dict:
        return {"files": self.files, "arrays": self.arrays,
                "arrays_hash_rule": "sha256 of the sorted lines '<arrays_path relative to the loop folder> <sha256>', "
                                    "each ending in LF",
                "changed_since_earlier_session": self.changed}


def parse_json(data: bytes, path: Path):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refusal(f"{show(path)}: not readable as JSON") from None


def parse_jsonl(data: bytes, path: Path) -> list[dict]:
    """Records in order: a torn last line (no final newline) is ignored; a damaged complete line stops the run."""
    out = []
    end = data.rfind(b"\n") + 1
    for i, line in enumerate(data[:end].split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refusal(f"{show(path)}: line {i + 1} is damaged") from None
        if not isinstance(rec, dict):
            raise Refusal(f"{show(path)}: line {i + 1} is not a JSON object")
        out.append(rec)
    return out


# the reference (sheet 3C) ----------------------------------------------------------------------------------------
def load_reference():
    data = REFERENCE_PATH.read_bytes()
    sha = sha256_bytes(data)
    if sha != REFERENCE_SHA256:
        raise Refusal(f"{show(REFERENCE_PATH)}: sha256 {sha} differs from the pin {REFERENCE_SHA256}")
    spec = importlib.util.spec_from_file_location("reference_replay", REFERENCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, sha


# join ids (sheet 4K) ---------------------------------------------------------------------------------------------
def short_id(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:12]


def join_ids(spec: dict, where: str) -> dict:
    from harness import config  # the record library's definition of the experiment key

    try:
        loop_spec = config.LoopSpec.from_json(spec)
        key = config.experiment_key(loop_spec)
        key_id = config.experiment_key_id(loop_spec)
    except Exception as exc:  # an old spec today's harness.config cannot read: a version question for the main session
        raise Refusal(f"{where}: harness.config cannot form the experiment key ({type(exc).__name__})") from None
    cell = {k: v for k, v in key.items() if k != "proposer"}
    variant = key["proposer"]
    setting = {k: v for k, v in cell.items() if k not in ("instance_id", "draw", "n_val")}
    return {"experiment_key_id": key_id, "cell_id": short_id(cell), "variant_id": short_id(variant),
            "setting_id": short_id(setting)}


# per-record helpers (sheet 4D, 4E, 4N) ---------------------------------------------------------------------------
def tag_of(r: dict) -> str | None:
    """valid / impure / completion, in that order of tests; None when not a candidate by status."""
    if r.get("status") == "valid":
        return "valid"
    if r.get("failure_kind") == "impure":
        return "impure"
    if r.get("failed_at") == "completion":
        return "completion"
    return None


def eligible(r: dict, share) -> bool:
    if share is None:
        return True
    if r.get("accept_blocked") is not None:
        return False
    used = [u for u in (r.get("predict_headroom_used"), r.get("stage_b_headroom_used")) if u is not None]
    return not used or max(used) <= share


def m_n_of(spec: dict) -> int:
    return max(spec["prefix_rows"], spec["shadow_R"] * spec["n_val"])


def edits_of(spec: dict, info: dict, recs: list[dict]) -> list[dict]:
    """The calibration edits of one loop (sheet 4N): one per record with a > 0 and status valid."""
    by_a = {r["a"]: r for r in recs}
    sigma0 = info.get("sigma0_ll")
    m_n = m_n_of(spec)
    out = []
    for r in sorted(recs, key=lambda x: x["a"]):
        if not (r["a"] > 0 and r.get("status") == "valid"):
            continue
        pa, ps = r.get("parent_attempt"), r.get("proposal_sha256")
        parent = by_a.get(pa) if pa is not None else None
        is_null = pa is not None and ps is not None and parent is not None and parent.get("proposal_sha256") == ps
        sd = r.get("sd_dV")
        sd_over = None if sd is None or sigma0 is None or sigma0 == 0 else sd / sigma0
        dtp = r.get("dT_ll_prefix")
        if dtp is not None:
            dt_common = dtp
        elif r.get("label_rows") is not None and r.get("label_rows") == m_n:
            dt_common = r.get("dT_ll")
        else:
            dt_common = None
        out.append({"accepted": bool(r.get("accepted")), "null": bool(is_null), "corr_v_parent": r.get("corr_v_parent"),
                    "sd_dV_over_sigma0": sd_over, "dT_common": dt_common})
    return out


# scanning a replay's runs (sheet 4A) -----------------------------------------------------------------------------
def loop_list(run: str, raw_root: Path, committed_root: Path, ledger: Ledger, pins: dict) -> list[str]:
    part = committed_root / run / "partition.json"
    ids = None
    entry = {"path": show(part), "sha256": None, "pin": PARTITION_SHA256.get(run), "status": "absent"}
    if part.is_file():
        data = ledger.read(part)
        entry["sha256"] = sha256_bytes(data)
        if entry["pin"] is None:
            entry["status"] = "no pin"
        else:
            entry["status"] = "ok" if entry["sha256"] == entry["pin"] else "mismatch"
        obj = parse_json(data, part)
        if isinstance(obj, dict) and isinstance(obj.get("loops"), list):
            ids = [str(x) for x in obj["loops"]]
    pins[run] = entry
    if ids is None:  # [from the original's code]: the sorted folder names
        ids = sorted(p.name for p in (raw_root / run / "loops").iterdir() if p.is_dir())
    return dedup(ids)


def expected_loop_id(spec: dict) -> str:
    return (f"{spec['namespace']}-{spec['instance_id']}-d{spec['draw']}-n{spec['n_val']}-{spec['arm']}"
            f"-{spec['disclosure']}-K{spec['K']}-{spec['proposer']['label']}")


def scan_replay(name: str, raw_root: Path, committed_root: Path, ledger: Ledger, pins: dict) -> dict:
    runs = dedup(REPLAYS[name]["runs"])
    missing = [run for run in runs if not (raw_root / run / "loops").is_dir()]
    if missing:
        return {"runs": runs, "missing_runs": missing}
    started = []
    for run in runs:
        for loop_id in loop_list(run, raw_root, committed_root, ledger, pins):
            d = raw_root / run / "loops" / loop_id
            where = f"{run}/{loop_id}"
            spec_path = d / "spec.json"
            if not spec_path.is_file():
                continue  # not started: appears nowhere
            spec = parse_json(ledger.read(spec_path), spec_path)
            try:
                want = expected_loop_id(spec)
            except (KeyError, TypeError):
                raise Refusal(f"{show(spec_path)}: the spec lacks a field of the loop id") from None
            if want != loop_id:
                raise Refusal(f"{show(spec_path)}: the spec names another loop than its folder")
            if spec.get("arm") not in ALLOWED_ARMS:
                raise Refusal(f"{where}: arm outside F1, F0 and F3 (a gated arm is never replayed)")
            info = None
            info_path = d / "loop.json"
            if info_path.is_file():
                info = parse_json(ledger.read(info_path), info_path)
            recs: list[dict] = []
            props_path = d / "proposals.jsonl"
            if props_path.is_file():
                recs = parse_jsonl(ledger.read(props_path), props_path)
            done = isinstance(info, dict) and bool(info.get("done")) and len(recs) >= 1
            e = {"run": run, "loop_id": loop_id, "dir": d, "spec": spec, "info": info, "done": done}
            if done:
                e["ids"] = join_ids(spec, where)
                e["edits"] = edits_of(spec, info, recs)
                e["props_sha256"] = ledger.files[show(props_path)]
            started.append(e)
    namespaces = sorted({e["spec"].get("namespace") for e in started}, key=str)
    if not namespaces:
        raise Refusal(f"replay {name}: no started loop, so no namespace")
    exploratory_flag = REPLAYS[name]["exploratory"]
    if len(namespaces) > 1 and not exploratory_flag:
        raise Refusal(f"replay {name}: its loops span {len(namespaces)} namespaces and the replay is not exploratory")
    return {"runs": runs, "missing_runs": [], "started": started, "namespaces": namespaces,
            "exploratory": bool(exploratory_flag or len(namespaces) > 1)}


# one loop (sheet 4B-4K) -----------------------------------------------------------------------------------------
def replay_loop(e: dict, ref, ledger: Ledger) -> tuple[dict, dict]:
    run, loop_id, d, spec, info = e["run"], e["loop_id"], e["dir"], e["spec"], e["info"]
    where = f"{run}/{loop_id}"
    props_path = d / "proposals.jsonl"
    data = ledger.read(props_path)
    if sha256_bytes(data) != e["props_sha256"]:
        raise Refusal(f"{show(props_path)}: changed while the program ran")
    recs = parse_jsonl(data, props_path)
    recs.sort(key=lambda r: r["a"])
    by_a = {r["a"]: r for r in recs}

    arm = spec["arm"]
    rule = ALLOWED_ARMS[arm]
    n, R, K = spec["n_val"], spec["shadow_R"], spec["K"]
    sigma0 = info.get("sigma0_ll")
    if sigma0 is None or sigma0 == 0:
        raise Refusal(f"{where}: loop.json's sigma0_ll is null or zero")
    su = sigma0 / math.sqrt(n)
    m_n = m_n_of(spec)
    M_full = recs[0].get("T_rows")
    M = M_full if spec["full_scoring"] == "all" else m_n
    if not isinstance(M, int) or isinstance(M, bool):
        raise Refusal(f"{where}: record 0's T_rows is not an integer")
    if R < 1 or M <= n or R * n > M:
        raise Refusal(f"{where}: the row sets do not fit (R below one, M not above n, or R x n above M)")

    # T on the full set (4C) and "T as logged" (4D's T_mixed) enter only O_K, S_K_mixed and A_K_mixed, which the
    # reference computes (its ``full`` map); the driver does not need them.

    # candidates (4D, 4E)
    share = spec.get("accept_predict_headroom")
    f3 = arm == "F3"
    cand: dict[int, dict] = {}
    arrays_read: list[tuple[str, str]] = []
    for r in recs:
        tag = tag_of(r)
        if tag is None or r.get("V_ll") is None or not r.get("arrays_path"):
            continue
        rel = Path(r["arrays_path"])
        path = d / rel
        if not path.is_file():
            raise Refusal(f"{where}: the named {rel.as_posix()} is missing")
        raw = path.read_bytes()
        arrays_read.append((rel.as_posix(), sha256_bytes(raw)))
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            t_ll = z["t_ll"]
            if t_ll.ndim != 1 or t_ll.shape[0] < M:
                raise Refusal(f"{where}: {rel.as_posix()}'s t_ll holds fewer than the common row count")
            t = t_ll[:M].astype(np.float64)
            rows = None
            if f3:
                rows = {"v": z["v_ll"].astype(np.float64), "v2": z["v2_ll"].astype(np.float64),
                        "sh": np.array(z["sh_ll"])}
        total = math.fsum(t.tolist())
        t_loo = [(total - math.fsum(t[s * n:(s + 1) * n].tolist())) / (M - n) for s in range(R)]
        sh_means = r.get("shadow_ll")
        if not isinstance(sh_means, list) or len(sh_means) < R:
            raise Refusal(f"{where}: attempt {r['a']}'s shadow_ll holds fewer than R entries")
        cand[r["a"]] = {"a": r["a"], "tag": tag, "V": r["V_ll"], "V2": r.get("V2_ll"), "cv": r.get("cv_ll"),
                        "T": total / M, "T_loo": t_loo, "S": [float(sh_means[s]) for s in range(R)],
                        "ok": eligible(r, share), "rows": rows}
    ledger.loop_arrays(run, loop_id, arrays_read)
    c0 = cand.get(0)
    if c0 is None or recs[0]["a"] != 0:
        raise Refusal(f"{where}: index 0 is not a candidate (the starting incumbent)")

    def view(c: dict, which: str, s: int, rows_s: dict | None) -> dict:
        if which == "V":
            return {"mean": c["V"], "cv": c["cv"], "rows": c["rows"]["v"] if f3 else None}
        if which == "V2":
            return {"mean": c["V2"], "cv": c["cv"], "rows": c["rows"]["v2"] if f3 else None}
        return {"mean": c["S"][s], "cv": c["cv"], "rows": rows_s[c["a"]] if f3 else None}

    def run_rule(cs: list[dict], which: str, s: int = 0, rows_s: dict | None = None):
        """4G with the reference's ``accepts``: the state (incumbent, count) after each prefix, and the accepted."""
        inc, k = c0, 0
        inc_view = view(c0, which, s, rows_s)
        states = [(inc, k)]
        taken = []
        for c in cs:
            if c["ok"]:
                c_view = view(c, which, s, rows_s)
                if ref.accepts(spec, c_view, inc_view):
                    inc, k, inc_view = c, k + 1, c_view
                    taken.append(c["a"])
            states.append((inc, k))
        return states, taken

    # the real-path check (4H)
    valid_list = []
    for r in recs:
        if r["a"] > 0 and r.get("status") == "valid":
            if r["a"] not in cand:
                raise Refusal(f"{where}: attempt {r['a']} is valid but not a candidate (no scores or arrays)")
            valid_list.append(cand[r["a"]])
    _, taken = run_rule(valid_list, "V")
    logged = [r["a"] for r in recs if r["a"] > 0 and r.get("accepted")]
    real_path_reproduced = taken == logged

    # the reads (4I)
    reached = recs[-1]["k"]
    exit_reason = info.get("exit_reason")
    points = sorted({x for x in (10, 30, 100, 300) if x <= K} | {K})
    reads = []
    for Kp in points:
        if Kp <= reached:
            inc = 0
            for r in recs:
                if r["k"] <= Kp:
                    inc = r["incumbent_after"]
            made = [r["a"] for r in recs if r["a"] > 0 and r["k"] <= Kp]
            reads.append({"K": Kp, "K_read": Kp, "truncated": False, "incumbent": inc, "made": made})
        elif exit_reason == "truncated":
            made = [r["a"] for r in recs if r["a"] > 0]
            trule = spec["truncated_K_rule"]
            final = recs[-1]["incumbent_after"]
            if trule == "carry_forward":
                reads.append({"K": Kp, "K_read": Kp, "truncated": True, "incumbent": final, "made": made})
            elif trule == "read_at_t_max":
                reads.append({"K": Kp, "K_read": reached, "truncated": True, "incumbent": final, "made": made})
            elif trule == "exclude":
                reads.append({"K": Kp, "K_read": None, "truncated": True, "incumbent": None, "made": made})
            else:
                raise Refusal(f"{where}: unknown truncated_K_rule")
    for rd in reads:
        if rd["incumbent"] is not None and rd["incumbent"] not in cand:
            raise Refusal(f"{where}: the incumbent of the read at K={rd['K']} is not a candidate")

    # per candidate set: the lists L, then the per-set shadow replays (one pass per set over the longest list)
    live = [rd for rd in reads if rd["incumbent"] is not None]
    plan: dict[str, dict] = {}
    for cset, tags in CANDIDATE_SETS.items():
        master = [cand[a] for a in sorted(cand) if a > 0 and cand[a]["tag"] in tags]
        master_a = [c["a"] for c in master]
        lists = {}
        for rd in live:
            L = [cand[a] for a in rd["made"] if a in cand and cand[a]["tag"] in tags]
            lists[rd["K"]] = (L, [c["a"] for c in L] == master_a[:len(L)])
        plan[cset] = {"master": master, "lists": lists, "opt": {rd["K"]: [] for rd in live},
                      "k": {rd["K"]: [] for rd in live}}
    if live:
        for s in range(R):
            rows_s = {a: c["rows"]["sh"][s].astype(np.float64) for a, c in cand.items()} if f3 else None
            memo: dict[tuple, list] = {}  # sets with the same candidate list share one pass (no impure or completion)
            for cset in CANDIDATE_SETS:
                p = plan[cset]
                key = tuple(c["a"] for c in p["master"])
                if key not in memo:
                    memo[key] = run_rule(p["master"], "S", s, rows_s)[0]
                states = memo[key]
                for Kp, (L, is_prefix) in p["lists"].items():
                    w, k = states[len(L)] if is_prefix else run_rule(L, "S", s, rows_s)[0][-1]
                    p["opt"][Kp].append((c0["S"][s] - c0["T_loo"][s]) - (w["S"][s] - w["T_loo"][s]))
                    p["k"][Kp].append(k)
    for c in cand.values():  # free the F3 rows before the reference loads its own copies
        c["rows"] = None

    # the reference's quantities (4J)
    try:
        ref_out = ref.replay(d)
    except KeyError as exc:
        raise Refusal(f"{where}: the reference stopped on an absent record key {exc}") from None

    out_reads: dict[str, list] = {}
    for cset in CANDIDATE_SETS:
        got = ref_out.get(cset, {})
        if set(got) != {rd["K"] for rd in live}:
            raise InternalCheckFailed(f"{where} {cset}: the reference's reads differ from the driver's")
        entries = []
        for rd in reads:
            Kp = rd["K"]
            if rd["incumbent"] is None:
                entries.append({"K": Kp, "K_read": rd["K_read"], "truncated": rd["truncated"], "incumbent": None})
                continue
            e8 = got[Kp]
            L, _ = plan[cset]["lists"][Kp]
            opt = plan[cset]["opt"][Kp]
            ks = plan[cset]["k"][Kp]
            s_k = math.fsum(opt) / R
            if abs(s_k - e8["S_K"]) > E_TOL * max(1.0, abs(e8["S_K"])):
                raise InternalCheckFailed(f"{where} {cset} K={Kp}: the per-set values' mean is not the reference's S_K")
            if sum(ks) / R != e8["N_acc_shadow"]:
                raise InternalCheckFailed(f"{where} {cset} K={Kp}: the shadow accept counts differ from the reference")
            n_acc = sum(1 for a in rd["made"] if a in cand and by_a[a].get("accepted"))
            entry = {"K": Kp, "K_read": rd["K_read"], "truncated": rd["truncated"], "incumbent": rd["incumbent"],
                     "n_candidates": len(L), "N_acc": n_acc, "N_acc_shadow": e8["N_acc_shadow"],
                     "O_K": e8["O_K"], "O_K_common": e8["O_K_common"], "S_K": e8["S_K"],
                     "S_K_sd": statistics.stdev(opt) if R > 1 else None, "A_K": e8["A_K"],
                     "S_K_mixed": e8["S_K_mixed"], "A_K_mixed": e8["A_K_mixed"], "Op_K": e8["Op_K"],
                     "Ap_K": e8["Ap_K"]}
            for q in QUANTITIES:
                entry[q + "_SU"] = None if entry[q] is None else entry[q] / su
            entries.append(entry)
        out_reads[cset] = entries

    proposer = spec["proposer"]
    params = proposer.get("params")
    line = {
        "run_id": run, "loop_id": loop_id,
        "experiment": spec["experiment"], "instance_id": spec["instance_id"], "draw": spec["draw"],
        "n_val": spec["n_val"], "arm": arm, "K": K, "full_scoring": spec["full_scoring"],
        "proposer_label": proposer.get("label"), "proposer_kind": proposer.get("kind"),
        "c5_mix": params.get("mix") if isinstance(params, dict) else None,
        "truncated": bool(info.get("truncated") or False),
        **e["ids"],
        "M_common": M, "R": R, "n": n, "su": su, "rule": rule,
        "real_path_reproduced": real_path_reproduced,
        "n_impure": sum(1 for c in cand.values() if c["tag"] == "impure"),
        "n_completion": sum(1 for c in cand.values() if c["tag"] == "completion"),
        "n_headroom_blocked": sum(1 for c in cand.values() if not c["ok"]),
        "rerun_after_scoring": sum(1 for r in recs if r.get("stage_reached") == "scored"),
        "accept_predict_headroom": share,
        "reads": out_reads,
    }
    stats = {"arrays_read": len(arrays_read), "candidates": len(cand)}
    return clean(line), stats


# the replay-level summary (sheet 4L-4N) --------------------------------------------------------------------------
def check(values: list) -> dict:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "z": None, "flag": False}
    mean = math.fsum(vals) / n
    sd = statistics.stdev(vals) if n >= 2 else None
    se = sd / math.sqrt(n) if sd is not None else None
    z = mean / se if se is not None and se != 0 else None
    return {"n": n, "mean": mean, "sd": sd, "se": se, "z": z, "flag": bool(z is not None and abs(z) > 3)}


def c2_check(lines: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for line in lines:
        groups.setdefault((line["setting_id"], line["variant_id"]), []).append(line)
    out = []
    for key in sorted(groups):
        members = groups[key]
        first = members[0]
        if first["proposer_kind"] != "c2":
            continue
        for cset in CANDIDATE_SETS:
            for subset in C2_SUBSETS:
                a_vals, am_vals, count = [], [], 0
                for line in members:
                    if subset == "no_truncated_loops" and line["truncated"]:
                        continue
                    kept = [rd for rd in line["reads"][cset] if rd["incumbent"] is not None and
                            not (subset == "no_truncated_reads" and rd["truncated"])]
                    hit = next((rd for rd in kept if rd["K"] == line["K"]), None)
                    if hit is None:
                        continue
                    count += 1
                    a_vals.append(hit.get("A_K_SU"))
                    am_vals.append(hit.get("A_K_mixed_SU"))
                out.append({"setting_id": key[0], "variant_id": key[1], "proposer_label": first["proposer_label"],
                            "proposer_kind": first["proposer_kind"], "K": first["K"], "candidates": cset,
                            "subset": subset, "loops": count, "A_K": check(a_vals), "A_K_mixed": check(am_vals)})
    return out


def summarize_edits(edits: list[dict]) -> dict:
    m = len(edits)
    out = {"edits": m, "acceptance_rate": (sum(1 for x in edits if x["accepted"]) / m) if m else None,
           "null_edits": sum(1 for x in edits if x["null"])}
    for f in CALIBRATION_FIELDS:
        vals = [x[f] for x in edits if x[f] is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            q25, med, q75 = (float(v) for v in np.quantile(arr, [0.25, 0.5, 0.75]))
            out[f] = {"n": len(vals), "mean": float(np.mean(arr)), "q25": q25, "median": med, "q75": q75}
        else:
            out[f] = {"n": 0, "mean": None, "q25": None, "median": None, "q75": None}
    return out


def calibration_paired(done: list[dict]) -> list[dict]:
    cells: dict[str, list[dict]] = {}
    for e in done:
        cells.setdefault(e["ids"]["cell_id"], []).append(e)
    keys: dict[tuple, dict] = {}
    for cell_id, members in cells.items():
        agents = [e for e in members if e["spec"]["proposer"].get("kind") in ("llm", "scripted")]
        c5s = [e for e in members if e["spec"]["proposer"].get("kind") == "c5"]
        for ag in agents:
            for c5 in c5s:
                key = (ag["ids"]["setting_id"], ag["spec"]["n_val"], ag["ids"]["variant_id"], c5["ids"]["variant_id"])
                g = keys.setdefault(key, {"cells": [], "agents": [], "c5s": []})
                if cell_id not in g["cells"]:
                    g["cells"].append(cell_id)
                for side, e in (("agents", ag), ("c5s", c5)):
                    if not any(x["run"] == e["run"] and x["loop_id"] == e["loop_id"] for x in g[side]):
                        g[side].append(e)
    out = []
    for key in sorted(keys, key=lambda k: tuple(str(p) for p in k)):
        g = keys[key]
        first_params = g["c5s"][0]["spec"]["proposer"].get("params")
        c5_mix = first_params.get("mix") if isinstance(first_params, dict) else None
        for subset in ("all", "no_null"):
            def pooled(side: str) -> list[dict]:
                edits = [x for e in g[side] for x in e["edits"]]
                return [x for x in edits if not x["null"]] if subset == "no_null" else edits
            out.append({
                "setting_id": key[0], "n_val": key[1], "agent_variant": key[2], "c5_variant": key[3],
                "agent_label": "/".join(sorted({e["spec"]["proposer"].get("label") for e in g["agents"]})),
                "c5_label": "/".join(sorted({e["spec"]["proposer"].get("label") for e in g["c5s"]})),
                "c5_mix": c5_mix, "subset": subset, "cells": len(set(g["cells"])),
                "agent": summarize_edits(pooled("agents")), "c5": summarize_edits(pooled("c5s")),
            })
    return out


def replay_summary(scan: dict, lines: list[dict]) -> dict:
    started = scan["started"]
    done = [e for e in started if e["done"]]
    counts: dict[str, int] = {}
    for e in done:
        counts[e["ids"]["experiment_key_id"]] = counts.get(e["ids"]["experiment_key_id"], 0) + 1
    return {
        "run_ids": scan["runs"],
        "namespaces": scan["namespaces"],
        "exploratory": scan["exploratory"],
        "pending": [e["loop_id"] for e in started if not e["done"]],
        "skipped": [{"loop_id": e["loop_id"], "why": "no shadow sets"} for e in done if e["spec"]["shadow_R"] < 1],
        "duplicate_experiment_keys": sorted(k for k, v in counts.items() if v > 1),
        "real_path_not_reproduced": [line["loop_id"] for line in lines if not line["real_path_reproduced"]],
        "c2_check": c2_check(lines),
        "calibration_paired": calibration_paired(done),
    }


# the partial file (sheet section 8, resuming) --------------------------------------------------------------------
def read_partial(path: Path) -> dict[tuple, dict]:
    if not path.exists():
        return {}
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):  # a torn last line from a killed session: drop it so appends stay whole
        with open(path, "r+b") as f:
            f.truncate(end)
        data = data[:end]
    out = {}
    for i, raw in enumerate(data.split(b"\n")[:-1]):
        try:
            line = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refusal(f"{show(path)}: line {i + 1} is damaged") from None
        out[(line["run_id"], line["loop_id"])] = line
    return out


# git and meta ----------------------------------------------------------------------------------------------------
def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        tracked = git("status", "--porcelain", "--untracked-files=no")
        module = git("status", "--porcelain", "--", "analysis/rederive/replay.py").strip()
        return {"git_commit": commit, "git_dirty": bool(tracked.strip()),
                "module_git_status": module[:2] if module else "committed, unchanged"}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None, "module_git_status": None}


NOTES = {
    "reference": "tests/reference_replay.py, imported unchanged after the pin check; its replay(loop folder) gives "
                 "the quantities marked Reference in sheet 4J, its accepts the real-path check (4H) and the per-set "
                 "shadow replays behind S_K_sd, whose mean is checked against the reference's S_K (E tolerance).",
    "driver_choices": [
        "A refusal stops the program (exit 2) after writing meta.json; replays finished before it keep their files.",
        "A replay whose final replay_loops.jsonl exists is not redone or rewritten (status 'final exists'); the "
        "program goes on with the other replays and the exit code is not changed by it.",
        "A replay with a missing run folder is not written, listed under not_written, and the program goes on.",
        "The missing-arrays refusal is checked for the arrays the replay reads (the candidates' arrays_path).",
        "The gated-arm and loop-id refusals are checked for every started loop of the replay.",
        "A record key the reference reads directly and the record lacks (sheet open point 6) is a refusal.",
        "join ids: harness.config.experiment_key / experiment_key_id of LoopSpec.from_json(spec); importing "
        "harness.config loads harness.rules transitively, which this driver never calls.",
        "calibration summaries hold, per quantity, an object {n, mean, q25, median, q75}; mean is numpy's mean and "
        "the quantiles numpy's default (linear) method.",
        "c2_check means are exact sums (math.fsum) over n; sds are statistics.stdev (ddof one).",
        "S_K_sd is statistics.stdev over the R per-set values (ddof one); null when R is one.",
    ],
}


class Meta:
    def __init__(self, out: Path, command: list[str], replays: list[str]):
        self.path = out / "meta.json"
        prev = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.data = prev
        self.ledger = Ledger(prev.get("inputs"))
        self.t0 = time.process_time()
        gs = git_state()
        self.session = {"start_utc": utc_now(), "end_utc": None, "cpu_seconds": 0.0, "command": command,
                        "replays_requested": replays, **gs, "exit": None}
        self.data.setdefault("sessions", []).append(self.session)
        self.data.setdefault("replays", {})
        self.data.setdefault("partition_pins", {})
        self.data.setdefault("outputs", {})

    def write(self, exit_code: int | None = None) -> str:
        self.session["end_utc"] = utc_now()
        self.session["cpu_seconds"] = time.process_time() - self.t0
        if exit_code is not None:
            self.session["exit"] = exit_code
        d = self.data
        sessions = d["sessions"]
        ordered = {
            "unit": "replay",
            "git_commit": self.session["git_commit"], "git_dirty": self.session["git_dirty"],
            "module_git_status": self.session["module_git_status"],
            "command": self.session["command"],
            "start_utc": sessions[0]["start_utc"], "end_utc": self.session["end_utc"],
            "cpu_seconds": math.fsum(float(s.get("cpu_seconds") or 0.0) for s in sessions),
            "sessions": sessions,
            "python": platform.python_version(), "numpy": np.__version__,
            "reference": d.get("reference"),
            "partition_pins": d["partition_pins"],
            "replays": d["replays"],
            "not_written": sorted(k for k, v in d["replays"].items() if v.get("status") == "not written"),
            "inputs": self.ledger.to_json(),
            "outputs": d["outputs"],
            "notes": NOTES,
        }
        for extra in ("refusals", "internal_check_failures"):
            if d.get(extra):
                ordered[extra] = d[extra]
        self.data = ordered
        text = json.dumps(clean(ordered), indent=1, allow_nan=False) + "\n"
        return write_text_lf(self.path, text)


# one replay ------------------------------------------------------------------------------------------------------
def run_replay(name: str, args, out: Path, ref, meta: Meta, deadline: float | None) -> str:
    """'complete', 'stopped' (max minutes), 'not written', or 'final exists'."""
    rdir = out / name
    entry = meta.data["replays"].setdefault(name, {})
    entry.update({"runs": list(dedup(REPLAYS[name]["runs"])), "exploratory_flag": REPLAYS[name]["exploratory"],
                  "official_machine": REPLAYS[name]["machine"]})
    if (rdir / LINES_NAME).exists():
        print(f"replay {name}: final {show(rdir / LINES_NAME)} exists; refused (not redone)")
        entry["last_session_status"] = "final exists"
        return "final exists"
    pins: dict = {}
    scan = scan_replay(name, Path(args.raw_root), Path(args.committed_root), meta.ledger, pins)
    meta.data["partition_pins"].update(pins)
    if scan["missing_runs"]:
        entry.update({"status": "not written", "missing_runs": scan["missing_runs"], "complete": False})
        print(f"replay {name}: not written; {len(scan['missing_runs'])} run folder(s) missing: "
              + ", ".join(show(Path(args.raw_root) / r / "loops") for r in scan["missing_runs"]))
        return "not written"
    bad_pins = [run for run in scan["runs"] if pins.get(run, {}).get("status") != "ok"]
    started = scan["started"]
    done = [e for e in started if e["done"]]
    todo = [e for e in done if e["spec"]["shadow_R"] >= 1]
    skipped = [e for e in done if e["spec"]["shadow_R"] < 1]
    rdir.mkdir(parents=True, exist_ok=True)
    partial_path = rdir / PARTIAL_NAME
    have = read_partial(partial_path)
    wanted = {(e["run"], e["loop_id"]) for e in todo}
    extra = sum(1 for k in have if k not in wanted)
    entry.update({"status": "in progress", "missing_runs": [], "loops_started": len(started), "loops_done": len(done),
                  "loops_to_replay": len(todo), "loops_skipped": len(skipped),
                  "loops_pending": len(started) - len(done), "unverified": bool(bad_pins),
                  "unverified_runs": bad_pins, "partial_lines_not_in_replay": extra, "complete": False})
    print(f"replay {name}: runs {len(scan['runs'])}; loops started {len(started)}, done {len(done)}, "
          f"to replay {len(todo)}, skipped {len(skipped)}, pending {len(started) - len(done)}; "
          f"already in the partial file {sum(1 for k in have if k in wanted)}")
    if bad_pins:
        print(f"  partition.json absent, unpinned or not matching its pin for {len(bad_pins)} run(s): lines marked "
              f"unverified in meta.json")
    times = list(entry.get("seconds_per_loop", []))
    with open(partial_path, "ab") as f:
        left = [e for e in todo if (e["run"], e["loop_id"]) not in have]
        for i, e in enumerate(left):
            t_start = time.perf_counter()
            line, stats = replay_loop(e, ref, meta.ledger)
            f.write(dump_line(line).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
            have[(e["run"], e["loop_id"])] = line
            secs = time.perf_counter() - t_start
            times.append(secs)
            print(f"  [{i + 1}/{len(left)}] {e['run']}/{e['loop_id']}: arrays read {stats['arrays_read']}, "
                  f"{secs:.1f} s", flush=True)
            if deadline is not None and time.monotonic() >= deadline and i + 1 < len(left):
                entry["seconds_per_loop"] = times
                entry["loops_in_partial"] = sum(1 for k in have if k in wanted)
                print(f"replay {name}: stopped after the max minutes; rerun the same command to resume")
                return "stopped"
    entry["seconds_per_loop"] = times
    lines = [have[(e["run"], e["loop_id"])] for e in todo]
    lines_sha = write_text_lf(rdir / LINES_NAME, "".join(dump_line(x) for x in lines))
    summary = replay_summary(scan, lines)
    summary_sha = write_text_lf(rdir / SUMMARY_NAME, json.dumps(clean(summary), indent=1, allow_nan=False) + "\n")
    partial_path.unlink()
    meta.data["outputs"][show(rdir / LINES_NAME)] = lines_sha
    meta.data["outputs"][show(rdir / SUMMARY_NAME)] = summary_sha
    entry.update({"status": "complete", "complete": True, "lines": len(lines), "loops_in_partial": None})
    print(f"  wrote {show(rdir / LINES_NAME)} sha256 {lines_sha}")
    print(f"  wrote {show(rdir / SUMMARY_NAME)} sha256 {summary_sha}")
    return "complete"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.replay", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--committed-root", default="results/loops")
    ap.add_argument("--replay", nargs="+", choices=sorted(REPLAYS), default=list(OFFICIAL_REPLAYS))
    ap.add_argument("--max-minutes", type=float, default=None)
    args = ap.parse_args(argv)
    replays = dedup(args.replay)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    command = ["python", "-m", "analysis.rederive.replay", *(sys.argv[1:] if argv is None else argv)]
    deadline = None if args.max_minutes is None else time.monotonic() + 60.0 * args.max_minutes
    meta = Meta(out, command, replays)
    code = 0
    current = None
    try:
        ref_sha = sha256_bytes(REFERENCE_PATH.read_bytes())
        meta.data["reference"] = {"path": "tests/reference_replay.py", "sha256": ref_sha, "pin": REFERENCE_SHA256,
                                  "pin_ok": ref_sha == REFERENCE_SHA256}
        ref, _ = load_reference()
        for name in replays:
            current = name
            status = run_replay(name, args, out, ref, meta, deadline)
            meta.write()
            if status == "stopped":
                break
            if deadline is not None and time.monotonic() >= deadline and name != replays[-1]:
                print("stopped after the max minutes before the next replay; rerun the same command to resume")
                break
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        if current is not None:
            entry = meta.data["replays"].setdefault(current, {})
            entry.update({"status": "refused", "refusal": str(exc), "complete": False})
        meta.data.setdefault("refusals", []).append(str(exc))
        code = 2
    except InternalCheckFailed as exc:
        print(f"INTERNAL CHECK FAILED: {exc}", file=sys.stderr)
        meta.data.setdefault("internal_check_failures", []).append(str(exc))
        code = 1
    finally:
        sha = meta.write(code)
        if meta.ledger.changed:
            print(f"inputs whose hash changed since an earlier session: {len(meta.ledger.changed)}")
        print(f"meta {show(meta.path)} sha256 {sha}")
    return code


if __name__ == "__main__":
    sys.exit(main())
