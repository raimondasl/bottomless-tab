"""The re-derivation's `strategy` unit (sheet `docs/rederive/strategy.md`), written blind to the original code.

It re-derives, from stored records only:
- the strategy tags' counts and shares (C103) for the luna F1 grid (`m2-f1-grid`) and D2 (`m2-d2`);
- the researcher's spot-read counts (C103 `spot_rows`, `spot_agree`);
- the strategy-level Occam audit's reading (C82): sensitivity and specificity of the mean-rule flag against the truth
  E1 > 2 SU, with Wilson and two-stage cluster bootstrap intervals, and the failed reproductions;
- two settings: the bootstrap's B (C82 `boot_B`) and the spot check's SE multiple (C04 `se_mult`).

Two modes (sheet section 8):
- main (the official N100 run): `python -m analysis.rederive.strategy --out DIR --loops-views DIR [...]`, writing
  `DIR/values.json` and `DIR/meta.json`;
- `--mode accepted` (285H): `python -m analysis.rederive.strategy --mode accepted --out DIR --source-run m2-d2
  --manifest FILE [--raw-root ...] [--loops-views DIR]`, writing `DIR/accepted-<source run>.json` (format (a) of sheet
  3E: attempt numbers and counts only) and `DIR/meta.json`.

The console shows only paths, sha256s, the numbers of tokens computed and not computed, and refusal reasons naming
rules and ids. Single-threaded; standard library and numpy only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

GRID = "m2-f1-grid"
D2 = "m2-d2"
K_READ = 100                      # the read at K = 100 (4D, 4G)
TAGS = tuple(range(1, 13))        # 4B
SPOT_LOOPS = 50                   # 4F
SPOT_ATTEMPTS = 10
SPOT_LOOP_SEED = "bottomless-strategy-tag-spotread-v1"
SPOT_ATTEMPT_SEED = "bottomless-strategy-tag-spotread-attempts-v1"
AUDIT_B = 32                      # the description budget (3G, PREREG.md:770)
AUDIT_K = 3                       # reproductions per loop
FLAG_THRESHOLD = 0.05             # 4H, strictly greater
TRUTH_SU = 2.0                    # 4I, strictly greater
Z = 1.959963984540054             # 4K
LEVEL = 0.95                      # 4L
SEED = 20261016                   # PREREG.md:1123
SEED_PARTS = ("inference", "strategy-audit")   # sheet section 6
B_DEFAULT = 2000                  # PREREG.md:1123: "use 2,000 replicates from seed 20261016"
B_LINE = 1123
B_TEXT = "2,000 replicates from seed 20261016"
C04_PATTERN = re.compile(r"within (\d+) combined Monte Carlo SEs")
FORMAT_A = "bottomless-rederive-strategy-accepted-v1"
FORMAT_B = "bottomless-m4-accepted-attempts-v1"
AUDIT_FILTER = {"arm": "F1", "disclosure": "D1", "K": 100, "proposer_kind": "llm", "model_requested": "gpt-6-luna"}

# 3K: pins by role (what the file is), so a moved file is still checked
ROLE_PINS = {
    "tag units": "d91a88b9ee8d3234fef7ad3ad09a5d08d0775aa5cdd5ae8dad82f1f7dbe5ec17",
    f"manifest {GRID}": "b8c652c0a58cb78997a295858ab38f130bec7053b155cc9b007923f5e1556fcc",
    f"manifest {D2}": "c3d0106135cca4033b8c5c169867aeb7d1339fcd25769b35388a9e78d9732885",
    "accepted file format (b)": "d95290443ee9a84c3abd3db85eca9a9d9f9698827ea3ce3740bdb53bd5455402",
    "verdicts": "9f201170c83f6ce3daa2ac58f005d51537782de0029f2f06a47eea37b793cbe6",
    "audit units": "230f3da6d6e2764970dba9d1319af67f2a32a7c0c99603a55ed412ed8be119fc",
    "PREREG.md": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    f"design config {D2}": "1d465d20b809d319b9ef0f65d6f9f80d9d79c6237eae6778e77b8bc6fcad7651",
    f"design config {GRID}": "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353",
}
VIEW_OF_RUN = {GRID: "m2-f1-grid", D2: "d2"}


def token_ids() -> list[str]:
    ids = ["C04.se_mult"]
    for s in ("d2", "grid"):
        ids.append(f"C103.{s}_acc")
        ids += [f"C103.{s}_acc_t{t}" for t in TAGS]
        ids += [f"C103.{s}_all_t{t}" for t in TAGS]
        if s == "d2":
            ids.append("C103.d2_loops")
        ids += [f"C103.{s}_parse_fail", f"C103.{s}_reply_fail", f"C103.{s}_tagged"]
    ids += ["C103.spot_agree", "C103.spot_rows"]
    ids += ["C82.boot_B", "C82.failed_repro", "C82.failed_repro_loops",
            "C82.sens", "C82.sens_boot_hi", "C82.sens_boot_lo", "C82.sens_boot_undef", "C82.sens_k", "C82.sens_n",
            "C82.sens_wilson_hi", "C82.sens_wilson_lo",
            "C82.spec", "C82.spec_boot_hi", "C82.spec_boot_lo", "C82.spec_k", "C82.spec_n",
            "C82.spec_wilson_hi", "C82.spec_wilson_lo"]
    return ids


# ---------------------------------------------------------------------------------------------------------------
class Refusal(Exception):
    """A refusal: the message names the rule and counts or ids only, never a value."""


def refuse(rule: str, what: str = "") -> None:
    raise Refusal(f"{rule}: {what}" if what else rule)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def norm_key(p: Path) -> str:
    return os.path.normcase(os.path.abspath(p))


def disp(p: Path) -> str:
    """Repository-relative path with forward slashes, or `~`-relative outside it, else absolute."""
    ap = Path(os.path.abspath(p))
    try:
        return ap.relative_to(REPO).as_posix()
    except ValueError:
        pass
    try:
        return "~/" + ap.relative_to(Path(os.path.expanduser("~"))).as_posix()
    except ValueError:
        return ap.as_posix()


def resolve_pin_path(s: str) -> Path:
    if s.startswith("~"):
        return Path(os.path.expanduser(s))
    p = Path(s)
    return p if p.is_absolute() else REPO / p


def git_state() -> dict:
    out = {"commit": None, "dirty_tracked": None}
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                                       check=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                            text=True, check=True).stdout
        out["dirty_tracked"] = bool(st.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


def parse_jsonl_bytes(data: bytes, where: str) -> list[dict]:
    """4A: complete lines in order; a last line without a final newline is a torn write and is ignored; a damaged
    complete line stops the run."""
    out = []
    body = data[:data.rfind(b"\n") + 1]
    for i, line in enumerate(body.split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            refuse("4A: damaged JSONL line", f"{where} line {i + 1}")
        if not isinstance(rec, dict):
            refuse("4A: JSONL line is not an object", f"{where} line {i + 1}")
        out.append(rec)
    return out


class Ctx:
    """Reads every input through one place: records its path and sha256, and checks the pins (3K, --pins)."""

    def __init__(self, try_mode: bool, pin_files: list[Path]):
        self.try_mode = try_mode
        self.inputs: list[dict] = []
        self._seen: set[str] = set()
        self.pin_checks: list[dict] = []
        self.path_pins: dict[str, list[tuple[str, str, str]]] = defaultdict(list)   # key -> (path, sha, source)
        self._path_pins_hit: set[str] = set()
        for pf in pin_files:
            data = Path(pf).read_bytes()
            self._record(Path(pf), data, "pins file")
            try:
                obj = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                refuse("3A: --pins file is not JSON", disp(Path(pf)))
            items = obj.get("inputs") if isinstance(obj, dict) else None
            if not isinstance(items, list):
                refuse("3A: --pins file has no `inputs` list", disp(Path(pf)))
            for it in items:
                if not (isinstance(it, dict) and isinstance(it.get("path"), str) and isinstance(it.get("sha256"), str)):
                    refuse("3A: --pins entry without path and sha256", disp(Path(pf)))
                k = norm_key(resolve_pin_path(it["path"]))
                self.path_pins[k].append((it["path"], it["sha256"].lower(), disp(Path(pf))))

    def _record(self, path: Path, data: bytes, role: str) -> str:
        sha = sha256_bytes(data)
        k = norm_key(path)
        if k not in self._seen:
            self._seen.add(k)
            self.inputs.append({"path": disp(path), "sha256": sha, "role": role})
        return sha

    def check_pin(self, role: str, path: Path, expected: str, found: str, source: str) -> None:
        match = expected == found
        self.pin_checks.append({"role": role, "path": disp(path), "expected": expected, "found": found,
                                "match": match, "source": source, "enforced": not self.try_mode})
        if not match and not self.try_mode:
            refuse("3K: pin mismatch", f"{role} ({disp(path)})")

    def read(self, path: Path, role: str) -> bytes:
        path = Path(path)
        if not path.is_file():
            refuse("3A: input file missing", f"{role} ({disp(path)})")
        data = path.read_bytes()
        sha = self._record(path, data, role)
        if role in ROLE_PINS:
            self.check_pin(role, path, ROLE_PINS[role], sha, "sheet 3K")
        k = norm_key(path)
        for pin_path, expected, src in self.path_pins.get(k, []):
            self._path_pins_hit.add(k)
            self.check_pin(role, path, expected, sha, f"--pins {src}")
        return data

    def read_json(self, path: Path, role: str):
        data = self.read(path, role)
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            refuse("4A: damaged JSON file", disp(Path(path)))

    def read_jsonl(self, path: Path, role: str) -> list[dict]:
        return parse_jsonl_bytes(self.read(path, role), disp(Path(path)))

    def pins_not_read(self) -> list[dict]:
        out = []
        for k, lst in self.path_pins.items():
            if k not in self._path_pins_hit:
                out += [{"path": p, "sha256": s, "source": src} for p, s, src in lst]
        return out


# ---------------------------------------------------------------------------------------------------------------
# 3C: pack manifests
def validate_manifest(m, run: str, where: str) -> list[dict]:
    if not isinstance(m, dict):
        refuse("3C: manifest is not an object", where)
    if not (is_int(m.get("version")) and m["version"] == 2):
        refuse("3C: manifest version must be 2", where)
    if m.get("source_run") != run:
        refuse("3C: manifest source_run differs from its run", where)
    loops = m.get("loops")
    if not isinstance(loops, list):
        refuse("3C: manifest has no loops list", where)
    seen = set()
    for e in loops:
        if not isinstance(e, dict) or not isinstance(e.get("loop_id"), str):
            refuse("3C: manifest loop entry without a loop_id", where)
        lid = e["loop_id"]
        if lid in seen:
            refuse("3C: loop_id repeats in the manifest", f"{where} {lid}")
        seen.add(lid)
        att = e.get("attempts")
        if not isinstance(att, list) or not all(is_int(a) and a > 0 for a in att):
            refuse("3C: attempts must be a list of integers > 0", f"{where} {lid}")
        if len(set(att)) != len(att):
            refuse("3C: attempts repeat", f"{where} {lid}")
        rf = e.get("reply_failures")
        if not (is_int(rf) and rf >= 0):
            refuse("3C: reply_failures must be an integer >= 0", f"{where} {lid}")
    return loops


# 3D / 4C / 4D: one loop's raw records
def loop_from_records(recs: list[dict], where: str) -> dict:
    if not recs:
        refuse("3D: loop has no records", where)
    for r in recs:
        for f in ("a", "k", "accepted"):
            if f not in r:
                refuse("4D: record missing a, k or accepted", where)
        if not (is_int(r["a"]) and is_int(r["k"])):
            refuse("4A: a or k is not a JSON integer", where)
    recs = sorted(recs, key=lambda r: r["a"])
    a_list = [r["a"] for r in recs]
    if len(set(a_list)) != len(a_list):
        refuse("3D: an attempt index repeats", where)
    reached = recs[-1]["k"]
    made = [r for r in recs if r["k"] <= K_READ] if K_READ <= reached else recs
    accepted = sorted(r["a"] for r in made if r["a"] > 0 and r["accepted"] is True)
    with_code = sorted(r["a"] for r in recs
                       if r["a"] > 0 and isinstance(r.get("code_path"), str) and r["code_path"] != "")
    reply = sum(1 for r in recs if r["a"] > 0 and r.get("status") == "failed" and r.get("failure_stage") == "reply")
    return {"accepted": accepted, "with_code": with_code, "reply_failures": reply}


def read_raw_loop(ctx: Ctx, raw_root: Path, run: str, loop_id: str) -> dict:
    d = Path(raw_root) / run / "loops" / loop_id
    where = f"{run}/{loop_id}"
    lj, pj = d / "loop.json", d / "proposals.jsonl"
    if not lj.is_file() or not pj.is_file():
        refuse("3D: listed loop's records missing", where)
    loop = ctx.read_json(lj, "loop.json")
    if not isinstance(loop, dict) or loop.get("done") is not True:
        refuse("4C: listed loop is not done", where)
    recs = ctx.read_jsonl(pj, "proposals.jsonl")
    return loop_from_records(recs, where)


# 3F: the loops reader's views
def view_file(base: Path, name: str) -> Path:
    for cand in (Path(base) / "views" / f"{name}.jsonl", Path(base) / f"{name}.jsonl"):
        if cand.is_file():
            return cand
    refuse("3F: view file not found", name)


def read_view(ctx: Ctx, base: Path, name: str) -> list[dict]:
    lines = ctx.read_jsonl(view_file(base, name), f"loops view {name}")
    seen = set()
    for ln in lines:
        key = (ln.get("run_id"), ln.get("loop_id"))
        if not (isinstance(key[0], str) and isinstance(key[1], str)):
            refuse("3F: view line without run_id and loop_id", name)
        if key in seen:
            refuse("3F: view line repeats", f"{name} {key[0]}/{key[1]}")
        seen.add(key)
    return lines


def read_at_100(line: dict, where: str):
    reads = line.get("reads")
    if not isinstance(reads, list):
        return None
    hits = [r for r in reads if isinstance(r, dict) and is_int(r.get("K")) and r["K"] == K_READ]
    if len(hits) > 1:
        refuse("3F: more than one read at K = 100", where)
    return hits[0] if hits else None


def check_view_accepted(view_lines: list[dict], run: str, view_name: str, per_loop: dict[str, list[int]]) -> None:
    """4D: each loop's accepted count must equal the view's n_accepted at its K = 100 read."""
    idx = {(ln["run_id"], ln["loop_id"]): ln for ln in view_lines}
    for lid, acc in per_loop.items():
        ln = idx.get((run, lid))
        if ln is None:
            refuse("4D: loop missing from the view", f"{view_name} {run}/{lid}")
        rd = read_at_100(ln, f"{run}/{lid}")
        if rd is None or not is_int(rd.get("n_accepted")):
            refuse("4D: the view's K = 100 read has no n_accepted", f"{view_name} {run}/{lid}")
        if rd["n_accepted"] != len(acc):
            refuse("4D: accepted count differs from the view's n_accepted", f"{view_name} {run}/{lid}")


# ---------------------------------------------------------------------------------------------------------------
# 4F: the spot-read draw
def spot_rows(manifests: list[tuple[str, list[dict]]]) -> list[str]:
    ranked = []
    for run, loops in manifests:
        for e in loops:
            rank = sha256_bytes(f"{SPOT_LOOP_SEED}|{run}|{e['loop_id']}".encode("utf-8"))
            ranked.append((rank, run, e))
    ranked.sort(key=lambda x: x[0])
    rows = []
    for _rank, run, e in ranked[:SPOT_LOOPS]:
        lid = e["loop_id"]
        ar = sorted(e["attempts"], key=lambda a: sha256_bytes(
            f"{SPOT_ATTEMPT_SEED}|{run}|{lid}|{a}".encode("utf-8")))
        for a in sorted(ar[:SPOT_ATTEMPTS]):
            rows.append(f"{run}/{lid}/a{a:04d}")
    return rows


def read_verdicts(data: bytes, drawn: list[str], where: str) -> int:
    """3H / 4F: count the drawn rows whose verdict is `agree`. Nothing from the file is printed."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        refuse("3H: verdict file is not UTF-8", where)
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if any(f.strip() for f in r)]
    if not rows:
        refuse("3H: verdict file has no header", where)
    header = [h.strip().lower() for h in rows[0]]
    if header.count("row_id") != 1 or header.count("verdict") != 1:
        refuse("3H: verdict file must name row_id and verdict exactly once", where)
    ci, cv = header.index("row_id"), header.index("verdict")
    drawn_set = set(drawn)
    verdict_of: dict[str, str] = {}
    for r in rows[1:]:
        rid = r[ci].strip() if ci < len(r) else ""
        v = r[cv].strip().lower() if cv < len(r) else ""
        if rid not in drawn_set:
            refuse("4F: a verdict row id is not drawn", where)
        if rid in verdict_of:
            refuse("4F: a drawn row id appears twice", where)
        if v not in ("agree", "disagree", ""):
            refuse("4F: a verdict is other than agree, disagree or empty", where)
        verdict_of[rid] = v
    if any(rid not in verdict_of for rid in drawn):
        refuse("4F: a drawn row id is missing from the verdict file", where)
    return sum(1 for rid in drawn if verdict_of[rid] == "agree")


# ---------------------------------------------------------------------------------------------------------------
# 4K, 4L, section 6
def wilson(k: int, n: int) -> tuple[float, float]:
    z = Z
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def seed_sequence_entropy() -> list[int]:
    return [SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in SEED_PARTS]


def multiplicities(cell_instance: list[str], B: int) -> np.ndarray:
    """g3-interface 6.2 on cells: instances with replacement, then cells within each drawn instance."""
    order: list[str] = []
    groups: dict[str, list[int]] = {}
    for c, inst in enumerate(cell_instance):
        if inst not in groups:
            groups[inst] = []
            order.append(inst)
        groups[inst].append(c)
    garr = [np.asarray(groups[i], dtype=np.int64) for i in order]
    n_groups = len(garr)
    G = np.random.default_rng(np.random.SeedSequence(seed_sequence_entropy()))
    W = np.zeros((B, len(cell_instance)), dtype=np.int64)
    for b in range(B):
        drawn = [0] if n_groups == 1 else G.integers(0, n_groups, n_groups)
        row = W[b]
        for g in drawn:
            cells = garr[int(g)]
            s = len(cells)
            idx = G.integers(0, s, s)
            np.add.at(row, cells[idx], 1)
    return W


def percentile_interval(vals: np.ndarray) -> tuple[float, float]:
    q = (1 - LEVEL) / 2
    return float(np.quantile(vals, q)), float(np.quantile(vals, 1 - q))


# ---------------------------------------------------------------------------------------------------------------
class Out:
    def __init__(self):
        self.values: dict = {}
        self.notes: dict = {}
        self.not_computed: dict = {}

    def put(self, tid: str, value, note: str | None = None) -> None:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            self.nc(tid, "undefined or non-finite value", note)
            return
        self.values[tid] = value
        self.not_computed.pop(tid, None)
        if note:
            self.notes[tid] = note

    def nc(self, tid: str, reason: str, note: str | None = None) -> None:
        self.values.pop(tid, None)
        self.not_computed[tid] = reason
        if note:
            self.notes[tid] = note

    def note(self, tid: str, text: str) -> None:
        self.notes[tid] = f"{self.notes[tid]} {text}" if tid in self.notes else text


def write_bytes_lf(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    Path(path).write_bytes(data)
    return sha256_bytes(data)


def dump_json(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------------------------------------------
def tag_part(ctx: Ctx, out: Out, args, meta: dict) -> None:
    """3B-3F, 4C-4F: the tag shares, the counts, and the spot-read."""
    tag_dir = Path(args.tag_root) / args.tag_run
    units_list = ctx.read_jsonl(tag_dir / "units.jsonl", "tag units")
    units: dict[str, dict] = {}
    for u in units_list:
        uid = u.get("unit")
        if not isinstance(uid, str):
            refuse("3B: tag unit without a unit id", disp(tag_dir / "units.jsonl"))
        if uid not in units:                     # the first line of a unit wins
            units[uid] = u
    tmeta = ctx.read_json(tag_dir / "meta.json", "tag run meta")
    packs = (tmeta.get("params") or {}).get("packs") if isinstance(tmeta, dict) else None
    if not isinstance(packs, list) or not all(isinstance(p, dict) for p in packs):
        refuse("3B: tag run meta has no params.packs list", disp(tag_dir / "meta.json"))
    pack_runs = [p.get("source_run") for p in packs]
    exact = sorted(pack_runs) == sorted([D2, GRID])
    meta["checks"]["tag_meta_packs_are_grid_and_d2"] = exact
    if not exact and not ctx.try_mode:
        refuse("3K: the tag run's params.packs must list exactly m2-d2 and m2-f1-grid", args.tag_run)
    # the source runs and their roles (a try may use the tagger's smoke, whose one pack stands in for the grid)
    if GRID in pack_runs:
        grid_run = GRID
    else:
        others = [r for r in pack_runs if isinstance(r, str) and r != D2]
        grid_run = others[0] if others else None
    d2_run = D2 if D2 in pack_runs else None
    roles = [("grid", grid_run), ("d2", d2_run)]
    meta["source_runs"] = {k: v for k, v in roles}

    manifests: dict[str, list[dict]] = {}
    manifest_sha: dict[str, str] = {}
    for role, run in roles:
        if run is None:
            continue
        mpath = Path(args.packs_dir) / f"strategy-tag-{run}.manifest.json"
        mdata = ctx.read(mpath, f"manifest {run}")
        manifest_sha[run] = sha256_bytes(mdata)
        try:
            mobj = json.loads(mdata.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            refuse("4A: damaged JSON file", disp(mpath))
        manifests[run] = validate_manifest(mobj, run, disp(mpath))
        pk = [p for p in packs if p.get("source_run") == run]
        ok = len(pk) == 1 and pk[0].get("manifest_sha256") == manifest_sha[run]
        meta["checks"][f"tag_meta_pack_manifest_sha256_matches_{run}"] = ok
        if not ok and not ctx.try_mode:
            refuse("3B: the manifest read is not the one the tag run recorded", run)
        if len(pk) == 1:
            meta["checks"][f"tag_meta_pack_loops_matches_{run}"] = pk[0].get("loops") == len(manifests[run])
            zip_ok = isinstance(mobj.get("zip"), dict) and pk[0].get("zip_sha256") == mobj["zip"].get("sha256")
            meta["checks"][f"tag_meta_pack_zip_sha256_matches_{run}"] = zip_ok
            meta["checks"][f"tag_meta_pack_key_fingerprint_matches_{run}"] = \
                pk[0].get("key_fingerprint") == mobj.get("key_fingerprint")
            dc = mobj.get("design_config") if isinstance(mobj.get("design_config"), dict) else {}
            meta["checks"][f"tag_meta_pack_design_sha256_matches_manifest_{run}"] = \
                pk[0].get("design_sha256") == dc.get("sha256")
            # the design config: check only, if read (3K)
            dpath = REPO / dc["path"] if isinstance(dc.get("path"), str) else None
            if dpath is not None and dpath.is_file():
                dsha = sha256_bytes(ctx.read(dpath, f"design config {run}"))
                meta["checks"][f"design_config_matches_pack_{run}"] = dsha == pk[0].get("design_sha256")

    # 4C: tagged attempts, parse failures, primary tags
    tag_status: dict[str, dict[tuple[str, int], int | None]] = {}
    for role, run in roles:
        if run is None:
            for tid in [f"C103.{role}_tagged", f"C103.{role}_parse_fail", f"C103.{role}_reply_fail"] + \
                       [f"C103.{role}_all_t{t}" for t in TAGS] + \
                       ([f"C103.{role}_loops"] if role == "d2" else []):
                out.nc(tid, "try: the source run is not among the tag run's packs")
            continue
        status: dict[tuple[str, int], int | None] = {}
        tagged = pf = missing = 0
        prim: Counter = Counter()
        for e in manifests[run]:
            lid = e["loop_id"]
            for a in e["attempts"]:
                key = f"t/{run}/{lid}/a{a:04d}"
                u = units.get(key)
                if u is None:
                    if ctx.try_mode:
                        missing += 1
                        continue
                    refuse("4C: a tagged attempt has no unit", key)
                if (("source_run" in u and u["source_run"] != run) or ("loop_id" in u and u["loop_id"] != lid)
                        or ("a" in u and u["a"] != a)):
                    refuse("3B: a unit's fields disagree with its key", key)
                tagged += 1
                if u.get("parse") == "ok":
                    p = u.get("primary")
                    if not (is_int(p) and 1 <= p <= 12):
                        refuse("4C: a parsed unit's primary is not an integer 1-12", key)
                    prim[p] += 1
                    status[(lid, a)] = p
                else:
                    pf += 1
                    status[(lid, a)] = None
        tag_status[run] = status
        parsed = tagged - pf
        skip_note = f"try: {missing} listed attempts without a unit were skipped." if ctx.try_mode else None
        out.put(f"C103.{role}_tagged", tagged, skip_note)
        out.put(f"C103.{role}_parse_fail", pf, skip_note)
        if role == "d2":
            out.put("C103.d2_loops", len(manifests[run]), f"the entries of the {run} pack manifest")
        for t in TAGS:
            tid = f"C103.{role}_all_t{t}"
            if parsed == 0:
                out.nc(tid, "zero denominator: no parsed tagged attempt")
            else:
                out.put(tid, prim[t] / parsed, skip_note)

    # 4C raw check and 4D accepted edits: the grid role from raw records, checked against its view
    accepted_by_run: dict[str, dict[str, list[int]]] = {}
    if grid_run is not None:
        per_loop_acc: dict[str, list[int]] = {}
        reply_total = 0
        for e in manifests[grid_run]:
            lid = e["loop_id"]
            lp = read_raw_loop(ctx, Path(args.raw_root), grid_run, lid)
            if set(lp["with_code"]) != set(e["attempts"]):
                refuse("4C: attempts with code differ from the manifest's", f"{grid_run}/{lid}")
            if lp["reply_failures"] != e["reply_failures"]:
                refuse("4C: raw reply failures differ from the manifest's", f"{grid_run}/{lid}")
            reply_total += lp["reply_failures"]
            per_loop_acc[lid] = lp["accepted"]
        out.put("C103.grid_reply_fail", reply_total,
                "from raw records (a > 0, status failed, failure_stage reply), equal to the manifest's loop by loop")
        vname = VIEW_OF_RUN.get(grid_run, grid_run)
        vlines = read_view(ctx, Path(args.loops_views), vname)
        check_view_accepted(vlines, grid_run, vname, per_loop_acc)
        meta["checks"]["grid_accepted_matches_view"] = True
        accepted_by_run[grid_run] = per_loop_acc
        acc_note = f"raw records of {grid_run}, checked against the {vname} view's n_accepted loop by loop"
    else:
        out.nc("C103.grid_reply_fail", "try: the source run is not among the tag run's packs")
        acc_note = ""

    # D2: from the --accepted-d2 file (3E)
    d2_acc_note = ""
    if d2_run is not None:
        d2_loops = manifests[d2_run]
        if args.accepted_d2:
            per_loop_acc, fmt, reply_total = read_accepted_file(ctx, Path(args.accepted_d2), d2_run, d2_loops,
                                                                manifest_sha[d2_run])
            accepted_by_run[d2_run] = per_loop_acc
            if fmt == "a":
                d2_acc_note = ("accepted-file format (a): this program's own `accepted` mode output from D2's raw "
                               "records (the independent route)")
                out.put("C103.d2_reply_fail", reply_total,
                        "from raw records through the format (a) file, equal to the manifest's loop by loop")
            else:
                d2_acc_note = ("accepted-file format (b): the original's window-11 extraction (fallback; D2's "
                               "accepted set is the original code's output, not an independent one)")
                out.put("C103.d2_reply_fail", reply_total,
                        "summed from the D2 manifest's reply_failures (no raw records read: format (b) file)")
        else:
            reply_total = sum(e["reply_failures"] for e in d2_loops)
            out.put("C103.d2_reply_fail", reply_total,
                    "summed from the D2 manifest's reply_failures (no raw records read: no --accepted-d2)")

    # 4D / 4E: accepted counts and their shares
    for role, run in roles:
        acc_ids = [f"C103.{role}_acc"] + [f"C103.{role}_acc_t{t}" for t in TAGS]
        if run is None:
            for tid in acc_ids:
                out.nc(tid, "try: the source run is not among the tag run's packs")
            continue
        if run not in accepted_by_run:
            for tid in acc_ids:
                out.nc(tid, "needs --accepted-d2 (D2's raw loop records are on the 285H)")
            continue
        per_loop_acc = accepted_by_run[run]
        attempts_of = {e["loop_id"]: set(e["attempts"]) for e in manifests[run]}
        n_acc = acc_pf = acc_missing = 0
        prim: Counter = Counter()
        for lid, acc in per_loop_acc.items():
            if len(set(acc)) != len(acc):
                refuse("4D: an accepted attempt repeats", f"{run}/{lid}")
            for a in acc:
                if a not in attempts_of.get(lid, set()):
                    refuse("4D: an accepted attempt is not listed in the manifest", f"{run}/{lid}/a{a:04d}")
                n_acc += 1
                if (lid, a) not in tag_status[run]:
                    acc_missing += 1         # try only: its unit was missing and skipped
                    continue
                p = tag_status[run][(lid, a)]
                if p is None:
                    acc_pf += 1
                else:
                    prim[p] += 1
        acc_parsed = n_acc - acc_pf - acc_missing
        note = acc_note if role == "grid" else d2_acc_note
        if ctx.try_mode:
            note = f"{note}. try: {acc_missing} accepted edits without a unit were skipped."
        out.put(f"C103.{role}_acc", n_acc, note)
        for t in TAGS:
            tid = f"C103.{role}_acc_t{t}"
            if acc_parsed == 0:
                out.nc(tid, "zero denominator: no parsed accepted edit", note)
            else:
                out.put(tid, prim[t] / acc_parsed, note)

    # 4F: the spot-read
    spot_manifests = [(run, manifests[run]) for run in (D2, GRID, grid_run) if run in manifests]
    seen_runs, spot_list = set(), []
    for run, loops in spot_manifests:
        if run not in seen_runs:
            seen_runs.add(run)
            spot_list.append((run, loops))
    drawn = spot_rows(spot_list)
    runs_txt = ", ".join(r for r, _ in spot_list)
    out.put("C103.spot_rows", len(drawn), f"drawn from the pack manifests of {runs_txt} and the two seed strings")
    if args.verdicts is None or str(args.verdicts).lower() == "none":
        out.nc("C103.spot_agree", "verdict file not read (--verdicts none)")
        meta["checks"]["verdicts_read"] = False
    elif not Path(args.verdicts).is_file():
        out.nc("C103.spot_agree", "verdict file not read (not found)")
        meta["checks"]["verdicts_read"] = False
    else:
        vdata = ctx.read(Path(args.verdicts), "verdicts")
        agree = read_verdicts(vdata, drawn, disp(Path(args.verdicts)))
        out.put("C103.spot_agree", agree, "the verdict column of the verdict file, read in code only")
        meta["checks"]["verdicts_read"] = True


def read_accepted_file(ctx: Ctx, path: Path, run: str, loops: list[dict], m_sha: str):
    """3E: D2's accepted-edit file, format (a) or (b). Returns ({loop: accepted}, "a"|"b", reply failures)."""
    if not path.is_file():
        refuse("3E: --accepted-d2 file missing", disp(path))
    data = path.read_bytes()
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse("4A: damaged JSON file", disp(path))
    fmt = obj.get("format") if isinstance(obj, dict) else None
    if fmt == FORMAT_B:
        ctx.read(path, "accepted file format (b)")
    elif fmt == FORMAT_A:
        ctx.read(path, "accepted file format (a)")
    else:
        refuse("3E: unknown accepted-file format", disp(path))
    if obj.get("source_run") != run:
        refuse("4D: the accepted file's source_run is not m2-d2", disp(path))
    if not (is_int(obj.get("K")) and obj["K"] == K_READ):
        refuse("4D: the accepted file's K is not 100", disp(path))
    if obj.get("manifest_sha256") != m_sha:
        refuse("4D: the accepted file's manifest_sha256 is not the D2 manifest's", disp(path))
    lmap = obj.get("loops")
    if not isinstance(lmap, dict):
        refuse("3E: the accepted file has no loops object", disp(path))
    by_id = {e["loop_id"]: e for e in loops}
    if set(lmap) != set(by_id):
        refuse("4D: the accepted file's loop ids are not exactly the manifest's", disp(path))
    per_loop: dict[str, list[int]] = {}
    reply_total = 0
    for lid in sorted(lmap):
        v = lmap[lid]
        e = by_id[lid]
        if fmt == FORMAT_A:
            if not isinstance(v, dict):
                refuse("3E: format (a) loop entry is not an object", f"{run}/{lid}")
            acc, wc, rf = v.get("accepted"), v.get("with_code"), v.get("reply_failures")
            if not (isinstance(wc, list) and all(is_int(a) for a in wc)) or not (is_int(rf) and rf >= 0):
                refuse("3E: format (a) loop entry malformed", f"{run}/{lid}")
            if len(set(wc)) != len(wc) or set(wc) != set(e["attempts"]):
                refuse("4C: attempts with code differ from the manifest's", f"{run}/{lid}")
            if rf != e["reply_failures"]:
                refuse("4C: raw reply failures differ from the manifest's", f"{run}/{lid}")
            reply_total += rf
        else:
            acc = v
            reply_total += e["reply_failures"]
        if not (isinstance(acc, list) and all(is_int(a) for a in acc)):
            refuse("3E: accepted list malformed", f"{run}/{lid}")
        per_loop[lid] = list(acc)
    return per_loop, ("a" if fmt == FORMAT_A else "b"), reply_total


# ---------------------------------------------------------------------------------------------------------------
def audit_part(ctx: Ctx, out: Out, args, meta: dict, B: int) -> None:
    """3G, 4G-4N, section 6: the strategy-level Occam audit's reading."""
    audit_dir = Path(args.audit_root) / args.audit_run
    vlines = read_view(ctx, Path(args.loops_views), "m2-f1-grid")
    units_list = ctx.read_jsonl(audit_dir / "units.jsonl", "audit units")
    ameta_path = audit_dir / "meta.json"
    if ameta_path.is_file():
        am = ctx.read_json(ameta_path, "audit run meta")
        st = ((am.get("params") or {}).get("settings") or {}) if isinstance(am, dict) else {}
        ok = st.get("B") == AUDIT_B and st.get("k") == AUDIT_K and st.get("read_K") == K_READ
        meta["checks"]["audit_settings_B32_k3_K100"] = ok
        if not ok and not ctx.try_mode:
            refuse("3G: the audit's settings are not B = 32, k = 3, read at K = 100", args.audit_run)
    units: dict[str, dict] = {}
    for u in units_list:
        uid = u.get("unit")
        if not isinstance(uid, str):
            refuse("3G: audit unit without a unit id", disp(audit_dir / "units.jsonl"))
        if uid not in units:                     # the first line of a unit wins
            units[uid] = u
    repro_by_edit: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for uid, u in units.items():
        if uid.startswith("r/") and u.get("kind") == "reproduce" and isinstance(u.get("edit"), str):
            repro_by_edit[u["edit"]].append((uid, u))

    counts = Counter()
    rows = []
    audited_edits = set()
    for ln in vlines:
        lid = ln["loop_id"]
        where = f"{ln['run_id']}/{lid}"
        if any(ln.get(k) != v or (k == "K" and not is_int(ln.get(k))) for k, v in AUDIT_FILTER.items()):
            counts["filtered: settings"] += 1
            continue
        rd = read_at_100(ln, where)
        if rd is None or rd.get("incumbent") is None:
            counts["filtered: no K = 100 read with an incumbent"] += 1
            continue
        if ln["run_id"] != GRID:
            refuse("4G: a view line of another run", where)
        inc = rd["incumbent"]
        if not (is_int(inc) and inc >= 0):
            refuse("3F: incumbent is not an integer", where)
        counts["audited"] += 1
        edit = f"{GRID}/{lid}/a{inc:04d}"
        audited_edits.add(edit)
        desc = units.get(f"d/{edit}/B{AUDIT_B}")
        if desc is not None and desc.get("kind") != "describe":
            refuse("3G: the description unit has another kind", f"d/{edit}/B{AUDIT_B}")
        repro = []
        for j in range(AUDIT_K):
            pre = f"r/{edit}/B{AUDIT_B}/{j}/L"
            hits = [u for uid, u in repro_by_edit.get(edit, [])
                    if uid.startswith(pre) and is_int(u.get("j")) and u["j"] == j
                    and is_int(u.get("B")) and u["B"] == AUDIT_B]
            if len(hits) > 1:
                refuse("4G: more than one reproduction for one (edit, j)", f"{edit} j={j}")
            repro.append(hits[0] if hits else None)
        if desc is None or any(r is None for r in repro):
            counts["pending"] += 1
            continue
        counts["decided"] += 1
        # 4H
        n = ln.get("n_val")
        if not (is_int(n) and n > 0):
            refuse("3F: n_val is not a positive integer", where)
        V0, VK = ln.get("V_0"), rd.get("V_K")
        for name, x in (("V_0", V0), ("V_K", VK)):
            if not (is_num(x) and math.isfinite(x) and x > 0):
                refuse(f"4H: {name} is not a finite number > 0", where)
        R, n_failed = [], 0
        for j, u in enumerate(repro):
            if u.get("status") == "ok":
                ap = u.get("arrays")
                if not (isinstance(ap, str) and ap):
                    refuse("4H: an ok reproduction without arrays", f"{edit} j={j}")
                npz = audit_dir / ap
                data = ctx.read(npz, "audit arrays")
                try:
                    with np.load(io.BytesIO(data), allow_pickle=False) as z:
                        if "v_ll" not in z.files:
                            refuse("3G: arrays without v_ll", f"{edit} j={j}")
                        v = z["v_ll"]
                except Refusal:
                    raise
                except Exception:
                    refuse("3G: damaged arrays file", f"{edit} j={j}")
                v = np.asarray(v, np.float64)
                if v.ndim != 1 or v.shape[0] < n:
                    refuse("4H: the reproduction's v_ll has fewer than n values", f"{edit} j={j}")
                r = float(np.asarray(v, np.float64)[:n].mean())
            else:
                n_failed += 1
                r = float(V0)
            if not (math.isfinite(r) and r > 0):
                refuse("4H: R_j is not finite and > 0", f"{edit} j={j}")
            R.append(r)
        s = [(r - VK) / r for r in R]
        score = float(np.mean(np.array(s, dtype=np.float64)))
        flag = bool(score > FLAG_THRESHOLD)
        # 4I
        e1 = rd.get("E1_SU")
        sig = ln.get("sigma0_ll")
        joined = (ln.get("done") is True and e1 is not None and sig is not None and sig != 0)
        if not joined:
            counts["not joined"] += 1
            continue
        if not (is_num(e1) and math.isfinite(e1)):
            refuse("4I: E1_SU is not a finite number", where)
        rows.append({"loop_id": lid, "namespace": ln.get("namespace"), "instance_id": ln.get("instance_id"),
                     "draw": ln.get("draw"), "n_val": n, "positive": bool(e1 > TRUTH_SU), "flag": flag,
                     "n_failed": n_failed})
    counts["audit edits without an audited loop"] = len(
        {u.get("edit") for u in units.values() if isinstance(u.get("edit"), str)} - audited_edits)

    rows.sort(key=lambda r: r["loop_id"])
    loop_ids = [r["loop_id"] for r in rows]
    if len(set(loop_ids)) != len(loop_ids):
        refuse("4J: a loop_id repeats among the rows")
    audit_note = (f"audit run {args.audit_run}; m2-f1-grid view lines {len(vlines)}; "
                  f"filtered out by the settings {counts['filtered: settings']}; "
                  f"filtered out without a K = 100 read with an incumbent "
                  f"{counts['filtered: no K = 100 read with an incumbent']}; audited {counts['audited']}; "
                  f"pending {counts['pending']}; decided {counts['decided']}; not joined {counts['not joined']}; "
                  f"rows {len(rows)}; audit edit ids matching no audited loop "
                  f"{counts['audit edits without an audited loop']}.")
    c82 = [t for t in token_ids() if t.startswith("C82.")]

    out.put("C82.boot_B", B, ("the B used; " + ("the default, PREREG.md:1123's descriptive count"
                                                 if args.bootstrap is None else "set by --bootstrap")))
    failed_repro = sum(r["n_failed"] for r in rows)
    failed_loops = sum(1 for r in rows if r["n_failed"] > 0)
    out.put("C82.failed_repro", failed_repro, "over the joined decided loops. " + audit_note)
    out.put("C82.failed_repro_loops", failed_loops, "over the joined decided loops. " + audit_note)

    P = sum(1 for r in rows if r["positive"])
    N = len(rows) - P
    tp = sum(1 for r in rows if r["positive"] and r["flag"])
    tn = sum(1 for r in rows if not r["positive"] and not r["flag"])
    out.put("C82.sens_k", tp, audit_note)
    out.put("C82.sens_n", P, audit_note)
    out.put("C82.spec_k", tn, audit_note)
    out.put("C82.spec_n", N, audit_note)
    for name, k, n in (("sens", tp, P), ("spec", tn, N)):
        if n == 0:
            for t in (name, f"{name}_wilson_lo", f"{name}_wilson_hi", f"{name}_boot_lo", f"{name}_boot_hi"):
                out.nc(f"C82.{t}", "zero denominator", audit_note)
            if name == "sens":
                out.nc("C82.sens_boot_undef", "zero denominator: no bootstrap computed", audit_note)
            continue
        out.put(f"C82.{name}", k / n, audit_note)
        lo, hi = wilson(k, n)
        out.put(f"C82.{name}_wilson_lo", lo, audit_note)
        out.put(f"C82.{name}_wilson_hi", hi, audit_note)

    # section 6: the bootstrap, one joint draw for both figures
    seed_txt = "/".join([str(SEED)] + list(SEED_PARTS))
    boot_note = (f"two-stage cluster bootstrap (instances, then (namespace, instance_id, draw) cells), B = {B}, seed "
                 f"string {seed_txt} (the sheet's scheme, reproduced), percentile {LEVEL}; undefined replicates "
                 f"left out and counted. " + audit_note)
    meta["bootstrap"] = {"B": B, "seed_parts": [SEED] + list(SEED_PARTS), "seed_string": seed_txt,
                         "seed_sequence_entropy": seed_sequence_entropy(), "level": LEVEL,
                         "unit": "(namespace, instance_id, draw) cell", "cluster": "instance_id"}
    if rows:
        cell_of: dict[tuple, int] = {}
        cell_inst: list[str] = []
        seen4 = set()
        row_cell = []
        for r in rows:
            k4 = (r["namespace"], r["instance_id"], r["draw"], r["n_val"])
            if k4 in seen4:
                refuse("6: two rows in one (namespace, instance, draw, n)", r["loop_id"])
            seen4.add(k4)
            ck = (r["namespace"], r["instance_id"], r["draw"])
            if ck not in cell_of:
                cell_of[ck] = len(cell_inst)
                cell_inst.append(r["instance_id"])
            row_cell.append(cell_of[ck])
        C = len(cell_inst)
        num_s = np.zeros(C, np.int64)
        den_s = np.zeros(C, np.int64)
        num_p = np.zeros(C, np.int64)
        den_p = np.zeros(C, np.int64)
        for r, c in zip(rows, row_cell):
            if r["positive"]:
                den_s[c] += 1
                num_s[c] += 1 if r["flag"] else 0
            else:
                den_p[c] += 1
                num_p[c] += 0 if r["flag"] else 1
        W = multiplicities(cell_inst, B)
        meta["bootstrap"]["cells"] = C
        meta["bootstrap"]["instances"] = len(set(cell_inst))
        for name, num, den, n in (("sens", num_s, den_s, P), ("spec", num_p, den_p, N)):
            if n == 0:
                continue
            rn, rdn = W @ num, W @ den
            defined = rdn > 0
            undef = int(B - int(defined.sum()))
            if name == "sens":
                out.put("C82.sens_boot_undef", undef, boot_note)
            if not defined.any():
                out.nc(f"C82.{name}_boot_lo", "no defined replicate", boot_note)
                out.nc(f"C82.{name}_boot_hi", "no defined replicate", boot_note)
            else:
                vals = rn[defined] / rdn[defined]
                lo, hi = percentile_interval(vals)
                out.put(f"C82.{name}_boot_lo", lo, boot_note)
                out.put(f"C82.{name}_boot_hi", hi, boot_note)
            if name == "spec":
                out.note("C82.spec_boot_lo", f"Specificity's undefined replicates (no negative drawn): {undef}.")
    else:
        for t in c82:
            if t not in out.values and t not in out.not_computed:
                out.nc(t, "no joined decided audit loop", audit_note)
    for t in c82:
        if t not in out.values and t not in out.not_computed:
            out.nc(t, "not reached", audit_note)


# ---------------------------------------------------------------------------------------------------------------
def prereg_part(ctx: Ctx, out: Out, args, meta: dict) -> None:
    """4O (C04) and the check of B's default (4N)."""
    text = ctx.read(Path(args.prereg), "PREREG.md").decode("utf-8")
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n")]   # line numbers as in an editor
    hits = [(i + 1, C04_PATTERN.search(ln)) for i, ln in enumerate(lines)]
    hits = [(i, m) for i, m in hits if m]
    if len(hits) != 1:
        refuse("4O: the C04 pattern must match exactly one line of PREREG.md")
    line_no, m = hits[0]
    out.put("C04.se_mult", int(m.group(1)),
            f"PREREG.md line {line_no} matches `within (\\d+) combined Monte Carlo SEs` (the only line that does)")
    b_ok = len(lines) >= B_LINE and B_TEXT in lines[B_LINE - 1]
    meta["checks"]["prereg_1123_states_B_default"] = b_ok
    if not b_ok and args.bootstrap is None and not ctx.try_mode:
        refuse("4N: PREREG.md:1123 does not state the descriptive bootstrap's default")


def run_main(args) -> int:
    t0, c0, start = time.time(), time.process_time(), utc_now()
    out_dir = Path(args.out)
    for f in ("values.json", "meta.json"):
        if (out_dir / f).exists():
            refuse("3A: --out already holds an output", disp(out_dir / f))
    if not args.loops_views:
        refuse("3A: --loops-views is required in the main mode")
    B = B_DEFAULT if args.bootstrap is None else int(args.bootstrap)
    if B < 1:
        refuse("3A: --bootstrap must be >= 1")
    ctx = Ctx(args.try_mode, [Path(p) for p in (args.pins or [])])
    out = Out()
    meta: dict = {"unit": "strategy", "try": bool(args.try_mode), "checks": {}}
    prereg_part(ctx, out, args, meta)
    tag_part(ctx, out, args, meta)
    audit_part(ctx, out, args, meta, B)

    ids = token_ids()
    for t in ids:
        if t not in out.values and t not in out.not_computed:
            out.nc(t, "not reached")
    extra = set(out.values) | set(out.not_computed)
    if extra - set(ids):
        refuse("8: internal: an id outside section 5", ", ".join(sorted(extra - set(ids))))
    values = {
        "unit": "strategy",
        "values": {t: out.values[t] for t in ids if t in out.values},
        "notes": {t: out.notes[t] for t in ids if t in out.notes},
        "not_computed": {t: out.not_computed[t] for t in ids if t in out.not_computed},
        "seed_scheme": "reproduced",
        "se": {},
    }
    if args.try_mode:
        values["try"] = True
    out_dir.mkdir(parents=True, exist_ok=True)
    v_sha = write_bytes_lf(out_dir / "values.json", dump_json(values))
    meta.update({
        "git": git_state(),
        "command": ["python", "-m", "analysis.rederive.strategy"] + sys.argv[1:],
        "settings": {"tag_root": disp(Path(args.tag_root)), "tag_run": args.tag_run,
                     "packs_dir": disp(Path(args.packs_dir)), "raw_root": disp(Path(args.raw_root)),
                     "loops_views": disp(Path(args.loops_views)), "audit_root": disp(Path(args.audit_root)),
                     "audit_run": args.audit_run,
                     "accepted_d2": disp(Path(args.accepted_d2)) if args.accepted_d2 else None,
                     "verdicts": (None if args.verdicts is None or str(args.verdicts).lower() == "none"
                                  else disp(Path(args.verdicts))),
                     "prereg": disp(Path(args.prereg))},
        "inputs": ctx.inputs,
        "pin_checks": ctx.pin_checks,
        "pins_not_read": ctx.pins_not_read(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "started_utc": start, "ended_utc": utc_now(),
        "cpu_seconds": time.process_time() - c0, "wall_seconds": time.time() - t0,
        "outputs": {"values.json": v_sha},
    })
    m_sha = write_bytes_lf(out_dir / "meta.json", dump_json(meta))
    print(f"wrote {disp(out_dir / 'values.json')} sha256 {v_sha}")
    print(f"wrote {disp(out_dir / 'meta.json')} sha256 {m_sha}")
    print(f"tokens computed {len(values['values'])}, not computed {len(values['not_computed'])}")
    return 0


def run_accepted(args) -> int:
    """Section 8, `accepted` mode: D2's accepted edits from raw records, in format (a)."""
    t0, c0, start = time.time(), time.process_time(), utc_now()
    out_dir = Path(args.out)
    if not args.source_run or not args.manifest:
        refuse("8: --source-run and --manifest are required in the accepted mode")
    run = args.source_run
    out_name = f"accepted-{run}.json"
    for f in (out_name, "meta.json"):
        if (out_dir / f).exists():
            refuse("3A: --out already holds an output", disp(out_dir / f))
    ctx = Ctx(args.try_mode, [Path(p) for p in (args.pins or [])])
    meta: dict = {"unit": "strategy-accepted", "try": bool(args.try_mode), "checks": {}}
    mpath = Path(args.manifest)
    mdata = ctx.read(mpath, f"manifest {run}")
    m_sha = sha256_bytes(mdata)
    if run == D2:
        meta["checks"]["manifest_is_d2_pin"] = m_sha == ROLE_PINS[f"manifest {D2}"]
    elif not args.try_mode:
        refuse("8: the accepted mode's source run must be m2-d2", run)
    try:
        mobj = json.loads(mdata.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        refuse("4A: damaged JSON file", disp(mpath))
    loops = validate_manifest(mobj, run, disp(mpath))
    res: dict[str, dict] = {}
    for e in loops:
        res[e["loop_id"]] = read_raw_loop(ctx, Path(args.raw_root), run, e["loop_id"])
    meta["checks"]["with_code_equals_manifest_attempts"] = all(
        set(res[e["loop_id"]]["with_code"]) == set(e["attempts"]) for e in loops)
    meta["checks"]["reply_failures_equal_manifest"] = all(
        res[e["loop_id"]]["reply_failures"] == e["reply_failures"] for e in loops)
    if args.loops_views:
        vname = VIEW_OF_RUN.get(run, run)
        vlines = read_view(ctx, Path(args.loops_views), vname)
        check_view_accepted(vlines, run, vname, {lid: r["accepted"] for lid, r in res.items()})
        meta["checks"]["view_n_accepted_check"] = {"ran": True, "view": vname, "passed": True}
    else:
        meta["checks"]["view_n_accepted_check"] = {"ran": False}
    obj = {"format": FORMAT_A, "source_run": run, "manifest_sha256": m_sha, "K": K_READ,
           "loops": {lid: {"accepted": sorted(res[lid]["accepted"]), "with_code": sorted(res[lid]["with_code"]),
                           "reply_failures": res[lid]["reply_failures"]} for lid in sorted(res)}}
    out_dir.mkdir(parents=True, exist_ok=True)
    a_sha = write_bytes_lf(out_dir / out_name, dump_json(obj))
    meta.update({
        "git": git_state(),
        "command": ["python", "-m", "analysis.rederive.strategy"] + sys.argv[1:],
        "settings": {"source_run": run, "manifest": disp(mpath), "raw_root": disp(Path(args.raw_root)),
                     "loops_views": disp(Path(args.loops_views)) if args.loops_views else None},
        "inputs": ctx.inputs,
        "pin_checks": ctx.pin_checks,
        "pins_not_read": ctx.pins_not_read(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "started_utc": start, "ended_utc": utc_now(),
        "cpu_seconds": time.process_time() - c0, "wall_seconds": time.time() - t0,
        "outputs": {out_name: a_sha},
    })
    meta_sha = write_bytes_lf(out_dir / "meta.json", dump_json(meta))
    print(f"wrote {disp(out_dir / out_name)} sha256 {a_sha}")
    print(f"wrote {disp(out_dir / 'meta.json')} sha256 {meta_sha}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m analysis.rederive.strategy",
                                 description="The re-derivation's strategy unit (docs/rederive/strategy.md).")
    ap.add_argument("--mode", choices=("main", "accepted"), default="main")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--tag-root", default="results/raw/strategy-tag")
    ap.add_argument("--tag-run", default="m2-strategy-tag")
    ap.add_argument("--packs-dir", default="results/raw/transfer/strategy-tag")
    ap.add_argument("--accepted-d2", default=None)
    ap.add_argument("--loops-views", default=None,
                    help="the loops reader's output folder (its views/ is used) or that views/ folder itself")
    ap.add_argument("--audit-root", default="results/raw/strategy-audit")
    ap.add_argument("--audit-run", default="m3-strategy-audit")
    ap.add_argument("--verdicts", default="drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv",
                    help="the spot-read verdict file; `none` leaves C103.spot_agree not computed (open point 1)")
    ap.add_argument("--prereg", default="PREREG.md")
    ap.add_argument("--bootstrap", type=int, default=None,
                    help=f"B; default {B_DEFAULT}, the descriptive count PREREG.md:1123 states")
    ap.add_argument("--pins", nargs="+", action="extend", default=None, metavar="FILE")
    ap.add_argument("--try", dest="try_mode", action="store_true")
    ap.add_argument("--source-run", default=None, help="accepted mode: the source run (m2-d2)")
    ap.add_argument("--manifest", default=None, help="accepted mode: the source run's pack manifest")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_accepted(args) if args.mode == "accepted" else run_main(args)
    except Refusal as e:
        print(f"REFUSED ({'accepted' if args.mode == 'accepted' else 'main'} mode): {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
