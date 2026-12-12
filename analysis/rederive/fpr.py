"""Group ``fpr``: R23's false-promotion rate per n (C17, C70) and comment 94's gain split (C100).

A second program for the independent re-derivation (``results/decisions.md``, entry "2026-12-05 (later)"), written
blind to the original programs from its sheet ``docs/rederive/fpr.md`` alone. It reads the loop reader's view of run
``m2-f1-grid`` (``docs/rederive/loops.md``), the edit program's ``scm`` table (``docs/rederive/edits.md``) and, for
the digest pin and each loop's full private row count M, the raw loop records. Per n in {200, 2,000, 20,000} it
writes:

- R23 (sheet section 4.4): the resolved accepted edits up to the read at K = 100, the false ones among them, and E4,
  their pooled ratio, with the 95% percentile interval of the two-stage cluster bootstrap (sheet section 6);
- the gain split (sheet sections 4.5-4.6): the share of the accepted edits' summed true gain (SU) carried by the
  truly improving edits, with its interval, the class counts and each class's mean true gain per edit.

Run (sheet section 8)::

    uv run python -m analysis.rederive.fpr --out DIR [--raw-root results/raw/loops]
        [--loops-view <parent of DIR>/loops/views/m2-f1-grid.jsonl] [--edits-dir <parent of DIR>/edits/scm]
        [--try] [--B 2000]

Refusals print one line ``refused: <reason>`` (no value, no edit count) and exit 2 with nothing written; any other
error prints only its type and exits 3. The console never shows a count of edits, a rate, a share, a gain, a mean or
an interval end.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from harness.records import read_json, read_jsonl  # noqa: E402

# --- settings (sheet sections 3.4, 4.1, 6) -------------------------------------------------------------------
UNIT = "fpr"
SETTING = "F1/D1/K100/luna-flex"
NAMESPACE = "main"
SCM_NAMESPACES = ("main", "pilot")
NS = (200, 2000, 20000)
READ_K = 100
B_OFFICIAL = 2000
SEED = 20261016
LEVEL = 0.95
INPUT_RUN = "m2-f1-grid"
EDIT_TABLE = "scm"
RAW_DIGEST_PIN = "20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8"
RAW_NAMES = ("spec.json", "loop.json", "proposals.jsonl")
STREAM_R23 = "fpr-slow"
STREAM_SPLIT = "gain-split"
TOL_TELESCOPE_NATS = 1e-9
TOL_SU = 1e-9

REQUIRED_FIELDS = ("run_id", "loop_id", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K",
                   "proposer_label", "done")

LEFT_OUT_REASONS = ("not done", "no read at K = 100", "excluded truncated read", "no incumbent at K = 100")

OUTPUT_NAMES = ("values.json", "rows.json", "fpr_loops.jsonl", "meta.json")

REPO_ROOT = Path(__file__).resolve().parents[2]


class Refusal(Exception):
    """A refusal: the reason names no value and no edit count."""


# --- token ids (sheet section 5) ------------------------------------------------------------------------------
def token_ids() -> list[str]:
    ids = ["C100.imp_n200"]
    for n in NS:
        ids += [f"C100.mean_false_n{n}", f"C100.mean_imp_n{n}", f"C100.share_n{n}", f"C100.share_n{n}_hi",
                f"C100.share_n{n}_lo"]
        ids += [f"C17.acc_n{n}", f"C17.e4_n{n}", f"C17.e4_n{n}_hi", f"C17.e4_n{n}_lo", f"C17.false_n{n}"]
    ids += ["C70.scm_e4_n200", "C70.scm_e4_n2000"]
    return sorted(set(ids))


def token_n(tid: str) -> int | None:
    """The n a token id names (its '_n<digits>' part)."""
    m = re.search(r"_n(\d+)(?:_|$)", tid)
    return int(m.group(1)) if m else None


# --- small helpers --------------------------------------------------------------------------------------------
def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_finite_num(x) -> bool:
    return is_num(x) and math.isfinite(x)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rel_path(p: Path) -> str:
    p = Path(p)
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def clean(x):
    """JSON-safe copy: non-finite floats become null, numpy scalars become Python numbers."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def json_bytes(obj, indent: int | None = 1) -> bytes:
    return (json.dumps(clean(obj), indent=indent, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def setting_string(line: dict) -> str:
    """Sheet 4.1: arm, disclosure, K<K>, proposer_label joined by '/', null fields left out."""
    parts = []
    for key in ("arm", "disclosure", "K", "proposer_label"):
        v = line.get(key)
        if v is None:
            continue
        parts.append(f"K{v}" if key == "K" else str(v))
    return "/".join(parts)


def seed_string(stream: str, n: int) -> str:
    return f"{SEED}/{stream}/n{n}"


def generator(stream: str, n: int) -> np.random.Generator:
    """Sheet 6.2: default_rng(SeedSequence([20261016, crc32(p_1), crc32(p_2)])), parts (stream, 'n<n>')."""
    parts = (stream, f"n{n}")
    entropy = [SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def multiplicities(labels: list, B: int, gen: np.random.Generator) -> np.ndarray:
    """Sheet 6.3: the (B, U) two-stage multiplicity matrix, clusters in order of first appearance."""
    order: list = []
    groups: dict = {}
    for i, lab in enumerate(labels):
        if lab not in groups:
            groups[lab] = []
            order.append(lab)
        groups[lab].append(i)
    clusters = [np.asarray(groups[lab], dtype=np.int64) for lab in order]
    I = len(clusters)
    U = len(labels)
    W = np.zeros((B, U), dtype=np.int64)
    for b in range(B):
        drawn = [0] if I == 1 else gen.integers(0, I, I)
        row = W[b]
        for c in drawn:
            members = clusters[int(c)]
            s = int(members.size)
            idx = gen.integers(0, s, s)
            row[members] += np.bincount(idx, minlength=s)
    return W


def bootstrap_ratio(labels: list, num: list[float], den: list[float], B: int, stream: str, n: int) -> dict:
    """Sheets 6.3-6.5: replicates m_b / d_b (d_b > 0), undefined ones dropped and counted, percentile interval."""
    if not labels:
        return {"ci95": [None, None], "se": None, "undefined": None, "defined": 0}
    gen = generator(stream, n)
    W = multiplicities(labels, B, gen).astype(np.float64)
    m = W @ np.asarray(num, dtype=np.float64)
    d = W @ np.asarray(den, dtype=np.float64)
    ok = d > 0
    defined = m[ok] / d[ok]
    undefined = int(B - int(ok.sum()))
    q = (1 - LEVEL) / 2
    if defined.size == 0:
        lo = hi = None
    else:
        lo = float(np.quantile(defined, q))
        hi = float(np.quantile(defined, 1 - q))
    se = float(np.std(defined, ddof=1)) if defined.size >= 2 else None
    return {"ci95": [lo, hi], "se": se, "undefined": undefined, "defined": int(defined.size)}


def git_state() -> dict:
    def run(args):
        try:
            r = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
            return r.stdout if r.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None
    head = run(["git", "rev-parse", "HEAD"])
    tracked = run(["git", "status", "--porcelain", "--untracked-files=no"])
    untracked = run(["git", "status", "--porcelain", "--untracked-files=normal"])
    return {
        "git_commit": head.strip() if head else None,
        "git_dirty": (bool(tracked.strip()) if tracked is not None else None),
        "git_untracked_present": (any(l.startswith("??") for l in untracked.splitlines())
                                  if untracked is not None else None),
    }


# --- the program ----------------------------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(prog="analysis.rederive.fpr", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--loops-view", default=None)
    ap.add_argument("--edits-dir", default=None)
    ap.add_argument("--try", dest="try_mode", action="store_true")
    ap.add_argument("--B", type=int, default=B_OFFICIAL)
    return ap.parse_args(argv)


def read_file(path: Path, role: str, inputs: list) -> bytes:
    if not path.is_file():
        raise Refusal(f"input file missing ({role}): {rel_path(path)}")
    b = path.read_bytes()
    inputs.append({"role": role, "path": rel_path(path), "sha256": sha256_bytes(b)})
    return b


def check_view(view: list[dict], try_mode: bool) -> None:
    """Sheet 4.2 checks 1-6, in order; each failure refuses the whole run."""
    for line in view:
        for f in REQUIRED_FIELDS:
            if f not in line:
                raise Refusal(f"a view line lacks the field {f}")
        if not is_int(line["draw"]) or not is_int(line["n_val"]):
            raise Refusal("a view line's draw or n_val is not an integer")
    settings = {setting_string(line) for line in view}
    if settings != {SETTING}:
        raise Refusal(f"the view's settings are not exactly {{{SETTING}}}")
    namespaces = {line["namespace"] for line in view}
    if try_mode:
        if len(namespaces) != 1 or not namespaces <= set(SCM_NAMESPACES):
            raise Refusal("the view is not of one SCM namespace (try)")
    elif namespaces != {NAMESPACE}:
        raise Refusal(f"the view's namespaces are not exactly {{{NAMESPACE}}}")
    for line in view:
        if line["n_val"] not in NS:
            raise Refusal("a view line's n_val is not one of 200, 2000, 20000")
    if not try_mode:
        present = {line["n_val"] for line in view}
        for n in NS:
            if n not in present:
                raise Refusal(f"the view has no line at n = {n}")
    seen_ids = set()
    for line in view:
        if line["loop_id"] in seen_ids:
            raise Refusal(f"loop id {line['loop_id']} appears on two view lines")
        seen_ids.add(line["loop_id"])
    seen_keys = set()
    for line in view:
        key = (setting_string(line), line["namespace"], line["instance_id"], line["draw"], line["n_val"])
        if key in seen_keys:
            raise Refusal("two view lines share (setting, namespace, instance_id, draw, n_val)")
        seen_keys.add(key)


def classify(line: dict):
    """Sheet 4.2: (kept read entry, None) or (None, left-out reason)."""
    if line.get("done") is not True:
        return None, "not done"
    read = None
    for r in line.get("reads") or []:
        if isinstance(r, dict) and is_int(r.get("K")) and r.get("K") == READ_K:
            read = r
            break
    if read is None:
        return None, "no read at K = 100"
    if read.get("incumbent") is None or read.get("K_read") is None:
        if read.get("truncated") is True:
            return None, "excluded truncated read"
        return None, "no incumbent at K = 100"
    na, nf, nu = read.get("n_accepted"), read.get("n_accepted_false"), read.get("n_accepted_unresolved")
    if not (is_int(na) and is_int(nf) and is_int(nu) and na >= 0 and nf >= 0 and nu >= 0
            and nu <= na and nf <= na - nu):
        raise Refusal(f"loop {line['loop_id']}: the read at K = 100 lacks valid accepted-edit counts")
    return read, None


def unit_key(line: dict):
    """Sheet 4.3: (instance_id as text, namespace as text, draw as integer, loop_id as text)."""
    return (str(line["instance_id"]), str(line["namespace"]), int(line["draw"]), str(line["loop_id"]))


def record_zero_rows(proposals_path: Path):
    """Sheet 3.3: record 0's T_rows (the loop's full private row count M), or None."""
    for rec in read_jsonl(proposals_path):
        a = rec.get("a")
        if is_int(a) and a == 0:
            m = rec.get("T_rows")
            return m if is_int(m) else None
    return None


def loop_checks_and_sums(line: dict, read: dict, edit_loop: dict | None, loop_rows: list[dict],
                         in_read: list[dict], M):
    """Sheet 4.8 checks (a)-(f) for one kept loop, and the loop's sums of sheet 4.5."""
    lid = line["loop_id"]

    def fail(check: str):
        raise Refusal(f"loop {lid} fails check {check}")

    # (a) the edit table's loop line and σ0; the rows' n
    s0 = line.get("sigma0_ll")
    if edit_loop is None:
        fail("(a): loop absent from the edit table's loops.jsonl")
    es0 = edit_loop.get("sigma0_ll")
    if not (is_num(s0) and is_num(es0) and es0 == s0):
        fail("(a): sigma0_ll differs between the view and the edit table")
    if not (math.isfinite(s0) and s0 > 0):
        fail("(a): sigma0_ll is not finite and positive")
    for e in loop_rows:
        if not is_int(e.get("n")) or e.get("n") != line["n_val"]:
            fail("(a): an edit row's n differs from the view's n_val")

    # (b) one chain from parent 0 to the read's incumbent
    parent = 0
    for e in in_read:
        if not is_int(e.get("parent_a")) or e.get("parent_a") != parent:
            fail("(b): the accepted edits do not form one chain")
        parent = e["a"]
    inc = read.get("incumbent")
    if not is_int(inc) or parent != inc:
        fail("(b): the chain does not end at the read's incumbent")

    # (c) full-set labels
    for e in in_read:
        dT, delta, label = e.get("dT"), e.get("delta"), e.get("label")
        if e.get("label_status") != "resolved":
            fail("(c): an edit's label_status is not resolved")
        if not isinstance(label, bool):
            fail("(c): an edit's label is not a boolean")
        if not (is_finite_num(dT) and is_finite_num(delta)):
            fail("(c): an edit's dT or delta is not finite")
        if M is None or not is_int(e.get("label_rows")) or e.get("label_rows") != M:
            fail("(c): an edit's label_rows differs from the loop's full private row count")
        if label != (dT > delta):
            fail("(c): an edit's label differs from dT > delta")
        dTf = e.get("dT_full")
        if dTf is not None and not (is_num(dTf) and dTf == dT):
            fail("(c): an edit's dT_full differs from dT")

    # the sums (sheet 4.5)
    imp = [e["dT"] for e in in_read if e["label"] is True]
    fal = [e["dT"] for e in in_read if e["label"] is False]
    su = s0 / math.sqrt(line["n_val"])
    nats_imp = math.fsum(imp)
    nats_fal = math.fsum(fal)
    g_imp = nats_imp / su
    g_fal = nats_fal / su

    # (d) telescoping
    E2 = read.get("E2")
    if not is_finite_num(E2) or not abs(math.fsum(e["dT"] for e in in_read) - E2) <= TOL_TELESCOPE_NATS:
        fail("(d): the edits' dT do not sum to E2")

    # (e) counts
    want = (len(in_read), len(fal), 0)
    got = (read.get("n_accepted"), read.get("n_accepted_false"), read.get("n_accepted_unresolved"))
    if got != want:
        fail("(e): the read's accepted-edit counts differ from the edits'")

    # (f) true gain in SU
    E2_SU = read.get("E2_SU")
    if not is_finite_num(E2_SU) or not abs(E2_SU - (g_imp + g_fal)) <= TOL_SU:
        fail("(f): E2_SU differs from the edits' summed gain in SU")

    return {
        "su": su, "nats_imp": nats_imp, "nats_fal": nats_fal, "g_imp": g_imp, "g_fal": g_fal,
        "improving": len(imp), "false_split": len(fal), "imp_dT": imp, "fal_dT": fal,
    }


def loop_hash(folder: Path, inputs: list) -> str:
    """Sheet 3.4 step 1."""
    h = hashlib.sha256()
    for name in RAW_NAMES:
        b = read_file(folder / name, f"raw {name}", inputs)
        h.update(name.encode("ascii"))
        h.update(b"\x00")
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()


def run(args) -> int:
    t_start = datetime.now(timezone.utc)
    cpu0 = time.process_time()
    try_mode = bool(args.try_mode)
    B = int(args.B)
    if not try_mode and B != B_OFFICIAL:
        raise Refusal(f"B must be {B_OFFICIAL} outside --try")
    if B < 1:
        raise Refusal("B must be positive")

    out = Path(args.out)
    for name in OUTPUT_NAMES:
        if (out / name).exists():
            raise Refusal(f"the output folder already holds {name}")
    view_path = Path(args.loops_view) if args.loops_view else out.parent / "loops" / "views" / "m2-f1-grid.jsonl"
    edits_dir = Path(args.edits_dir) if args.edits_dir else out.parent / "edits" / "scm"
    raw_root = Path(args.raw_root)

    inputs: list[dict] = []

    # --- the view (sheet 3.1) and its checks (sheet 4.2)
    read_file(view_path, "loops view", inputs)
    view = read_jsonl(view_path)
    check_view(view, try_mode)

    # --- the edit table (sheet 3.2)
    read_file(edits_dir / "table.json", "edit table table.json", inputs)
    table = read_json(edits_dir / "table.json")
    read_file(edits_dir / "loops.jsonl", "edit table loops.jsonl", inputs)
    edit_loops_list = read_jsonl(edits_dir / "loops.jsonl")
    read_file(edits_dir / "edits.jsonl", "edit table edits.jsonl", inputs)
    edit_rows = read_jsonl(edits_dir / "edits.jsonl")

    settings = table.get("settings") if isinstance(table, dict) else None
    if not isinstance(settings, dict):
        raise Refusal("the edit table's table.json has no settings")
    if not (is_int(settings.get("read_k")) and settings.get("read_k") == READ_K):
        raise Refusal("the edit table's read_k is not 100")
    view_runs = sorted({str(line["run_id"]) for line in view})
    input_runs = settings.get("input_runs")
    table_id = table.get("table")
    if try_mode:
        if not isinstance(input_runs, list) or sorted(map(str, input_runs)) != view_runs:
            raise Refusal("the edit table's input runs are not the view's runs (try)")
    else:
        if input_runs != [INPUT_RUN]:
            raise Refusal(f"the edit table's input runs are not exactly {INPUT_RUN}")
        if table_id != EDIT_TABLE:
            raise Refusal(f"the edit table is not table {EDIT_TABLE}")
    for e in edit_rows:
        if e.get("table") != (EDIT_TABLE if not try_mode else table_id):
            raise Refusal("an edit row's table is not the edit table's")

    edit_loops: dict = {}
    for el in edit_loops_list:
        lid = el.get("loop_id")
        if lid in edit_loops:
            raise Refusal(f"loop id {lid} appears on two lines of the edit table's loops.jsonl")
        edit_loops[lid] = el
    rows_by_loop: dict = {}
    for e in edit_rows:
        rows_by_loop.setdefault(e.get("loop_id"), []).append(e)
    view_ids = {line["loop_id"] for line in view}
    edit_loops_absent = sum(1 for lid in edit_loops if lid not in view_ids)

    # --- which loops (sheet 4.2) and the unit order (sheet 4.3)
    per_n: dict = {}
    for n in NS:
        kept = []
        left_out = {r: 0 for r in LEFT_OUT_REASONS}
        for line in view:
            if line["n_val"] != n:
                continue
            read, reason = classify(line)
            if reason is not None:
                left_out[reason] += 1
            else:
                kept.append((line, read))
        kept.sort(key=lambda lr: unit_key(lr[0]))
        per_n[n] = {"kept": kept, "left_out": left_out, "lines": sum(1 for l in view if l["n_val"] == n)}

    # --- per kept loop: raw hash, M, checks and sums
    loop_out: dict = {}
    digest_lines = []
    for n in NS:
        for line, read in per_n[n]["kept"]:
            lid = line["loop_id"]
            folder = raw_root / str(line["run_id"]) / "loops" / str(lid)
            lh = loop_hash(folder, inputs)
            digest_lines.append(f"{lid} {lh}")
            M = record_zero_rows(folder / "proposals.jsonl")
            loop_rows = rows_by_loop.get(lid, [])
            in_read = [e for e in loop_rows if e.get("in_read_k") is True]
            for e in in_read:
                if not is_int(e.get("a")):
                    raise Refusal(f"loop {lid}: an edit row has no integer attempt index")
            in_read.sort(key=lambda e: e["a"])
            sums = loop_checks_and_sums(line, read, edit_loops.get(lid), loop_rows, in_read, M)
            resolved = read["n_accepted"] - read["n_accepted_unresolved"]
            loop_out[lid] = {
                "loop_id": lid, "instance_id": line["instance_id"], "namespace": line["namespace"],
                "draw": line["draw"], "n_val": line["n_val"],
                "resolved": resolved, "false_r23": read["n_accepted_false"],
                "unresolved": read["n_accepted_unresolved"],
                "improving": sums["improving"], "false_split": sums["false_split"],
                "su": sums["su"], "gain_su_improving": sums["g_imp"], "gain_su_false": sums["g_fal"],
                "gain_nats_improving": sums["nats_imp"], "gain_nats_false": sums["nats_fal"],
                "loop_hash": lh,
                "_imp_dT": sums["imp_dT"], "_fal_dT": sums["fal_dT"],
            }
    digest = sha256_bytes(("\n".join(sorted(digest_lines)) + "\n").encode("utf-8"))
    digest_checked = not try_mode
    digest_match = (digest == RAW_DIGEST_PIN) if digest_checked else None

    # --- per n statistics (sheets 4.4, 4.6, 6)
    ids = token_ids()
    values: dict = {}
    not_computed: dict = {}
    notes: dict = {tid: [] for tid in ids}
    fpr_rows, split_rows, cross_check, boot_meta, kept_meta = [], [], {}, {}, {}

    for n in NS:
        kept = per_n[n]["kept"]
        loops = [loop_out[line["loop_id"]] for line, _ in kept]
        labels = [lo["instance_id"] for lo in loops]
        U = len(loops)
        instances = len(set(labels))
        none_reason = (f"no view line at n = {n} (try)" if per_n[n]["lines"] == 0
                       else f"no kept loop at n = {n}")

        # R23
        res = [lo["resolved"] for lo in loops]
        fls = [lo["false_r23"] for lo in loops]
        acc_res = sum(res)
        false_n = sum(fls)
        unres = sum(lo["unresolved"] for lo in loops)
        if U == 0:
            e4 = None
            e4_reason = none_reason
        elif acc_res == 0:
            e4 = None
            e4_reason = "zero denominator: no resolved accepted edit"
        else:
            e4 = false_n / acc_res
            e4_reason = None
        boot_r23 = bootstrap_ratio(labels, [float(x) for x in fls], [float(x) for x in res], B, STREAM_R23, n)

        # gain split
        improving = sum(lo["improving"] for lo in loops)
        false_s = sum(lo["false_split"] for lo in loops)
        accepted = improving + false_s
        G_imp = math.fsum(lo["gain_su_improving"] for lo in loops)
        G_fal = math.fsum(lo["gain_su_false"] for lo in loops)
        G_all = G_imp + G_fal
        num = [lo["gain_su_improving"] for lo in loops]
        den = [lo["gain_su_improving"] + lo["gain_su_false"] for lo in loops]
        s_num = 0.0
        s_den = 0.0
        for a_, b_ in zip(num, den):
            s_num += a_
            s_den += b_
        share = (s_num / s_den) if (U > 0 and s_den > 0) else None
        mean_imp = (G_imp / improving) if improving > 0 else None
        mean_fal = (G_fal / false_s) if false_s > 0 else None
        mean_per_loop = (G_all / U) if U > 0 else None
        nats_imp = math.fsum(x for lo in loops for x in lo["_imp_dT"])
        nats_fal = math.fsum(x for lo in loops for x in lo["_fal_dT"])
        boot_split = bootstrap_ratio(labels, num, den, B, STREAM_SPLIT, n)

        agree = (accepted == acc_res) and (false_s == false_n)
        cross_check[str(n)] = agree

        # tokens
        def put(tid, val, reason):
            if val is None:
                not_computed[tid] = reason
            else:
                values[tid] = val

        put(f"C17.acc_n{n}", acc_res if U > 0 else None, none_reason)
        put(f"C17.false_n{n}", false_n if U > 0 else None, none_reason)
        put(f"C17.e4_n{n}", e4, e4_reason)
        ci_reason = none_reason if U == 0 else "no defined bootstrap replicate"
        put(f"C17.e4_n{n}_lo", boot_r23["ci95"][0], ci_reason)
        put(f"C17.e4_n{n}_hi", boot_r23["ci95"][1], ci_reason)
        if n in (200, 2000):
            put(f"C70.scm_e4_n{n}", e4, e4_reason)
        if n == 200:
            put("C100.imp_n200", improving if U > 0 else None, none_reason)
        put(f"C100.mean_imp_n{n}", mean_imp, none_reason if U == 0 else "no truly improving edit")
        put(f"C100.mean_false_n{n}", mean_fal, none_reason if U == 0 else "no false promotion")
        put(f"C100.share_n{n}", share,
            none_reason if U == 0 else "the summed gain of the accepted edits is not positive")
        put(f"C100.share_n{n}_lo", boot_split["ci95"][0], ci_reason)
        put(f"C100.share_n{n}_hi", boot_split["ci95"][1], ci_reason)
        if not agree:
            for tid in ids:
                if tid.startswith(("C100.", "C17.")) and token_n(tid) == n:
                    notes[tid].append("internal cross-check: the gain split's counts differ from R23's")

        fpr_rows.append({
            "n_val": n, "loops": U, "instances": instances, "accepted_resolved": acc_res, "false": false_n,
            "accepted_unresolved": unres, "left_out": per_n[n]["left_out"],
            "fpr": {"point": e4, "ci95": boot_r23["ci95"], "se": boot_r23["se"],
                    "undefined": boot_r23["undefined"]},
            "seed_string": seed_string(STREAM_R23, n),
        })
        split_rows.append({
            "n_val": n, "loops": U, "instances": instances, "accepted": accepted, "improving": improving,
            "false": false_s,
            "gain_su": {"improving": G_imp if U > 0 else None, "false": G_fal if U > 0 else None,
                        "all": G_all if U > 0 else None},
            "gain_nats": {"improving": nats_imp if U > 0 else None, "false": nats_fal if U > 0 else None},
            "mean_gain_su_per_loop": mean_per_loop,
            "mean_gain_su_per_edit": {"improving": mean_imp, "false": mean_fal},
            "share_improving": {"point": share, "ci95": boot_split["ci95"], "se": boot_split["se"],
                                "undefined": boot_split["undefined"]},
            "left_out": per_n[n]["left_out"],
            "seed_string": seed_string(STREAM_SPLIT, n),
        })
        boot_meta[str(n)] = {
            STREAM_R23: {"defined": boot_r23["defined"], "undefined": boot_r23["undefined"]},
            STREAM_SPLIT: {"defined": boot_split["defined"], "undefined": boot_split["undefined"]},
        }
        kept_meta[str(n)] = {"view_lines": per_n[n]["lines"], "kept": U, "left_out": per_n[n]["left_out"]}

    if digest_checked and not digest_match:
        for tid in ids:
            if tid.startswith("C100."):
                notes[tid].append("raw digest mismatch")
    if try_mode:
        for tid in ids:
            notes[tid].append("try")

    missing = [tid for tid in ids if tid not in values and tid not in not_computed]
    both = [tid for tid in ids if tid in values and tid in not_computed]
    if missing or both:
        raise RuntimeError("token bookkeeping")

    seed_scheme = "reproduced" if B == B_OFFICIAL else "own"
    values_obj = {
        "unit": UNIT,
        "values": {tid: values[tid] for tid in ids if tid in values},
        "notes": {tid: "; ".join(notes[tid]) for tid in ids if notes[tid]},
        "not_computed": {tid: not_computed[tid] for tid in ids if tid in not_computed},
        "seed_scheme": seed_scheme,
        "se": {},
    }
    rows_obj = {"fpr_slow": fpr_rows, "gain_split": split_rows}
    loops_lines = []
    for n in NS:
        for line, _ in per_n[n]["kept"]:
            lo = {k: v for k, v in loop_out[line["loop_id"]].items() if not k.startswith("_")}
            loops_lines.append(json.dumps(clean(lo), ensure_ascii=False, allow_nan=False))
    loops_bytes = ("".join(l + "\n" for l in loops_lines)).encode("utf-8")
    values_bytes = json_bytes(values_obj)
    rows_bytes = json_bytes(rows_obj)

    outputs = {"values.json": values_bytes, "rows.json": rows_bytes, "fpr_loops.jsonl": loops_bytes}
    out_sha = {name: sha256_bytes(b) for name, b in outputs.items()}

    t_end = datetime.now(timezone.utc)
    meta = {
        "unit": UNIT,
        "sheet": "docs/rederive/fpr.md",
        "mode": "try" if try_mode else "official",
        "command": "uv run python -m analysis.rederive.fpr " + " ".join(sys.argv[1:]),
        "argv": sys.argv[1:],
        **git_state(),
        "start_utc": t_start.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "end_utc": t_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "cpu_seconds": time.process_time() - cpu0,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "K": READ_K,
        "B": B,
        "seed": SEED,
        "level": LEVEL,
        "seed_strings": {f"{s}/n{n}": seed_string(s, n) for s in (STREAM_R23, STREAM_SPLIT) for n in NS},
        "seed_scheme_reproduced": seed_scheme == "reproduced",
        "setting": SETTING,
        "namespace": None if try_mode else NAMESPACE,
        "view_runs": view_runs,
        "edit_table": {"table": table_id, "input_runs": input_runs, "read_k": settings.get("read_k")},
        "paths": {"loops_view": rel_path(view_path), "edits_dir": rel_path(edits_dir), "raw_root": rel_path(raw_root),
                  "out": rel_path(out)},
        "inputs": inputs,
        "raw_digest": {
            "computed": digest, "pin": RAW_DIGEST_PIN, "checked": digest_checked, "match": digest_match,
            "loops_hashed": len(digest_lines),
            "form": "sha256 over sorted '<loop_id> <loop hash>' lines joined by LF plus a final LF; loop hash = "
                    "sha256 over (name ASCII, 0x00, sha256 digest of the file) for spec.json, loop.json, "
                    "proposals.jsonl",
        },
        "cross_check": cross_check,
        "loops": kept_meta,
        "edit_table_loops_absent_from_view": edit_loops_absent,
        "bootstrap": {"rule": "percentile; undefined replicates (d_b <= 0) dropped and counted",
                      "q": (1 - LEVEL) / 2, "per_n": boot_meta},
        "outputs": out_sha,
    }
    meta_bytes = json_bytes(meta)

    # --- write (nothing was written before this point)
    out.mkdir(parents=True, exist_ok=True)
    for name, b in list(outputs.items()) + [("meta.json", meta_bytes)]:
        tmp = out / f".tmp-{name}"
        with open(tmp, "wb") as f:
            f.write(b)
        os.replace(tmp, out / name)

    print(f"view lines read: {len(view)}")
    print(f"edit rows read: {len(edit_rows)}")
    print(f"raw loop folders hashed: {len(digest_lines)}")
    print(f"raw digest match: {'not checked (try)' if not digest_checked else ('yes' if digest_match else 'no')}")
    print(f"tokens computed: {len(values_obj['values'])}; not computed: {len(values_obj['not_computed'])}")
    for name in OUTPUT_NAMES:
        b = meta_bytes if name == "meta.json" else outputs[name]
        print(f"{rel_path(out / name)} {sha256_bytes(b)}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except Refusal as r:
        print(f"refused: {r}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(type(e).__name__, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
