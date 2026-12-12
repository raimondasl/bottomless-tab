"""Run, variant and group aggregates of the loop lines (sheet ``docs/rederive/loop-aggregates.md``), written blind.

The program reads only the shared loop reader's output (``loops.jsonl``, ``runs.jsonl`` and ``meta.json``; sheet
section 3.1) and writes the group's tokens: the main grid's E6 (point and 95% interval), its instance count and mean
E2 per n (4.3, section 6); operational counts per proposer variant (4.4); P(dT > delta) per instance and the design
effect of the criterion-3 rule (4.5); run-level bookkeeping (4.6); and one stored reference pair (4.7).

    uv run python -m analysis.rederive.loop_aggregates --out DIR [--loops-dir DIR/../loops]
        [--raw-root results/raw/loops] [--partial] [--set NAME=RUN[,RUN...] ...]

Outputs ``DIR/values.json`` and ``DIR/meta.json`` (sheet section 8). Single-threaded; numpy and the standard library
only. It reads no raw record and prints only counts, paths and sha256s, never a value.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = "docs/rederive/loop-aggregates.md"
UNIT = "loop-aggregates"

# sheet 4.1: the sets, each with its runs in order
DEFAULT_SETS: dict[str, tuple[str, ...]] = {
    "grid": ("m2-f1-grid",),
    "f1-controls": ("m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-c5-mixes"),
    "k300": ("m2-k300",),
    "glm": ("m3-second-proposer",),
    "real": ("m3-real-greedy", "m3-real-online"),
    "sens": ("m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-c5-mixes", "m2-f0f3", "m2-f0f3-d89",
             "m2-c5-f0f3", "m2-k300", "m2-d2", "m3-second-proposer", "m3-online-confirmation", "m3-real-greedy",
             "m3-real-online"),
}

# section 6
B = 2000
SEED_BASE = 20261016
QUANTILES = (0.025, 0.975)
E6_READ_POINT = 100

# section 5: every token id, once
TOKEN_IDS: tuple[str, ...] = (
    "C10.e6_4dp", "C10.e6_hi_4dp", "C10.e6_lo_4dp", "C10.e6_pct", "C10.instances",
    "C11.e6_4dp", "C11.e6_hi_4dp", "C11.e6_lo_4dp",
    "C12.e6_4dp", "C12.e6_hi_4dp", "C12.e6_lo_4dp",
    "C15.e2_nats_n200_4dp", "C15.e2_nats_n2000_4dp", "C15.e2_nats_n20000_4dp",
    "C90.cpu_h_per_loop",
    "F1S.sessions", "F1S.infra_hashes",
    "C23.loops", "C23.trunc", "C86.k300_trunc",
    "C78.glm_fail", "C78.glm_no_code", "C78.glm_timeout", "C78.luna_grid_fail", "C78.luna_grid_timeout",
    "C78.real_fail", "C78.real_loops", "C78.real_timeout",
    "C88.headroom_grid", "C88.headroom_wa_grid", "C88.impure_grid", "C88.impure_rate_grid", "C88.impure_rate_real",
    "C88.impure_real", "C88.sampled_grid", "C88.sampled_real",
    "C39.loops", "C39.p_pool003", "C39.p_pool006", "C39.p_pool009",
    "C40.deff", "C40.deff_df",
    "C85.c5f0f3_config", "C85.not_done", "C85.not_started",
    "T2.controls_trunc_2000", "T2.online_trunc_200",
    "C87.k300_ref_host", "C87.k300_ref_sandbox",
)

# section 4.3 / 5: the E6 groups G(n) and their tokens
E6_TOKENS: tuple[tuple[int, dict[str, str]], ...] = (
    (200, {"e6": "C10.e6_4dp", "pct": "C10.e6_pct", "lo": "C10.e6_lo_4dp", "hi": "C10.e6_hi_4dp",
           "instances": "C10.instances", "e2": "C15.e2_nats_n200_4dp"}),
    (2000, {"e6": "C11.e6_4dp", "lo": "C11.e6_lo_4dp", "hi": "C11.e6_hi_4dp", "e2": "C15.e2_nats_n2000_4dp"}),
    (20000, {"e6": "C12.e6_4dp", "lo": "C12.e6_lo_4dp", "hi": "C12.e6_hi_4dp", "e2": "C15.e2_nats_n20000_4dp"}),
)
E6_EXPERIMENT, E6_LABEL, E6_ARM = "m2-f1-grid", "luna-flex", "F1"

C40_VARIANT, C40_ARM = "013b33a89bb6", "F1"


class Refused(Exception):
    pass


class NotComputed(Exception):
    pass


# helpers --------------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def display_path(path: Path) -> str:
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(REPO_ROOT).as_posix() or "."
    except ValueError:
        home = Path(os.path.abspath(Path.home()))
        try:
            return "~/" + p.relative_to(home).as_posix()
        except ValueError:
            return p.as_posix()


def norm_root(s) -> str | None:
    """A root as the loop reader writes it: relative to the repository with forward slashes, '~/...' or absolute."""
    if s is None:
        return None
    t = str(s).replace("\\", "/")
    if t.startswith("~") or not Path(t).is_absolute():
        while t.startswith("./"):
            t = t[2:]
        return t.rstrip("/") or "."
    return display_path(Path(t))


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def ival(obj: dict, key: str, missing: Counter) -> int:
    v = obj.get(key)
    if v is None:
        missing[key] += 1
        return 0
    return int(v)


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
            "module_status": None if mine is None else (mine.strip()[:2].strip() or "clean"),
            "module_sha256": sha256_bytes(me.read_bytes())}


def read_jsonl_bytes(data: bytes, name: str) -> list[dict]:
    out = []
    for i, raw in enumerate(data.decode("utf-8").split("\n")):
        if not raw.strip():
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError as e:
            raise Refused(f"{name}: line {i + 1} is not JSON ({e.msg})") from None
    return out


# the context: lines, runs, sets, completeness, pin notes ----------------------------------------------------------
class Ctx:
    def __init__(self, lines: list[dict], runs: list[dict], lr_meta: dict, sets: dict[str, list[str]],
                 partial: bool) -> None:
        self.lines = lines
        self.runs = {r.get("run_id"): r for r in runs}
        self.runs_read = list(lr_meta.get("runs_read") or [])
        self.runs_read_set = set(self.runs_read)
        self.sets = sets
        self.partial = partial
        self.unverified_runs = set(lr_meta.get("unverified_runs") or [])
        self.pairs_unverified = bool(lr_meta.get("pairs_unverified"))
        # files the loop reader reported as pin mismatches, by run
        self.mismatch_files: dict[str, list[str]] = {}
        pins = lr_meta.get("pins") or {}
        for group in ("run_records", "ledgers"):
            for e in pins.get(group) or []:
                if e.get("status") == "mismatch":
                    f = str(e.get("file"))
                    for r in self.runs_read:
                        if f"/{r}/" in f.replace("\\", "/"):
                            self.mismatch_files.setdefault(r, []).append(f)
        pf = pins.get("pin_files") or {}
        for e in pf.get("pins") or []:
            if e.get("status") == "mismatch" and e.get("run"):
                self.mismatch_files.setdefault(e["run"], []).append(str(e.get("file")))
        self.pair_mismatch_files = [str(e.get("file")) for e in (pins.get("pairs") or [])
                                    if e.get("status") in ("mismatch", "not read")]

    def need(self, runs: list[str] | tuple[str, ...], label: str) -> list[str]:
        """Missing runs of ``runs``; refuses (not computed) when some are missing and --partial is not given."""
        missing = [r for r in runs if r not in self.runs_read_set]
        if missing and not self.partial:
            raise NotComputed(f"{label} incomplete: run(s) not read by the loop reader here: {', '.join(missing)} "
                              f"(their loop records are only on the 285H)")
        if len(missing) == len(runs):
            raise NotComputed(f"{label}: none of its runs was read by the loop reader ({', '.join(missing)})")
        return missing

    def L(self, name: str) -> list[dict]:
        runs = set(self.sets[name])
        return [x for x in self.lines if x.get("run_id") in runs]

    def D(self, name: str) -> list[dict]:
        return [x for x in self.L(name) if x.get("done") is True]

    def pin_notes(self, runs, uses_pairs: bool = False) -> list[str]:
        out = []
        bad = [r for r in runs if r in self.runs_read_set and (r in self.unverified_runs or r in self.mismatch_files)]
        if bad:
            out.append("the loop reader reported a pin mismatch for run(s) " + ", ".join(
                f"{r} ({'; '.join(self.mismatch_files.get(r, ['unverified']))})" for r in bad))
        if uses_pairs and self.pairs_unverified:
            out.append("the loop reader reported the reference-pair files unverified ("
                       + "; ".join(self.pair_mismatch_files or ["see its meta.json"]) + ")")
        return out


class Results:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.not_computed: dict[str, str] = {}
        self.notes: dict[str, list[str]] = {}

    def note(self, tid: str, text: str) -> None:
        self.notes.setdefault(tid, []).append(text)

    def put(self, tid: str, value) -> None:
        assert tid in TOKEN_IDS, tid
        if isinstance(value, (np.floating,)):
            value = float(value)
        if isinstance(value, (np.integer,)):
            value = int(value)
        if isinstance(value, float) and not math.isfinite(value):
            self.skip(tid, "non-finite value")
            return
        self.values[tid] = value

    def skip(self, tid: str, reason: str) -> None:
        assert tid in TOKEN_IDS, tid
        self.not_computed[tid] = reason


# 4.2: variant rows and estimand groups -----------------------------------------------------------------------------
def variant_rows(L: list[dict]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in L:
        v = line.get("variant_id")
        r = rows.get(v)
        if r is None:
            r = rows[v] = {"variant_id": v, "label": line.get("proposer_label"), "lines": []}
        r["lines"].append(line)
    return rows


def row_for(L: list[dict], set_name: str, label: str) -> dict:
    hits = [r for r in variant_rows(L).values() if r["label"] == label]
    if len(hits) != 1:
        raise NotComputed(f"selector row({set_name}, {label}) matched {len(hits)} variant rows (exactly one needed)")
    return hits[0]


def estimand_groups(D: list[dict]) -> tuple[dict, int]:
    groups: dict[tuple, dict] = {}
    dup = 0
    for line in D:
        seen = set()
        for r in line.get("reads") or []:
            K = r.get("K")
            if K in seen:  # one read per loop and point
                dup += 1
                continue
            seen.add(K)
            key = (line.get("experiment"), line.get("setting_id"), line.get("variant_id"), line.get("n_val"), K)
            g = groups.get(key)
            if g is None:
                g = groups[key] = {"label": line.get("proposer_label"), "arm": line.get("arm"), "reads": []}
            g["reads"].append((line, r))
    return groups, dup


# section 6: the E6 bootstrap --------------------------------------------------------------------------------------
def seed_parts(experiment, setting_id, variant_id, n_val, K) -> list:
    return ["ratio", experiment, setting_id, variant_id, int(n_val), int(K), "all", "E6"]


def seed_string(parts: list) -> str:
    return "/".join([str(SEED_BASE)] + [str(p) for p in parts])


def generator(parts: list) -> np.random.Generator:
    entropy = [SEED_BASE] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def e6_bootstrap(e2: list[float], vg: list[float], clusters: list, parts: list, n_boot: int = B) -> dict:
    """Two-stage cluster bootstrap of sum(E2)/sum(vgain) (sheet section 6); percentile interval, NaN dropped."""
    G = generator(parts)
    order: list = []
    members: dict = {}
    for i, c in enumerate(clusters):
        if c not in members:
            members[c] = []
            order.append(c)
        members[c].append(i)
    groups = [members[c] for c in order]
    n_groups = len(groups)
    reps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        taken = G.integers(0, n_groups, n_groups) if n_groups > 1 else (0,)
        se = 0.0
        sv = 0.0
        for gi in taken:
            grp = groups[int(gi)]
            s = len(grp)
            for j in G.integers(0, s, s):
                m = grp[int(j)]
                se += e2[m]
                sv += vg[m]
        reps[b] = se / sv if sv != 0.0 else np.nan
    defined = reps[~np.isnan(reps)]
    if defined.size == 0:
        lo = hi = None
    else:
        lo, hi = (float(q) for q in np.quantile(defined, QUANTILES))
    return {"lo": lo, "hi": hi, "undefined": int(n_boot - defined.size), "B": n_boot, "clusters": n_groups}


# token families ---------------------------------------------------------------------------------------------------
def do_e6(ctx: Ctx, res: Results, seeds: dict) -> None:
    for n, toks in E6_TOKENS:
        tids = list(toks.values())
        try:
            missing = ctx.need(ctx.sets["grid"], "set grid")
            D = ctx.D("grid")
            groups, dup = estimand_groups(D)
            hits = [(k, g) for k, g in groups.items()
                    if k[0] == E6_EXPERIMENT and g["label"] == E6_LABEL and g["arm"] == E6_ARM
                    and k[3] == n and k[4] == E6_READ_POINT]
            if len(hits) != 1:
                raise NotComputed(f"selector G({n}) (set grid, experiment {E6_EXPERIMENT}, label {E6_LABEL}, arm "
                                  f"{E6_ARM}, n_val {n}, read point {E6_READ_POINT}) matched {len(hits)} groups "
                                  f"(exactly one needed)")
        except NotComputed as e:
            for t in tids:
                res.skip(t, str(e))
            continue
        key, grp = hits[0]
        common = []
        if missing:
            common.append(f"--partial: set grid computed without run(s) {', '.join(missing)}")
        common += ctx.pin_notes(ctx.sets["grid"])
        if dup:
            common.append(f"{dup} duplicate read point(s) within a line ignored (one read per loop)")
        units = [(line, r) for line, r in grp["reads"]
                 if r.get("incumbent") is not None and r.get("E2") is not None]
        dropped = len(grp["reads"]) - len(units)
        n_trunc = sum(1 for line, r in units if r.get("truncated") is True or line.get("truncated") is True)
        unit_note = (f"G({n}): {len(grp['reads'])} reads, {len(units)} units ({dropped} dropped for a null incumbent "
                     f"or unknown E2; {n_trunc} truncated loops or reads kept)")
        for t in tids:
            for c in common:
                res.note(t, c)
        e2 = [float(r["E2"]) for _, r in units]
        # E2 mean (C15)
        if units:
            s = 0.0
            for v in e2:
                s += v
            res.put(toks["e2"], s / len(e2))
        else:
            res.skip(toks["e2"], f"null by the sheet's rule: G({n}) has no unit")
        res.note(toks["e2"], unit_note)
        # instances (C10 only)
        if "instances" in toks:
            res.put(toks["instances"], len({line.get("instance_id") for line, _ in units}))
            res.note(toks["instances"], unit_note)
        # E6 point and interval need vgain
        e6_tids = [toks["e6"]] + ([toks["pct"]] if "pct" in toks else []) + [toks["lo"], toks["hi"]]
        bad_vg = sum(1 for _, r in units if not is_num(r.get("vgain")))
        if bad_vg:
            for t in e6_tids:
                res.skip(t, f"{bad_vg} unit(s) of G({n}) have no numeric vgain")
            continue
        vg = [float(r["vgain"]) for _, r in units]
        se = 0.0
        sv = 0.0
        for a, b in zip(e2, vg):
            se += a
            sv += b
        for t in e6_tids[:-2]:
            res.note(t, unit_note)
            if not units:
                res.skip(t, f"null by the sheet's rule: G({n}) has no unit")
            elif sv == 0.0:
                res.skip(t, f"null by the sheet's rule: G({n}) has sum of vgain exactly 0")
            else:
                res.put(t, se / sv)
        parts = seed_parts(*key)
        seeds[f"G({n})"] = {"seed_string": seed_string(parts), "units": len(units)}
        if len(units) < 2:
            for t in e6_tids[-2:]:
                res.skip(t, f"null by the sheet's rule: G({n}) has fewer than two units")
            continue
        bs = e6_bootstrap(e2, vg, [line.get("instance_id") for line, _ in units], parts)
        seeds[f"G({n})"].update({"B": bs["B"], "clusters": bs["clusters"], "undefined_replicates": bs["undefined"]})
        for side in ("lo", "hi"):
            t = toks[side]
            res.note(t, unit_note)
            res.note(t, f"seed string {seed_string(parts)}; B {bs['B']}; {bs['clusters']} clusters; "
                        f"{bs['undefined']} undefined replicate(s) dropped (open point 3)")
            if bs[side] is None:
                res.skip(t, "null by the sheet's rule: every replicate undefined")
            else:
                res.put(t, bs[side])


def ops_of(row: dict) -> dict:
    """Sheet 4.4 over a variant row's lines."""
    lines = row["lines"]
    missing: Counter = Counter()
    out: dict = {"loops": len(lines), "truncated_loops": sum(1 for x in lines if x.get("truncated") is True)}
    F = [x["failures"] for x in lines if x.get("failures") is not None]
    attempts = valid = timeouts = impure = sampled = sampled_impure = hb = hbwa = 0
    kinds: Counter = Counter()
    for f in F:
        attempts += ival(f, "attempts", missing)
        valid += ival(f, "valid", missing)
        timeouts += ival(f, "timeouts", missing)
        impure += ival(f, "impure", missing)
        sampled += ival(f, "purity_sampled", missing)
        sampled_impure += ival(f, "purity_sampled_impure", missing)
        hb += ival(f, "headroom_blocked", missing)
        hbwa += ival(f, "headroom_blocked_would_accept", missing)
        for k, v in (f.get("kinds") or {}).items():
            kinds[k] += int(v or 0)
    out.update({
        "lines_with_failures": len(F),
        "attempts": attempts,
        "failure_rate": (attempts - valid) / attempts if attempts else None,
        "timeout_rate": timeouts / attempts if attempts else None,
        "failure_kinds": dict(kinds),
        "impure": impure,
        "purity_sampled": sampled,
        "impure_rate_sampled": sampled_impure / sampled if sampled else None,
        "headroom_blocked": hb,
        "headroom_blocked_would_accept": hbwa,
        "missing_fields": dict(missing),
    })
    done = [x for x in lines if x.get("done") is True]
    cpu_bad = sum(1 for x in done if not is_num(x.get("cpu_core_hours")))
    if done and not cpu_bad:
        s = 0.0
        for x in done:
            s += float(x["cpu_core_hours"])
        out["cpu_core_hours_per_loop"] = s / len(done)
    else:
        out["cpu_core_hours_per_loop"] = None
    out["done_lines"] = len(done)
    out["cpu_bad"] = cpu_bad
    return out


def rate_or_nc(v, what: str):
    return NotComputed(f"null by the sheet's rule: {what} has denominator 0") if v is None else v


def do_ops(ctx: Ctx, res: Results) -> None:
    # (set, label) -> {token id: field}
    plan = [
        ("grid", "luna-flex", {"C90.cpu_h_per_loop": "cpu_core_hours_per_loop"}),
        ("k300", "luna-flex", {"C23.loops": "loops", "C23.trunc": "truncated_loops",
                               "C86.k300_trunc": "truncated_loops"}),
        ("glm", "glm-low", {"C78.glm_fail": "failure_rate", "C78.glm_no_code": "kind:reply/no_code",
                            "C78.glm_timeout": "timeout_rate"}),
        ("f1-controls", "luna-flex", {"C78.luna_grid_fail": "failure_rate", "C78.luna_grid_timeout": "timeout_rate",
                                      "C88.headroom_grid": "headroom_blocked",
                                      "C88.headroom_wa_grid": "headroom_blocked_would_accept",
                                      "C88.impure_grid": "impure", "C88.impure_rate_grid": "impure_rate_sampled",
                                      "C88.sampled_grid": "purity_sampled"}),
        ("real", "luna-flex", {"C78.real_fail": "failure_rate", "C78.real_loops": "loops",
                               "C78.real_timeout": "timeout_rate", "C88.impure_rate_real": "impure_rate_sampled",
                               "C88.impure_real": "impure", "C88.sampled_real": "purity_sampled"}),
    ]
    for set_name, label, fields in plan:
        tids = list(fields)
        try:
            missing = ctx.need(ctx.sets[set_name], f"set {set_name}")
            row = row_for(ctx.L(set_name), set_name, label)
        except NotComputed as e:
            for t in tids:
                res.skip(t, str(e))
            continue
        o = ops_of(row)
        common = []
        if missing:
            common.append(f"--partial: set {set_name} computed without run(s) {', '.join(missing)}")
        common += ctx.pin_notes(ctx.sets[set_name])
        if o["missing_fields"]:
            common.append("failure fields read as 0 where null: " + ", ".join(
                f"{k} x{v}" for k, v in sorted(o["missing_fields"].items())))
        for t, field in fields.items():
            for c in common:
                res.note(t, c)
            if field.startswith("kind:"):
                key = field[5:]
                if key in o["failure_kinds"]:
                    res.put(t, o["failure_kinds"][key])
                else:
                    res.put(t, 0)
                    res.note(t, f"key '{key}' absent from every line's failures.kinds of row({set_name}, {label}): "
                                f"counted 0")
            elif field == "cpu_core_hours_per_loop":
                v = o[field]
                if v is None:
                    why = ("the row has no done line" if not o["done_lines"]
                           else f"{o['cpu_bad']} done line(s) lack a numeric cpu_core_hours")
                    res.skip(t, f"null: {why}")
                else:
                    res.put(t, v)
            elif field in ("failure_rate", "timeout_rate", "impure_rate_sampled"):
                v = rate_or_nc(o[field], f"{field} of row({set_name}, {label})")
                if isinstance(v, NotComputed):
                    res.skip(t, str(v))
                else:
                    res.put(t, v)
            else:
                res.put(t, o[field])
    # C86 cross-check (section 5): sum over n of truncated-by-n for m2-k300 against C23.trunc
    if "C86.k300_trunc" in res.values:
        lines = [x for x in ctx.L("k300") if x.get("run_id") == "m2-k300"]
        if not lines:
            res.note("C86.k300_trunc", "cross-check not applicable: no m2-k300 line in set k300")
        else:
            row = row_for(ctx.L("k300"), "k300", "luna-flex")
            all_variant = all(x.get("variant_id") == row["variant_id"] for x in lines)
            by_n = Counter(x.get("n_val") for x in lines if x.get("truncated") is True)
            total = sum(by_n.values())
            same = total == res.values["C86.k300_trunc"]
            res.note("C86.k300_trunc", (f"cross-check: sum over n of truncated-by-n for m2-k300 = {total}; "
                                        f"every m2-k300 line has the row's variant: {all_variant}; "
                                        f"equals the row's truncated_loops: {same}"))


def do_quality(ctx: Ctx, res: Results) -> None:
    c39 = {"C39.loops": ("pool-009", "loops"), "C39.p_pool003": ("pool-003", "p"),
           "C39.p_pool006": ("pool-006", "p"), "C39.p_pool009": ("pool-009", "p")}
    tids = list(c39) + ["C40.deff", "C40.deff_df"]
    try:
        missing = ctx.need(ctx.sets["f1-controls"], "set f1-controls")
    except NotComputed as e:
        for t in tids:
            res.skip(t, str(e))
        return
    common = []
    if missing:
        common.append(f"--partial: set f1-controls computed without run(s) {', '.join(missing)}")
    common += ctx.pin_notes(ctx.sets["f1-controls"])
    for t in tids:
        for c in common:
            res.note(t, c)
    Dq = [x for x in ctx.D("f1-controls") if isinstance(x.get("quality"), dict)]
    groups: dict[tuple, dict] = {}
    for x in Dq:
        key = (x.get("variant_id"), x.get("arm"), x.get("instance_id"))
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"label": x.get("proposer_label"), "lines": []}
        g["lines"].append(x)
    for t, (inst, what) in c39.items():
        hits = [g for k, g in groups.items() if g["label"] == "luna-flex" and k[1] == "F1" and k[2] == inst]
        if len(hits) != 1:
            res.skip(t, f"selector (luna-flex, F1, {inst}) over D(f1-controls) matched {len(hits)} groups "
                        f"(exactly one needed)")
            continue
        g = hits[0]
        if what == "loops":
            res.put(t, len(g["lines"]))
            continue
        lab = sum(int(x["quality"].get("n_labelled") or 0) for x in g["lines"])
        imp = sum(int(x["quality"].get("n_improving") or 0) for x in g["lines"])
        if lab == 0:
            res.skip(t, f"null by the sheet's rule: (luna-flex, F1, {inst}) has no labelled proposal")
        else:
            res.put(t, imp / lab)
    # C40: Pearson dispersion for (variant 013b33a89bb6, arm F1)
    sel = [x for x in Dq if x.get("variant_id") == C40_VARIANT and x.get("arm") == C40_ARM]
    if not sel:
        for t in ("C40.deff", "C40.deff_df"):
            res.skip(t, f"selector (variant {C40_VARIANT}, arm {C40_ARM}) over D(f1-controls) matched no line")
        return
    order: list = []
    by_inst: dict = {}
    for x in sel:
        i = x.get("instance_id")
        if i not in by_inst:
            by_inst[i] = []
            order.append(i)
        by_inst[i].append(x)
    chi = 0.0
    df = 0
    used = skipped = 0
    for inst in order:
        pairs = []
        for x in by_inst[inst]:
            m = int(x["quality"].get("n_labelled") or 0)
            xx = int(x["quality"].get("n_improving") or 0)
            if m != 0:
                pairs.append((m, xx))
        if len(pairs) < 2:
            skipped += 1
            continue
        X = sum(p[1] for p in pairs)
        M = sum(p[0] for p in pairs)
        if X == 0 or X == M:
            skipped += 1
            continue
        p = X / M
        sub = 0.0
        for m, xx in pairs:
            mp = m * p
            sub += (xx - mp) ** 2 / (mp * (1.0 - p))
        chi += sub
        df += len(pairs) - 1
        used += 1
    note = f"{len(order)} instance(s) of the variant and arm: {used} used, {skipped} skipped"
    res.note("C40.deff", note)
    res.note("C40.deff_df", note)
    res.put("C40.deff_df", df)
    if df == 0:
        res.skip("C40.deff", "null by the sheet's rule: df = 0")
    else:
        res.put("C40.deff", chi / df)


def do_runs(ctx: Ctx, res: Results) -> None:
    # F1S: m2-f1-grid's run record (sheet 4.6)
    for t, f in (("F1S.sessions", "sessions"), ("F1S.infra_hashes", "infra_hashes")):
        try:
            ctx.need(["m2-f1-grid"], "run m2-f1-grid")
            r = ctx.runs.get("m2-f1-grid")
            if r is None:
                raise NotComputed("runs.jsonl has no entry for m2-f1-grid")
            v = r.get(f)
            if v is None:
                raise NotComputed(f"null: runs.jsonl's {f} for m2-f1-grid is null")
            res.put(t, len(v) if f == "infra_hashes" else int(v))
            for c in ctx.pin_notes(["m2-f1-grid"]):
                res.note(t, c)
        except NotComputed as e:
            res.skip(t, str(e))
    # C85.c5f0f3_config
    t = "C85.c5f0f3_config"
    try:
        ctx.need(["m2-c5-f0f3"], "run m2-c5-f0f3")
        r = ctx.runs.get("m2-c5-f0f3")
        if r is None:
            raise NotComputed("runs.jsonl has no entry for m2-c5-f0f3")
        if r.get("loops_in_config") is None:
            raise NotComputed("null: runs.jsonl's loops_in_config for m2-c5-f0f3 is null (no partition.json)")
        res.put(t, int(r["loops_in_config"]))
        for c in ctx.pin_notes(["m2-c5-f0f3"]):
            res.note(t, c)
    except NotComputed as e:
        res.skip(t, str(e))
    # C85.not_done and not_started over set sens
    try:
        missing = ctx.need(ctx.sets["sens"], "set sens")
    except NotComputed as e:
        res.skip("C85.not_done", str(e))
        res.skip("C85.not_started", str(e))
    else:
        present = [r for r in ctx.sets["sens"] if r in ctx.runs_read_set]
        common = []
        if missing:
            common.append(f"--partial: set sens computed without run(s) {', '.join(missing)}")
        common += ctx.pin_notes(ctx.sets["sens"])
        L = ctx.L("sens")
        not_done = sum(1 for x in L if x.get("done") is not True)
        absent = [r for r in present if r not in ctx.runs]
        pending = sum(len(ctx.runs[r].get("loops_pending") or []) for r in present if r in ctx.runs)
        not_started = sum(len(ctx.runs[r].get("not_started") or []) for r in present if r in ctx.runs)
        for tt in ("C85.not_done", "C85.not_started"):
            for c in common:
                res.note(tt, c)
            if absent:
                res.note(tt, f"runs.jsonl has no entry for read run(s) {', '.join(absent)}")
        res.put("C85.not_done", not_done)
        res.note("C85.not_done", (f"cross-check: sum of len(loops_pending) over the set's runs.jsonl entries = "
                                  f"{pending}; equals the count of started lines not done: {pending == not_done}"))
        if absent:
            res.skip("C85.not_started", f"runs.jsonl has no entry for read run(s) {', '.join(absent)}")
        else:
            res.put("C85.not_started", not_started)
    # T2: truncated loops of one run at one n (needs only that run)
    for t, run, n in (("T2.controls_trunc_2000", "m2-controls", 2000),
                      ("T2.online_trunc_200", "m3-online-confirmation", 200)):
        try:
            ctx.need([run], f"run {run}")
        except NotComputed as e:
            res.skip(t, str(e))
            continue
        lines = [x for x in ctx.lines if x.get("run_id") == run and x.get("n_val") == n]
        if not lines:
            res.skip(t, f"null by the sheet's rule: run {run} has no started line at n = {n}")
            continue
        res.put(t, sum(1 for x in lines if x.get("truncated") is True))
        for c in ctx.pin_notes([run]):
            res.note(t, c)


def do_ref(ctx: Ctx, res: Results) -> None:
    tids = ["C87.k300_ref_host", "C87.k300_ref_sandbox"]
    try:
        missing = ctx.need(ctx.sets["k300"], "set k300")
    except NotComputed as e:
        for t in tids:
            res.skip(t, str(e))
        return
    hit = None
    for x in ctx.L("k300"):
        if (x.get("namespace"), x.get("instance_id"), x.get("draw")) == ("main", "pool-003", 0) \
                and isinstance(x.get("ref"), dict):
            hit = x
            break
    if hit is None:
        for t in tids:
            res.skip(t, "selector (main, pool-003, draw 0) with a ref block matched no line of L(k300)")
        return
    common = []
    if missing:
        common.append(f"--partial: set k300 computed without run(s) {', '.join(missing)}")
    common += ctx.pin_notes(ctx.sets["k300"], uses_pairs=True)
    for t in tids:
        for c in common:
            res.note(t, c)
        res.note(t, f"the first matching line of L(k300) is run {hit.get('run_id')}, loop {hit.get('loop_id')}")
    ref = hit["ref"]
    status = ref.get("status")
    if status != "ok":
        for t in tids:
            res.skip(t, f"null by the sheet's rule: that line's ref.status is {status!r}, not 'ok'")
        return
    for t, f in zip(tids, ("R_ref", "R_ref_sandbox")):
        v = ref.get(f)
        if not is_num(v):
            res.skip(t, f"null: ref.{f} is missing or not a finite number")
        else:
            res.put(t, float(v))


# main -------------------------------------------------------------------------------------------------------------
def parse_sets(items: list[list[str]] | None) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    sets = {k: list(v) for k, v in DEFAULT_SETS.items()}
    replaced: dict[str, list[str]] = {}
    for group in items or []:
        for item in group:
            if "=" not in item:
                raise Refused(f"--set expects NAME=RUN[,RUN...], got {item!r}")
            name, runs = item.split("=", 1)
            name = name.strip()
            if name not in DEFAULT_SETS:
                raise Refused(f"--set: unknown set {name!r} (sets: {', '.join(DEFAULT_SETS)})")
            rl = [r.strip() for r in runs.split(",") if r.strip()]
            if not rl:
                raise Refused(f"--set {name}: no run given")
            sets[name] = rl
            replaced[name] = rl
    return sets, replaced


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.rederive.loop_aggregates", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--loops-dir", default=None, type=Path)
    ap.add_argument("--raw-root", default=Path("results/raw/loops"), type=Path)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--set", dest="sets", action="append", nargs="+", default=None, metavar="NAME=RUN[,RUN...]")
    args = ap.parse_args(argv)

    out: Path = args.out
    taken = [n for n in ("values.json", "meta.json") if (out / n).exists()]
    if taken:
        print(f"refused: {display_path(out)} already holds {', '.join(taken)}", file=sys.stderr)
        return 2
    try:
        sets, replaced = parse_sets(args.sets)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    trial = bool(replaced)
    loops_dir: Path = args.loops_dir if args.loops_dir is not None else Path(os.path.abspath(out)).parent / "loops"

    t0_wall, t0_cpu, started = time.time(), time.process_time(), utc_now()
    try:
        paths = {n: loops_dir / n for n in ("loops.jsonl", "runs.jsonl", "meta.json")}
        for n, p in paths.items():
            if not p.is_file():
                raise Refused(f"the loop reader's {n} is missing in {display_path(loops_dir)}")
        data = {n: p.read_bytes() for n, p in paths.items()}
        shas = {n: sha256_bytes(d) for n, d in data.items()}
        lr_meta = json.loads(data["meta.json"].decode("utf-8"))
        recorded = (lr_meta.get("outputs") or {})
        for n in ("loops.jsonl", "runs.jsonl"):
            if recorded.get(n) != shas[n]:
                raise Refused(f"sha256 of {display_path(paths[n])} differs from the one the loop reader's meta.json "
                              f"records for it (or none is recorded)")
        lines = read_jsonl_bytes(data["loops.jsonl"], "loops.jsonl")
        runs = read_jsonl_bytes(data["runs.jsonl"], "runs.jsonl")
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2

    ctx = Ctx(lines, runs, lr_meta, sets, args.partial)
    res = Results()
    seeds: dict = {}
    do_e6(ctx, res, seeds)
    do_ops(ctx, res)
    do_quality(ctx, res)
    do_runs(ctx, res)
    do_ref(ctx, res)

    # every token exactly once
    for t in TOKEN_IDS:
        if t in res.values and t in res.not_computed:
            del res.not_computed[t]
        if t not in res.values and t not in res.not_computed:
            res.skip(t, "not reached (program error)")
    assert set(res.values) | set(res.not_computed) == set(TOKEN_IDS)
    assert not set(res.values) & set(res.not_computed)

    values_obj = {
        "unit": UNIT,
        "values": {t: res.values[t] for t in TOKEN_IDS if t in res.values},
        "notes": {t: "; ".join(res.notes[t]) for t in TOKEN_IDS if t in res.notes},
        "not_computed": {t: res.not_computed[t] for t in TOKEN_IDS if t in res.not_computed},
        "seed_scheme": "reproduced",
        "se": {},
        "trial": trial,
    }
    values_text = json.dumps(values_obj, indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    values_bytes = values_text.encode("utf-8")

    lr_raw_root = (lr_meta.get("roots") or {}).get("raw_root")
    raw_given = display_path(args.raw_root) if args.raw_root.is_absolute() else norm_root(args.raw_root)
    raw_match = norm_root(lr_raw_root) == raw_given if lr_raw_root is not None else None
    lr_run_id = lr_meta.get("run_id")
    lr_run_id_source = "loop reader meta.json run_id"
    if lr_run_id is None:
        lr_run_id = Path(os.path.abspath(loops_dir)).parent.name
        lr_run_id_source = "the loop reader's meta.json has no run_id: the name of the loops folder's parent"
    lr_git = lr_meta.get("git") or {}
    read_set = set(lr_meta.get("runs_read") or [])
    meta = {
        "unit": UNIT,
        "sheet": SHEET,
        "sheet_sha256": sha256_bytes((REPO_ROOT / SHEET).read_bytes()) if (REPO_ROOT / SHEET).exists() else None,
        "git": git_state(),
        "command": [sys.executable.replace(str(Path.home()), "~"), "-m", "analysis.rederive.loop_aggregates",
                    *(sys.argv[1:] if argv is None else argv)],
        "started_utc": started,
        "ended_utc": None,
        "cpu_seconds": None,
        "wall_seconds": None,
        "inputs": {n: {"path": display_path(paths[n]), "sha256": shas[n]} for n in paths},
        "loop_reader": {
            "run_id": lr_run_id,
            "run_id_source": lr_run_id_source,
            "git_commit": lr_git.get("commit"),
            "git_dirty_tracked": lr_git.get("dirty_tracked"),
            "module_sha256": lr_git.get("module_sha256"),
            "runs_read": list(lr_meta.get("runs_read") or []),
            "runs_skipped": list((lr_meta.get("runs_skipped") or {}).keys()),
            "unverified_runs": list(lr_meta.get("unverified_runs") or []),
            "pairs_unverified": lr_meta.get("pairs_unverified"),
            "pin_mismatches": lr_meta.get("pin_mismatches"),
        },
        "raw_root": {"given": raw_given, "loop_reader": lr_raw_root, "match": raw_match,
                     "note": "not read by this program (sheet section 8)"},
        "sets": {name: {"runs": list(rl), "replaced_by_set_option": name in replaced,
                        "complete": all(r in read_set for r in rl),
                        "missing_runs": [r for r in rl if r not in read_set],
                        "lines": len(ctx.L(name)), "done_lines": len(ctx.D(name))}
                 for name, rl in sets.items()},
        "trial": trial,
        "partial": bool(args.partial),
        "seed_scheme": {"scheme": "reproduced", "B": B, "base": SEED_BASE,
                        "parts": ["ratio", "<experiment>", "<setting_id>", "<variant_id>", "<n_val:int>",
                                  "<read point:int>", "all", "E6"],
                        "generator": "numpy.random.default_rng(SeedSequence([20261016, zlib.crc32(str(p)), ...]))",
                        "interval": "percentile 2.5%/97.5%, numpy linear quantile, undefined replicates dropped",
                        "groups": seeds},
        "lines": {"loops.jsonl": len(lines), "runs.jsonl": len(runs)},
        "tokens": {"total": len(TOKEN_IDS), "computed": len(values_obj["values"]),
                   "not_computed": len(values_obj["not_computed"])},
        "outputs": {"values.json": sha256_bytes(values_bytes)},
    }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "values.json", "wb") as f:
        f.write(values_bytes)
    meta["ended_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    meta["wall_seconds"] = time.time() - t0_wall
    meta_text = json.dumps(meta, indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    with open(out / "meta.json", "wb") as f:
        f.write(meta_text.encode("utf-8"))

    print(f"lines read: loops.jsonl {len(lines)}, runs.jsonl {len(runs)}; loop reader runs read "
          f"{len(read_set)}")
    for name, s in meta["sets"].items():
        print(f"set {name}: {len(s['runs'])} run(s), {len(s['runs']) - len(s['missing_runs'])} read, "
              f"{s['lines']} lines ({s['done_lines']} done){' [--set]' if s['replaced_by_set_option'] else ''}")
    print(f"raw-root mismatches: {0 if raw_match in (True, None) else 1}")
    print(f"tokens: {len(TOKEN_IDS)}; computed {meta['tokens']['computed']}, not computed "
          f"{meta['tokens']['not_computed']}; trial {trial}; partial {bool(args.partial)}")
    for n in paths:
        print(f"{display_path(paths[n])} {shas[n]}")
    print(f"{display_path(out / 'values.json')} {sha256_bytes(values_bytes)}")
    print(f"{display_path(out / 'meta.json')} {sha256_bytes(meta_text.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
