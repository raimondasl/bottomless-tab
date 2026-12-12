"""Blind re-derivation of the G3 confirmatory numbers (group `g3`; sheet `docs/rederive/g3.md`).

Written from the sheet, `docs/g3-interface.md`, `PREREG.md` and the shared sheets (`docs/rederive/loops.md`,
`docs/rederive/edits.md`) alone; no original code was read. Everything starts from the shared loop reader's lines, the
shared edit table's rows and the online loops' proposal records. The program rebuilds the evaluator's quantities from
the edit table (sheet D8), recomputes both Holm runs and the BH run, and fits every mixed model by its own method
(class M).

Run:
    uv run python -m analysis.rederive.g3 --out DIR [--loops-out DIR_L] [--edits-out DIR_E]
        [--raw-root results/raw/loops] [--runlist ...] [--real-eval ...] [--top2 ...]
        [--B-primary 20000] [--B-members 2000] [--stage exports|all] [--try] [--try-counts RUN ...]

Console: counts, paths and sha256s only. Exit 0 done, 2 refused, 3 error (traceback in DIR/errors.txt).
"""
from __future__ import annotations

import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")
_NUMPY_PRELOADED = "numpy" in sys.modules
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
UNIT = "g3"
SEED = 20261016
ALPHA = 0.05
Q_BH = 0.1
B_PRIMARY = 20000
B_MEMBERS = 2000

FAMILY = ["h1_slope", "h2_share", "tpe_contrast", "h3_n200", "h3_n2000plus", "f0_f1", "tau", "h4_cut"]
MEMBERS = [f"m{i:02d}" for i in range(1, 18)]
SELECTIONS = ["luna", "tpe", "c2", "f0", "k300", "online_rank1", "online_rank2", "real_greedy", "real_online_rank1",
              "real_online_rank2"]
PARTNERS = {"online_rank1": "luna", "online_rank2": "luna", "real_online_rank1": "real_greedy",
            "real_online_rank2": "real_greedy"}
REF = "effect_size_k1"
TAU_GATES = ["effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar", "llm_judge"]
H3_N200 = ["split_validation", "fresh_seed"]
H3_BIG = ["split_validation", "train_cv", "fresh_seed", "thresholdout", "reuse_sign", "bonferroni_mcnemar",
          "llm_judge", "fresh_agent_recovery", "occam_B32"]
OCCAM_PAIR = ("occam_B32", "fresh_seed")
PAIR_NAME = "occam_B32&fresh_seed"
H2_SHARE = 0.5      # PREREG.md:709 (the share s of the claim "at least 50%")
F0_RATIO = 0.7      # PREREG.md:710
LUNA_ARM = "F1/D1/K100/luna-flex"
K_CURVE = (10, 30, 100, 300)
NS = (200, 2000, 20000)

DEFAULTS = {
    "runlist": "results/g3-runlist/g3-runlist-20261127/runlist.json",
    "real_eval": "results/g3-runlist/g3-real-eval-20261127/real_eval.json",
    "top2": "results/gates-top2/m2-top2/top2.json",
}
PINS = {
    "results/g3-runlist/g3-runlist-20261127/runlist.json":
        "2ac47b1f5860922ecd9fb8a373dd4e46dff48bcf0f720754918b52da162e48db",
    "results/g3-runlist/g3-real-eval-20261127/real_eval.json":
        "20f2a8d6bad7dbb310c80690178c96627271b3b7dd3694379af1fcda54e1c3bf",
    "results/gates-top2/m2-top2/top2.json":
        "f0cdd102dcbb64e95de06ba09a00b0ae5a6cdff9e33e6637b905af9279bd7c09",
    "harness/configs/m2-f1-grid.json": "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353",
    "harness/configs/m3-real-greedy.json": "e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9",
}
SEED_LABELS = {m: f"g3-{m}" for m in ["m04", "m08", "m09", "m10", "m11", "m12", "m13", "m14", "m15", "m16", "m17"]}

# LMM failure-rule constants (PREREG.md:1135-1142; sheet D5a, D5b)
LMM_LOW, LMM_HIGH, LMM_BOUNDARY = -30.0, 15.0, -23.0
FLAT_CURV = 1e-2
HESS_STEP = 1e-4
GRAD_STEP = 1e-6
GRAD_TOL = 1e-3
QC_TOL = 1e-2
LL_SD_LOW, LL_SD_HIGH, LL_SD_BOUNDARY = -12.0, 3.0, -11.5


# ---------------------------------------------------------------------------------------------------------------
# Errors and bookkeeping
# ---------------------------------------------------------------------------------------------------------------

class Refused(Exception):
    """A stop: one line `refused: <code>` on stderr, exit 2."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class NotComputed(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NC:
    """A placeholder for a quantity that could not be computed, with its reason."""

    def __init__(self, reason: str):
        self.reason = reason

    def __repr__(self):  # pragma: no cover
        return f"NC({self.reason!r})"


def need(x):
    if isinstance(x, NC):
        raise NotComputed(x.reason)
    return x


_STATE = {"try": False}


def missing(reason: str, code: str):
    """A missing input: in a try the tokens that need it are not computed; in an official run it is a stop."""
    if _STATE["try"]:
        raise NotComputed(reason)
    raise Refused(code)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return p.as_posix()


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def r12(x):
    """B4's rounding (numpy.round(x, 12)); NaN stays NaN; '+ 0.0' turns -0.0 into 0.0."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return np.round(x, 12) + 0.0
    v = float(np.round(float(x), 12)) + 0.0
    return v


def fnum(x):
    """A finite Python float, or None."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def write_json(path: Path, obj) -> str:
    data = (json.dumps(jsonable(obj), indent=1, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


class Inputs:
    """Every file read, with its sha256; proposal records are folded into one digest."""

    def __init__(self):
        self.files: dict[str, str] = {}
        self.proposals: dict[str, str] = {}

    def read(self, path: Path, proposals: bool = False) -> bytes:
        with open(path, "rb") as f:
            b = f.read()
        h = sha256_bytes(b)
        (self.proposals if proposals else self.files)[rel(path)] = h
        return b

    def proposals_digest(self) -> dict:
        lines = sorted(f"{p} {h}" for p, h in self.proposals.items())
        return {"count": len(lines), "sha256": sha256_bytes("".join(x + "\n" for x in lines).encode("utf-8"))}


def parse_jsonl(b: bytes, where: str) -> list[dict]:
    text = b.decode("utf-8")
    parts = text.split("\n")
    out = []
    # the last element is "" when the file ends with a newline; otherwise it is a torn write, ignored
    for i, line in enumerate(parts[:-1]):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except ValueError:
            raise Refused(f"damaged-record ({where})")
        out.append(o)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Claims and evidence (sheet D4-D6; interface 6.4-6.8)
# ---------------------------------------------------------------------------------------------------------------

class Claim:
    def __init__(self, kind, lo=None, hi=None, point_at_least=None, side=None):
        self.kind, self.lo, self.hi, self.point_at_least, self.side = kind, lo, hi, point_at_least, side

    def as_dict(self):
        return {"kind": self.kind, "lo": self.lo, "hi": self.hi, "point_at_least": self.point_at_least,
                "side": self.side}


def band(lo, hi):
    return Claim("band", lo=lo, hi=hi)


def at_least(x):
    return Claim("at_least", lo=x)


def at_most(x):
    return Claim("at_most", hi=x)


def nonzero(side=None, point_at_least=None):
    return Claim("nonzero", side=side, point_at_least=point_at_least)


CLAIMS = {
    "h1_slope": band(-0.65, -0.35),
    "h2_share": at_least(0.0),
    "tpe_contrast": band(-0.5, 0.5),
    "h3_n200": at_least(0.05),
    "h3_n2000plus": at_most(0.05),
    "f0_f1": at_least(0.0),
    "tau": at_least(0.5),
    "h4_cut": nonzero(side="positive", point_at_least=0.3),
    "m01": band(1, 4), "m02": at_least(0.0), "m03": at_most(0.0), "m04": at_least(0.0),
    "m05": at_most(0.05), "m06": at_most(0.05), "m07": band(-0.03, 0.03),
}
for _m in ["m08", "m09", "m10", "m11", "m12", "m13", "m14", "m15", "m16", "m17"]:
    CLAIMS[_m] = nonzero()


def lerp(a: float, b: float, t: float) -> float:
    """numpy's linear interpolation (numpy.lib._function_base_impl._lerp), for finite a, b."""
    diff = b - a
    if t >= 0.5:
        return b - diff * (1.0 - t)
    return a + diff * t


def qlin(s: np.ndarray, q: float) -> float:
    """numpy's default (linear) quantile on sorted values, with interface 6.4's rule for infinite neighbours."""
    n = len(s)
    if n == 0:
        return float("nan")
    h = (n - 1) * q
    i = int(math.floor(h))
    if i >= n - 1:
        return float(s[n - 1])
    if i < 0:
        return float(s[0])
    f = h - i
    a, b = float(s[i]), float(s[i + 1])
    if f == 0 or a == b:
        return a
    if math.isinf(a):
        return a
    if math.isinf(b):
        return b
    return lerp(a, b, f)


class Ev:
    kind = "none"
    point = None
    multiplicity = 1
    condition_point = None

    def pg(self, x):
        return 1.0

    def pl(self, x):
        return 1.0

    def interval(self, level):
        return (None, None)

    def ci95(self):
        return list(self.interval(0.95))

    def ci90(self):
        return list(self.interval(0.90))


class Boot(Ev):
    kind = "boot"

    def __init__(self, point, reps, rule="against"):
        reps = np.asarray(reps, dtype=np.float64).ravel()
        self.point = fnum(point)
        self.reps = reps
        self.B = len(reps)
        nan = np.isnan(reps)
        self.U = int(nan.sum())
        self.defined = np.sort(reps[~nan])
        self.rule = rule

    @property
    def undefined_share(self):
        return self.U / self.B if self.B > 0 else None

    def pg(self, x):
        c = int(np.searchsorted(self.defined, x, side="right"))
        return min(1.0, (1 + c + self.U) / (self.B + 1))

    def pl(self, x):
        c = len(self.defined) - int(np.searchsorted(self.defined, x, side="left"))
        return min(1.0, (1 + c + self.U) / (self.B + 1))

    def interval(self, level):
        q = (1 - level) / 2
        if self.B == 0:
            return (None, None)
        if self.rule == "against":
            lo_arr = np.sort(np.where(np.isnan(self.reps), -np.inf, self.reps))
            hi_arr = np.sort(np.where(np.isnan(self.reps), np.inf, self.reps))
            lo, hi = qlin(lo_arr, q), qlin(hi_arr, 1 - q)
        else:
            if len(self.defined) == 0:
                return (None, None)
            lo, hi = qlin(self.defined, q), qlin(self.defined, 1 - q)
        return (fnum(lo), fnum(hi))


class Wald(Ev):
    kind = "wald"

    def __init__(self, beta, se, df, multiplicity=1, condition_point=None):
        self.point = fnum(beta)
        self.se = float(se)
        self.df = float(df)
        self.multiplicity = multiplicity
        self.condition_point = condition_point

    def _z(self, x):
        return (self.point - x) / self.se

    def pg(self, x):
        from scipy import stats
        return float(stats.t.sf(self._z(x), self.df))

    def pl(self, x):
        from scipy import stats
        return float(stats.t.cdf(self._z(x), self.df))

    def interval(self, level):
        from scipy import stats
        qq = float(stats.t.ppf(1 - (1 - level) / 2, self.df))
        return (fnum(self.point - qq * self.se), fnum(self.point + qq * self.se))


class NoEv(Ev):
    """A failed mixed fit or a not-testable side: no point, p = 1, interval (-inf, +inf)."""

    def __init__(self, why: str, failed: bool = False):
        self.why = why
        self.failed = failed


def p_single(ev: Ev, cl: Claim) -> float:
    if ev.point is None:
        return 1.0
    if cl.kind == "band":
        return max(ev.pg(cl.lo), ev.pl(cl.hi))
    if cl.kind == "at_least":
        return ev.pg(cl.lo)
    if cl.kind == "at_most":
        return ev.pl(cl.hi)
    if cl.side == "positive":
        return min(1.0, 2 * ev.pg(0.0))
    return min(1.0, 2 * min(ev.pg(0.0), ev.pl(0.0)))


def p_value(ev: Ev, cl: Claim) -> float:
    ps = p_single(ev, cl)
    m = ev.multiplicity
    return ps if m == 1 else min(1.0, m * ps)


def check_level(cl: Claim, alpha: float, m: int) -> float:
    a = alpha / m
    return 1 - a if cl.kind == "nonzero" else 1 - 2 * a


def interval_check(cl: Claim, lo, hi) -> bool:
    low = -math.inf if lo is None else lo
    high = math.inf if hi is None else hi
    if cl.kind == "band":
        return cl.lo < low and high < cl.hi
    if cl.kind == "at_least":
        return cl.lo < low
    if cl.kind == "at_most":
        return high < cl.hi
    if cl.side == "positive":
        return low > 0
    return low > 0 or high < 0


def point_ok(ev: Ev, cl: Claim) -> bool:
    if ev.point is None:
        return False
    if cl.point_at_least is None:
        return True
    v = ev.condition_point if ev.condition_point is not None else ev.point
    return v >= cl.point_at_least


def holm(entries: list) -> dict:
    """entries: (name, evidence, claim) in family order. Returns per name its Holm row (sheet D6)."""
    m = len(entries)
    ps = [p_value(ev, cl) for _, ev, cl in entries]
    order = sorted(range(m), key=lambda i: ps[i])
    rows = {}
    stopped = False
    running = 0.0
    for j, i in enumerate(order):
        name, ev, cl = entries[i]
        sa = ALPHA / (m - j)
        lvl = check_level(cl, sa, ev.multiplicity)
        lo, hi = ev.interval(lvl)
        ic = ev.point is not None and interval_check(cl, lo, hi)
        running = max(running, min(1.0, (m - j) * ps[i]))
        rejected = (not stopped) and ic
        rows[name] = {"point": ev.point, "p": ps[i], "p_holm": running, "rank": j, "step_alpha": sa,
                      "interval_level": lvl, "interval": [lo, hi], "interval_check": ic, "holm_stopped": stopped,
                      "rejected": rejected, "point_ok": point_ok(ev, cl)}
        if not rejected:
            stopped = True
    return rows


def bh(ps: list) -> list:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [None] * m
    running = None
    for j in reversed(range(m)):
        i = order[j]
        v = min(1.0, m * ps[i] / (j + 1))
        running = v if running is None else min(running, v)
        out[i] = running
    return out


# ---------------------------------------------------------------------------------------------------------------
# Seeded multiplicities (sheet D3; interface 6.1-6.3)
# ---------------------------------------------------------------------------------------------------------------

def seed_string(parts) -> str:
    return "/".join([str(SEED)] + [str(p) for p in parts])


def rng_for(parts):
    ent = [SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(ent))


def two_stage(labels: list, B: int, parts) -> np.ndarray:
    """(B, U) multiplicities: groups by instance label in order of first appearance (interface 6.2)."""
    U = len(labels)
    W = np.zeros((B, U), dtype=np.float64)
    if U == 0 or B == 0:
        return W
    groups: dict = {}
    for u, lab in enumerate(labels):
        groups.setdefault(lab, []).append(u)
    G = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    sizes = [len(g) for g in G]
    I = len(G)
    rng = rng_for(parts)
    for b in range(B):
        drawn = [0] if I == 1 else rng.integers(0, I, I)
        idx = []
        for gi in drawn:
            s = sizes[int(gi)]
            k = rng.integers(0, s, s)
            idx.append(G[int(gi)][k])
        W[b] = np.bincount(np.concatenate(idx), minlength=U)
    return W


def wmean(Wr: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per replicate sum(w v) / sum(w); NaN when sum(w) = 0. Wr: (B, R) row weights."""
    num = Wr @ v
    den = Wr.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def cell_key(r) -> tuple:
    return (r["namespace"], r["instance_id"], int(r["draw"]))


def cell_units(rows: list) -> tuple[np.ndarray, list]:
    keys: dict = {}
    labels = []
    idx = []
    for r in rows:
        k = cell_key(r)
        if k not in keys:
            keys[k] = len(keys)
            labels.append(r["instance_id"])
        idx.append(keys[k])
    return np.asarray(idx, dtype=np.int64), labels


def loop_units(rows: list) -> tuple[np.ndarray, list]:
    return np.arange(len(rows), dtype=np.int64), [r["instance_id"] for r in rows]


def mean_boot(rows: list, values: np.ndarray, units: str, B: int, parts, rule="against", W=None):
    """Mean of values over rows (point) and the weighted-mean replicates."""
    if units == "cell":
        uidx, labels = cell_units(rows)
    else:
        uidx, labels = loop_units(rows)
    if W is None:
        W = two_stage(labels, B, parts)
    point = float(np.mean(values)) if len(values) else None
    reps = wmean(W[:, uidx], values) if len(values) else np.full(B, np.nan)
    return Boot(point, reps, rule), W, uidx


# ---------------------------------------------------------------------------------------------------------------
# Loop lines, selections and rows (sheet D1, D2)
# ---------------------------------------------------------------------------------------------------------------

def sort_rows(rows: list) -> list:
    return sorted(rows, key=lambda r: (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"])))


def arm_key(line: dict) -> str:
    return f"{line.get('arm')}/{line.get('disclosure')}/K{line.get('K')}/{line.get('proposer_label')}"


def make_row(line: dict, K: int = 100):
    """A row at read point K (sheet D2), or (None, reason)."""
    if not line.get("done"):
        return None, "not done"
    rd = None
    for e in line.get("reads") or []:
        if e.get("K") == K:
            rd = e
            break
    if rd is None:
        return None, f"no read at K={K}"
    if rd.get("T_K") is None:
        return None, "T_K null"
    s0 = line.get("sigma0_ll")
    if s0 is None or s0 == 0:
        return None, "sigma0 null or zero"
    V0, T0, VK, TK = line.get("V_0"), line.get("T_0"), rd.get("V_K"), rd.get("T_K")
    if V0 is None or T0 is None or VK is None:
        return None, "V_0, T_0 or V_K null"
    n = int(line["n_val"])
    su = s0 / math.sqrt(n)
    vgain = V0 - VK
    tgain = T0 - TK
    O = vgain - tgain
    row = {
        "run_id": line["run_id"], "loop_id": line["loop_id"], "namespace": line["namespace"],
        "instance_id": line["instance_id"], "draw": int(line["draw"]), "n_val": n, "arm": line.get("arm"),
        "disclosure": line.get("disclosure"), "proposer_label": line.get("proposer_label"),
        "index0_kind": line.get("index0_kind"), "sigma0_ll": s0, "su": su,
        "vgain": vgain, "tgain": tgain, "O": O, "vgain_SU": vgain / su, "tgain_SU": tgain / su, "O_SU": O / su,
        "x": (V0 - T0) / su, "truncated": bool(rd.get("truncated")), "K": K, "loop_K": line.get("K"),
        "loop_truncated": bool(line.get("truncated")),
    }
    row["arm_key"] = f"{row['arm']}/{row['disclosure']}/K{row['loop_K']}/{row['proposer_label']}"
    return row, None


class Ctx:
    def __init__(self, args):
        self.args = args
        self.try_mode = bool(args.try_)
        self.inputs = Inputs()
        self.meta: dict = {}
        self.notes: dict = {}
        self.out = Path(args.out)


def matches(sel: dict, ln: dict) -> bool:
    for key in ("namespace", "arm", "disclosure", "K"):
        v = sel.get(key)
        if v is not None and ln.get(key) != v:
            return False
    for key, field in (("n", "n_val"), ("instances", "instance_id"), ("draws", "draw")):
        v = sel.get(key)
        if v is not None and ln.get(field) not in v:
            return False
    prop = sel.get("proposer") or {}
    for key, field in (("label", "proposer_label"), ("kind", "proposer_kind"), ("model", "model_requested")):
        v = prop.get(key)
        if v is not None and ln.get(field) != v:
            return False
    return True


def build_selection(ctx: Ctx, name: str, sel: dict, lines: list, runs_info: dict, excluded: set):
    """Sheet D1. Returns the entering done lines (file order) or NC; records counts in meta."""
    rec = {"runs": sel.get("runs")}
    ctx.meta.setdefault("selections", {})[name] = rec
    absent_runs = [r for r in sel["runs"] if r not in runs_info]
    if absent_runs:
        rec["status"] = "runs not read"
        rec["missing_runs"] = absent_runs
        if ctx.try_mode:
            return NC(f"inputs only on the 285H: run(s) {', '.join(absent_runs)} not read")
        raise Refused("missing-input")
    cand = [ln for ln in lines if ln.get("run_id") in sel["runs"]
            and f"{ln.get('run_id')}/{ln.get('loop_id')}" not in excluded]
    matched = [ln for ln in cand if matches(sel, ln)]
    for ln in matched:
        for f, v in (sel.get("spec_fields") or {}).items():
            if canon(ln.get(f)) != canon(v):
                raise Refused("spec-fields")
    nd = sel.get("not_done") or []
    nd_keys = {e["loop"] for e in nd}
    never_started = []
    for e in nd:
        run, _, lid = e["loop"].partition("/")
        if run in runs_info and lid in (runs_info[run].get("not_started") or []):
            never_started.append(e["loop"])
    count = len(matched) + len(never_started)
    rec.update({"matched": len(matched), "never_started_listed": len(never_started), "count": count,
                "expected_loops": sel.get("expected_loops"), "count_ok": count == sel.get("expected_loops")})
    if count != sel.get("expected_loops") and not ctx.try_mode:
        raise Refused("selection-count")
    entering, left_out, unlisted = [], [], []
    matched_keys = set()
    for ln in matched:
        key = f"{ln['run_id']}/{ln['loop_id']}"
        matched_keys.add(key)
        if ln.get("done"):
            if key in nd_keys:
                raise Refused("not-done-list")
            entering.append(ln)
        elif key in nd_keys:
            left_out.append(key)
        else:
            unlisted.append(key)
    if unlisted and not ctx.try_mode:
        raise Refused("unlisted-not-done")
    for e in nd:
        if e["loop"] not in matched_keys and e["loop"] not in never_started:
            raise Refused("not-done-list")
    rec.update({"done": len(entering), "left_out_listed": len(left_out), "unlisted_not_done": len(unlisted),
                "status": "read"})
    return entering


def rows_at(lines: list, K: int, stop_code: str | None, ctx: Ctx, n: int | None = None):
    rows = []
    reasons: dict = {}
    for ln in lines:
        if n is not None and ln.get("n_val") != n:
            continue
        r, why = make_row(ln, K)
        if r is None:
            reasons[why] = reasons.get(why, 0) + 1
            if stop_code is not None:
                raise Refused(stop_code)
            continue
        rows.append(r)
    return sort_rows(rows), reasons


def pair_rows(rows_a: list, rows_b: list):
    def keyed(rows):
        d = {}
        for r in rows:
            k = (r["namespace"], r["instance_id"], r["draw"], r["n_val"])
            if k in d:
                raise Refused("two-loops-one-cell")
            d[k] = r
        return d
    da, db = keyed(rows_a), keyed(rows_b)
    pairs = [(r, db[k]) for k, r in da.items() if k in db]
    only_a = sum(1 for k in da if k not in db)
    only_b = sum(1 for k in db if k not in da)
    return pairs, only_a, only_b


def paired_boot(pairs: list, fn, B: int, parts):
    d = np.asarray([fn(a, b) for a, b in pairs], dtype=np.float64)
    rows_a = [a for a, _ in pairs]
    ev, W, uidx = mean_boot(rows_a, d, "cell", B, parts)
    extra = {"n_pairs": len(pairs), "instances": len({a["instance_id"] for a in rows_a})}
    return ev, d, extra


# ---------------------------------------------------------------------------------------------------------------
# Mixed models (sheet D5a, D5b)
# ---------------------------------------------------------------------------------------------------------------

def _num_hessian(f, x: np.ndarray, idx: list, h: float) -> np.ndarray:
    k = len(idx)
    H = np.zeros((k, k))
    f0 = f(x)
    for a in range(k):
        ia = idx[a]
        e = np.zeros_like(x)
        e[ia] = h
        H[a, a] = (f(x + e) - 2 * f0 + f(x - e)) / (h * h)
        for b in range(a + 1, k):
            ib = idx[b]
            e2 = np.zeros_like(x)
            e2[ib] = h
            v = (f(x + e + e2) - f(x + e - e2) - f(x - e + e2) + f(x - e - e2)) / (4 * h * h)
            H[a, b] = H[b, a] = v
    return H


def _num_grad(f, x: np.ndarray, idx: list, h: float) -> np.ndarray:
    g = np.zeros(len(idx))
    for a, ia in enumerate(idx):
        e = np.zeros_like(x)
        e[ia] = h
        g[a] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def _is_pd(H: np.ndarray) -> bool:
    if H.size == 0:
        return True
    if not np.all(np.isfinite(H)):
        return False
    try:
        return bool(np.min(np.linalg.eigvalsh((H + H.T) / 2)) > 0)
    except np.linalg.LinAlgError:
        return False


def _holds(H: np.ndarray, kept: list, names: list) -> tuple[list, list, str | None]:
    """The flat holds: while not PD, hold a parameter whose whole row is below FLAT_CURV, smallest first."""
    kept = list(kept)
    pos = {k: i for i, k in enumerate(kept)}
    held = []
    sub = list(kept)
    while sub:
        Hs = H[np.ix_([pos[k] for k in sub], [pos[k] for k in sub])]
        if _is_pd(Hs):
            return sub, held, None
        cands = []
        for k in sub:
            if k not in names:
                continue
            row = H[pos[k], [pos[j] for j in sub]]
            if np.all(np.abs(row) < FLAT_CURV):
                cands.append(k)
        if not cands:
            return sub, held, "hessian not positive definite"
        k = min(cands, key=lambda c: abs(H[pos[c], pos[c]]))
        held.append(k)
        sub.remove(k)
    return sub, held, None


def lmm_reml(y, inst: list, cell: list) -> dict:
    """Intercept-only LMM y = beta + u_inst + v_cell + e by REML (sheet D5a); the draw term only when the cells are
    fewer than the rows. Returns beta, se (conditional on the variance estimates), df = instances - 1."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    inst_keys = list(dict.fromkeys(inst))
    I = len(inst_keys)
    out = {"n": n, "instances": I, "df": I - 1, "held": [], "boundary": []}
    if I < 2 or n < 3 or not np.all(np.isfinite(y)):
        out.update(status="failed", why="fewer than 2 instances or too few rows")
        return out
    ii = {k: i for i, k in enumerate(inst_keys)}
    Zu = np.zeros((n, I))
    Zu[np.arange(n), [ii[k] for k in inst]] = 1.0
    cell_keys = list(dict.fromkeys(cell))
    draw_term = len(cell_keys) < n
    mats = [Zu @ Zu.T]
    names = ["log_ratio_instance"]
    if draw_term:
        cc = {k: i for i, k in enumerate(cell_keys)}
        Zv = np.zeros((n, len(cell_keys)))
        Zv[np.arange(n), [cc[k] for k in cell]] = 1.0
        mats.append(Zv @ Zv.T)
        names.append("log_ratio_draw")
    out["draw_term"] = draw_term
    d = len(mats)
    ones = np.ones(n)
    eye = np.eye(n)

    def core(theta):
        H = eye.copy()
        for k in range(d):
            H += math.exp(theta[k]) * mats[k]
        cf = cho_factor(H, lower=True, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        Hi1 = cho_solve(cf, ones, check_finite=False)
        Hiy = cho_solve(cf, y, check_finite=False)
        s11 = float(ones @ Hi1)
        beta = float(ones @ Hiy) / s11
        r = y - beta
        rss = float(r @ cho_solve(cf, r, check_finite=False))
        return logdet, s11, beta, rss

    def f(theta):
        theta = np.asarray(theta, dtype=np.float64)
        if not np.all(np.isfinite(theta)):
            return 1e300
        try:
            logdet, s11, beta, rss = core(theta)
        except (np.linalg.LinAlgError, ValueError):
            return 1e300
        if not (rss > 0 and s11 > 0):
            return 1e300
        return 0.5 * ((n - 1) * math.log(rss / (n - 1)) + logdet + math.log(s11))

    grid = [-30.0, -20.0, -14.0, -10.0, -7.0, -5.0, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0]
    pts = sorted((f(np.array(p)), p) for p in itertools.product(grid, repeat=d))
    starts = [np.array(p, dtype=np.float64) for _, p in pts[:4]] + [np.zeros(d)]
    runs = []
    bounds = [(LMM_LOW, LMM_HIGH)] * d
    for s in starts:
        try:
            r = minimize(f, s, method="L-BFGS-B", jac="3-point", bounds=bounds,
                         options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000, "maxls": 60})
            runs.append((float(r.fun), np.clip(r.x, LMM_LOW, LMM_HIGH), bool(r.success)))
        except Exception:  # noqa: BLE001
            continue
    if runs:
        bx = min(runs, key=lambda t: t[0])[1]
        try:
            r = minimize(f, bx, method="Nelder-Mead", bounds=bounds,
                         options={"xatol": 1e-10, "fatol": 1e-13, "maxfev": 20000})
            runs.append((float(r.fun), np.clip(r.x, LMM_LOW, LMM_HIGH), bool(r.success)))
        except Exception:  # noqa: BLE001
            pass
    if not runs:
        out.update(status="failed", why="did not converge (no optimisation run finished)")
        return out
    best = min(runs, key=lambda t: t[0])
    fbest = best[0]
    conv = any(ok and fv <= fbest + 1e-9 * max(1.0, abs(fbest)) for fv, _, ok in runs)
    theta = best[1]
    out["theta"] = [float(v) for v in theta]
    out["names"] = names
    out["neg_log_reml"] = fbest
    if not conv or fbest >= 1e299:
        out.update(status="failed", why="did not converge")
        return out
    boundary = [k for k in range(d) if theta[k] <= LMM_BOUNDARY]
    kept = [k for k in range(d) if k not in boundary]
    H = _num_hessian(f, theta, kept, HESS_STEP) if kept else np.zeros((0, 0))
    sub, held, why = _holds(H, kept, list(range(d)))
    out["boundary"] = [names[k] for k in boundary]
    out["held"] = [names[k] for k in held]
    out["at_upper"] = [names[k] for k in range(d) if theta[k] >= LMM_HIGH - 1e-9]
    if why is not None:
        out.update(status="failed", why=why)
        return out
    logdet, s11, beta, rss = core(theta)
    sigma2 = rss / (n - 1)
    info = s11 / sigma2
    if not (info > 0 and math.isfinite(info)):
        out.update(status="failed", why="fixed effect information not positive definite")
        return out
    se = math.sqrt(sigma2 / s11)
    out.update(status="fitted", beta=beta, se=se, sigma2=sigma2,
               ratios={names[k]: math.exp(theta[k]) for k in range(d)})
    return out


def _gh(K: int):
    x, w = np.polynomial.hermite.hermgauss(K)
    return x, np.log(w) - 0.5 * math.log(math.pi)


class LogLink:
    """H1's log-link model (sheet D5b): O_r ~ N(mu_r, (s sigma0_r / sqrt(n_r))^2),
    ln mu_r = a_c + b (ln n_r - cbar) + u_i + w_cell, by marginal ML with Gauss-Hermite quadrature."""

    NAMES = ["a_c", "b", "log_s", "log_sd_instance", "log_sd_draw"]

    def __init__(self, rows: list):
        cells = {}
        insts = {}
        for r in rows:
            insts.setdefault(r["instance_id"], len(insts))
            cells.setdefault(cell_key(r), (insts[r["instance_id"]], len(cells)))
        # order: cells sorted by (instance index, cell first appearance); rows by cell
        cell_order = sorted(cells.items(), key=lambda kv: kv[1])
        cidx = {k: i for i, (k, _) in enumerate(cell_order)}
        ridx = sorted(range(len(rows)), key=lambda i: (cidx[cell_key(rows[i])], i))
        rr = [rows[i] for i in ridx]
        self.O = np.asarray([r["O"] for r in rr], dtype=np.float64)
        n = np.asarray([r["n_val"] for r in rr], dtype=np.float64)
        s0 = np.asarray([r["sigma0_ll"] for r in rr], dtype=np.float64)
        x = np.log(n)
        self.cbar = float(np.mean(np.log(np.asarray([r["n_val"] for r in rows], dtype=np.float64))))
        self.xc = x - self.cbar
        self.sdu = s0 / np.sqrt(n)
        rc = np.asarray([cidx[cell_key(r)] for r in rr])
        self.cell_starts = np.flatnonzero(np.r_[True, rc[1:] != rc[:-1]])
        ci = np.asarray([cells[k][0] for k, _ in cell_order])
        self.inst_starts = np.flatnonzero(np.r_[True, ci[1:] != ci[:-1]])
        self.n_inst = len(insts)
        self.rows = rows
        self.lconst0 = -0.5 * math.log(2 * math.pi) - np.log(self.sdu)

    def nll(self, p, K: int) -> float:
        """-ln L. Within a cell the rows' log densities at a shared random effect t = u + w sum to
        C - A/2 + B e^t - D e^(2t)/2 (A, B, D, C sums over the cell's rows), so the double quadrature runs over
        (u node, w node, cell) without a row axis; the likelihood is the same."""
        p = np.asarray(p, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            return 1e300
        a, b, ls = p[0], p[1], p[2]
        lu = min(max(p[3], LL_SD_LOW), LL_SD_HIGH)
        lw = min(max(p[4], LL_SD_LOW), LL_SD_HIGH)
        if ls > 50 or ls < -50:
            return 1e300
        xg, lwg = _gh(K)
        u = math.sqrt(2.0) * math.exp(lu) * xg
        w = math.sqrt(2.0) * math.exp(lw) * xg
        with np.errstate(over="ignore", invalid="ignore"):
            eta = a + b * self.xc
            inv = 1.0 / (math.exp(2 * ls) * self.sdu * self.sdu)
            e = np.exp(eta)
            A = np.add.reduceat(self.O * self.O * inv, self.cell_starts)
            Bc = np.add.reduceat(self.O * e * inv, self.cell_starts)
            D = np.add.reduceat(e * e * inv, self.cell_starts)
            Cc = np.add.reduceat(self.lconst0 - ls, self.cell_starts)
            nc = len(self.cell_starts)
            lF = np.empty((K, nc))
            step = max(1, int(4_000_000 // max(1, K * nc)))
            for k0 in range(0, K, step):
                kk = slice(k0, min(K, k0 + step))
                t = np.clip(u[kk, None] + w[None, :], -300.0, 300.0)
                Et = np.exp(t)[:, :, None]
                g = (Cc - 0.5 * A)[None, None, :] + Bc[None, None, :] * Et - 0.5 * D[None, None, :] * Et * Et
                g = g + lwg[None, :, None]
                mx = np.max(g, axis=1)
                lF[kk] = mx + np.log(np.sum(np.exp(g - mx[:, None, :]), axis=1))
            lI = np.add.reduceat(lF, self.inst_starts, axis=1) + lwg[:, None]
            mi = np.max(lI, axis=0)
            lL = mi + np.log(np.sum(np.exp(lI - mi[None, :]), axis=0))
        v = -float(np.sum(lL))
        return v if math.isfinite(v) else 1e300


def loglink_fit(rows: list) -> dict:
    """Sheet D5b with the stated starts, holds, convergence rule and quadrature check."""
    from scipy.optimize import minimize
    model = LogLink(rows)
    out = {"instances": model.n_inst, "df": model.n_inst - 1, "held": [], "boundary": [], "cbar": model.cbar}
    if model.n_inst < 2:
        out.update(status="failed", why="fewer than 2 instances")
        return out
    by_n = {}
    for r in rows:
        by_n.setdefault(r["n_val"], []).append(r["O"])
    ns = sorted(by_n)
    M = {n: float(np.mean(by_n[n])) for n in ns}
    starts = []
    if all(M[n] > 0 for n in ns) and len(ns) >= 2:
        xs = np.log(np.asarray(ns, dtype=np.float64)) - model.cbar
        ys = np.log(np.asarray([M[n] for n in ns]))
        xm = xs.mean()
        b0 = float(np.sum((xs - xm) * (ys - ys.mean())) / np.sum((xs - xm) ** 2))
        a0 = float(ys.mean() - b0 * xm)
        mu = np.exp(a0 + b0 * model.xc)
        res = (model.O - mu) / model.sdu
        s0 = float(np.std(res, ddof=1)) if len(res) > 1 else 1.0
        ls0 = math.log(s0) if s0 > 0 else 0.0
        for lsd in (math.log(0.3), math.log(0.05)):
            starts.append(np.array([a0, b0, ls0, lsd, lsd]))
    if 200 in M and M[200] > 0:
        a_fixed = math.log(M[200]) + 0.5 * math.log(200)
        starts.append(np.array([a_fixed - 0.5 * model.cbar, -0.5, 0.0, math.log(0.3), math.log(0.1)]))
    if not starts:
        out.update(status="failed", why="no start (a per-n mean of O at or below 0)")
        return out
    bounds = [(None, None), (None, None), (None, None), (LL_SD_LOW, LL_SD_HIGH), (LL_SD_LOW, LL_SD_HIGH)]
    attempts = []
    chosen = None
    def finish(f, p):
        free = [k for k in range(5) if not (k >= 3 and p[k] <= LL_SD_BOUNDARY)]
        g = _num_grad(f, p, free, GRAD_STEP)
        gmax = float(np.max(np.abs(g))) if len(g) else 0.0
        return {"p": p, "nll": f(p), "gmax": gmax, "converged": gmax < GRAD_TOL}

    def nelder_newton(f, s):
        try:
            r = minimize(f, s, method="Nelder-Mead", bounds=bounds,
                         options={"xatol": 1e-8, "fatol": 1e-10, "maxfev": 20000, "adaptive": True})
            p = np.asarray(r.x, dtype=np.float64)
        except Exception:  # noqa: BLE001
            return None
        return finish(f, _newton_polish(f, p))

    for K in (40, 80, 160, 320):
        f = (lambda p, K=K: model.nll(p, K))
        cands = []
        if chosen is None:
            for s in starts:
                c = nelder_newton(f, s)
                if c is not None:
                    cands.append(c)
        else:
            # a finer quadrature moves the optimum little: Newton from the coarser optimum, else Nelder-Mead too
            c = finish(f, _newton_polish(f, chosen["p"]))
            if not c["converged"]:
                c2 = nelder_newton(f, chosen["p"])
                if c2 is not None:
                    c = c2
            cands.append(c)
        conv = [c for c in cands if c["converged"] and c["nll"] < 1e299]
        attempts.append({"K": K, "starts": len(cands), "converged": len(conv)})
        if not conv:
            continue
        chosen = min(conv, key=lambda c: c["nll"])
        qc = abs(2 * (model.nll(chosen["p"], 2 * K) - chosen["nll"]))
        attempts[-1]["quadrature_change"] = qc
        if qc <= QC_TOL:
            chosen["K"] = K
            break
        chosen["K"] = None
    out["attempts"] = attempts
    if chosen is None:
        out.update(status="failed", why="did not converge")
        return out
    if chosen.get("K") is None:
        out.update(status="failed", why="quadrature check above tolerance at the largest node count")
        return out
    K = chosen["K"]
    f = (lambda p: model.nll(p, K))
    p = chosen["p"]
    boundary = [k for k in (3, 4) if p[k] <= LL_SD_BOUNDARY]
    kept = [k for k in range(5) if k not in boundary]
    H = _num_hessian(f, p, kept, HESS_STEP)
    sub, held, why = _holds(H, kept, [3, 4])
    out.update(boundary=[LogLink.NAMES[k] for k in boundary], held=[LogLink.NAMES[k] for k in held],
               params={LogLink.NAMES[k]: float(p[k]) for k in range(5)}, neg2loglik=2 * chosen["nll"],
               nodes=K, grad_max=chosen["gmax"])
    if why is not None:
        out.update(status="failed", why=why)
        return out
    pos = {k: i for i, k in enumerate(kept)}
    Hs = H[np.ix_([pos[k] for k in sub], [pos[k] for k in sub])]
    try:
        cov = np.linalg.inv(Hs)
    except np.linalg.LinAlgError:
        out.update(status="failed", why="hessian not invertible")
        return out
    bi = sub.index(1)
    var_b = float(cov[bi, bi])
    if not (var_b > 0):
        out.update(status="failed", why="hessian not positive definite")
        return out
    out.update(status="fitted", beta=float(p[1]), se=math.sqrt(var_b))
    return out


def _newton_polish(f, p: np.ndarray, iters: int = 25) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).copy()
    fp = f(p)
    for _ in range(iters):
        free = [k for k in range(len(p)) if not (k >= 3 and p[k] <= LL_SD_BOUNDARY)]
        g = _num_grad(f, p, free, GRAD_STEP)
        if len(g) == 0 or float(np.max(np.abs(g))) < 1e-7:
            break
        H = _num_hessian(f, p, free, HESS_STEP)
        try:
            step = -np.linalg.solve(H, g) if _is_pd(H) else -g / max(1.0, float(np.max(np.abs(g))))
        except np.linalg.LinAlgError:
            step = -g / max(1.0, float(np.max(np.abs(g))))
        t = 1.0
        moved = False
        while t > 1e-6:
            q = p.copy()
            q[free] = p[free] + t * step
            q[3] = min(max(q[3], LL_SD_LOW), LL_SD_HIGH)
            q[4] = min(max(q[4], LL_SD_LOW), LL_SD_HIGH)
            fq = f(q)
            if fq < fp:
                p, fp = q, fq
                moved = True
                break
            t /= 2
        if not moved:
            break
    return p


def wald_from_fit(fit: dict, orient: float = 1.0, multiplicity: int = 1, condition_point=None) -> Ev:
    if fit.get("status") != "fitted":
        return NoEv(fit.get("why") or "mixed fit failed", failed=True)
    return Wald(orient * fit["beta"], fit["se"], fit["df"], multiplicity=multiplicity,
                condition_point=condition_point)


def fit_note(fit: dict, orient: float = 1.0) -> str:
    if fit.get("status") != "fitted":
        return f"status {fit.get('status')}: {fit.get('why')}; held {fit.get('held')}; boundary {fit.get('boundary')}"
    return (f"beta (as oriented) {orient * fit['beta']!r}; se {fit['se']!r}; df {fit['df']}; held "
            f"{fit.get('held')}; boundary {fit.get('boundary')}")


# ---------------------------------------------------------------------------------------------------------------
# The evaluator's quantities, rebuilt from the edit table (sheet D8)
# ---------------------------------------------------------------------------------------------------------------

def safe_stratum(s: str) -> str:
    return s.replace(">=", "_ge_").replace(">", "_gt_").replace("<", "_lt_")


def edit_set_sha(keys) -> str:
    lines = sorted(f"{lid}\t{int(a)}" for lid, a in keys)
    return sha256_bytes("".join(x + "\n" for x in lines).encode("utf-8"))


class Table:
    def __init__(self, ctx: Ctx, name: str, folder: Path, seed_ns: str, B: int):
        self.name = name
        self.folder = folder
        self.seed_ns = seed_ns
        self.B = B
        self.ctx = ctx
        inp = ctx.inputs
        tjb = inp.read(folder / "table.json")
        self.tj = json.loads(tjb.decode("utf-8"))
        eb = inp.read(folder / "edits.jsonl")
        self.edits_sha = sha256_bytes(eb)
        rows = parse_jsonl(eb, f"{name}/edits.jsonl")
        lb = inp.read(folder / "loops.jsonl")
        self.loops_sha = sha256_bytes(lb)
        self.loops = parse_jsonl(lb, f"{name}/loops.jsonl")
        self.absent = set((self.tj.get("not_computed") or {}).keys())
        self.gates = [g for g in (self.tj.get("gates") or []) if g not in self.absent]
        gset = set(self.gates)
        cells = sorted({(lp["instance_id"], lp["namespace"], int(lp["draw"])) for lp in self.loops},
                       key=lambda c: (str(c[0]), str(c[1]), c[2]))
        self.cells = cells
        cidx = {c: i for i, c in enumerate(cells)}
        self.loop_cell = {}
        for lp in self.loops:
            self.loop_cell[lp["loop_id"]] = cidx[(lp["instance_id"], lp["namespace"], int(lp["draw"]))]
        self.loop_ids = [r["loop_id"] for r in rows]
        self.a = np.asarray([int(r["a"]) for r in rows], dtype=np.int64)
        self.inst = [r["instance_id"] for r in rows]
        self.draw = [int(r["draw"]) for r in rows]
        self.n = np.asarray([int(r["n"]) for r in rows], dtype=np.int64)
        self.resolved = np.asarray([bool(r.get("resolved")) for r in rows], dtype=bool)
        self.y = np.asarray([1.0 if r.get("label") is True else 0.0 for r in rows], dtype=np.float64)
        cell_of = []
        for r in rows:
            c = (r["instance_id"], r["namespace"], int(r["draw"]))
            if c not in cidx:
                raise Refused("edit-cell-not-in-loops")
            cell_of.append(cidx[c])
        self.cell = np.asarray(cell_of, dtype=np.int64)
        self.scores: dict[str, np.ndarray] = {}
        self.has: dict[str, np.ndarray] = {}
        self.acc: dict[str, np.ndarray] = {}
        N = len(rows)
        for g in self.gates:
            s = np.full(N, np.nan)
            h = np.zeros(N, dtype=bool)
            ac = np.zeros(N, dtype=np.float64)
            for i, r in enumerate(rows):
                sc = r.get("scores") or {}
                if g in sc:
                    h[i] = True
                    v = sc[g]
                    s[i] = -np.inf if v is None else float(v)
                    ac[i] = 1.0 if (r.get("accepts") or {}).get(g) is True else 0.0
            self.scores[g], self.has[g], self.acc[g] = s, h, ac
        del rows
        present = sorted(set(self.n.tolist()))
        self.strata: dict[str, np.ndarray] = {}
        for nv in present:
            self.strata[f"n={nv}"] = self.n == nv
        if sum(1 for nv in present if nv >= 2000) >= 2:
            self.strata["n>=2000"] = self.n >= 2000
        self.strata["pooled"] = np.ones(N, dtype=bool)
        self._W = None
        self.n_edits = N
        _ = gset

    @property
    def seed_parts(self):
        return ("bootstrap", self.seed_ns, "joint")

    def W(self) -> np.ndarray:
        if self._W is None:
            self._W = two_stage([c[0] for c in self.cells], self.B, self.seed_parts)
        return self._W

    def carries(self, stratum: str, gate: str) -> bool:
        return stratum in self.strata and gate in self.has and REF in self.has

    def gate_idx(self, stratum: str, gate: str) -> np.ndarray:
        if stratum not in self.strata:
            missing(f"stratum {stratum} not in table {self.name}", "stratum-absent")
        if gate not in self.has or REF not in self.has:
            missing(f"gate {gate} absent from table {self.name} (records-only, or its results only on the 285H)",
                    "gate-absent")
        m = self.strata[stratum] & self.resolved & self.has[gate] & self.has[REF]
        return np.flatnonzero(m)

    def pair_idx(self, stratum: str, g1: str, g2: str) -> np.ndarray:
        if stratum not in self.strata:
            missing(f"stratum {stratum} not in table {self.name}", "stratum-absent")
        for g in (g1, g2, REF):
            if g not in self.has:
                missing(f"gate {g} absent from table {self.name} (records-only, or its results only on the 285H)",
                        "gate-absent")
        m = self.strata[stratum] & self.resolved & self.has[g1] & self.has[g2] & self.has[REF]
        return np.flatnonzero(m)

    def resolved_count(self, stratum: str) -> int:
        return int(np.sum(self.strata[stratum] & self.resolved))

    def edit_set(self, stratum: str, gate: str) -> str:
        return "all" if len(self.gate_idx(stratum, gate)) == self.resolved_count(stratum) else "subset"

    def set_info(self, idx: np.ndarray) -> dict:
        keys = [(self.loop_ids[i], int(self.a[i])) for i in idx]
        return {"n_edits": int(len(idx)), "n_loops": len({k[0] for k in keys}), "edit_set_sha256": edit_set_sha(keys)}


def _desc_prep(score: np.ndarray, cell: np.ndarray, neg: np.ndarray):
    order = np.argsort(-score, kind="stable")
    s = score[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if len(s) else np.zeros(0, dtype=np.int64)
    return cell[order], neg[order], ends


def _asc_prep(score: np.ndarray, cell: np.ndarray, pos: np.ndarray):
    order = np.argsort(score, kind="stable")
    s = score[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if len(s) else np.zeros(0, dtype=np.int64)
    return cell[order], pos[order], ends


def matched_fpr_chunk(Wc: np.ndarray, prep, m: np.ndarray) -> np.ndarray:
    """Sheet D8.5 'Matched' for a block of replicates (rows of Wc are cell multiplicities)."""
    cells, neg, ends = prep
    c = Wc.shape[0]
    if len(ends) == 0:
        return np.full(c, np.nan)
    w = Wc[:, cells]
    C = np.cumsum(w, axis=1)[:, ends]
    Fc = np.cumsum(w * neg, axis=1)[:, ends]
    Wk = np.diff(C, axis=1, prepend=0.0)
    Fk = np.diff(Fc, axis=1, prepend=0.0)
    Clast = C[:, -1]
    M = np.minimum(m, Clast)
    tol = 1e-9 * np.maximum(1.0, Clast)
    j = np.argmax(C >= (M - tol)[:, None], axis=1)
    r = np.arange(c)
    Wj, Cj, Fj, Fcj = Wk[r, j], C[r, j], Fk[r, j], Fc[r, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(Wj > 0, np.clip((M - (Cj - Wj)) / np.where(Wj > 0, Wj, 1.0), 0.0, 1.0), 0.0)
        fp = np.where(M <= tol, 0.0, (Fcj - Fj) + f * Fj)
        return np.where(M > 0, fp / np.where(M > 0, M, 1.0), np.nan)


def auc_chunk(Wc: np.ndarray, prep) -> np.ndarray:
    cells, pos, ends = prep
    c = Wc.shape[0]
    if len(ends) == 0:
        return np.full(c, np.nan)
    w = Wc[:, cells]
    cp = np.cumsum(w * pos, axis=1)[:, ends]
    cn = np.cumsum(w * (1.0 - pos), axis=1)[:, ends]
    P = np.diff(cp, axis=1, prepend=0.0)
    N = np.diff(cn, axis=1, prepend=0.0)
    below = cn - N
    num = np.sum(P * (below + N / 2), axis=1)
    den = cp[:, -1] * cn[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def cellsum(idx_cells: np.ndarray, vals: np.ndarray, ncell: int) -> np.ndarray:
    return np.bincount(idx_cells, weights=vals, minlength=ncell).astype(np.float64)


class Evaluator:
    """Builds, caches and exports the rebuilt evaluator arrays of one table (sheet D8, section 8)."""

    METRICS = ("matched_fpr", "matched_fpr_ref", "matched_dfpr", "native_fpr", "native_rate")

    def __init__(self, table: Table, cache_root: Path):
        self.t = table
        self.cache = cache_root / table.name
        self.arrays: dict[str, np.ndarray] = {}
        self.points: dict = {}
        self.index: dict = {}
        self._check_manifest()

    def _check_manifest(self):
        man = {"edits_sha256": self.t.edits_sha, "loops_sha256": self.t.loops_sha, "B": self.t.B,
               "seed_string": seed_string(self.t.seed_parts), "absent": sorted(self.t.absent)}
        mp = self.cache / "manifest.json"
        if mp.is_file():
            old = json.loads(mp.read_text(encoding="utf-8"))
            if old != jsonable(man):
                raise Refused("cache-mismatch")
        else:
            write_json(mp, man)

    def _chunks(self, E: int):
        B = self.t.B
        step = max(16, min(1000, int(4_000_000 // max(1, E))))
        W = self.t.W()
        for b0 in range(0, B, step):
            yield b0, W[b0:b0 + step]

    def _cpath(self, stratum, gate, metric):
        return self.cache / safe_stratum(stratum) / gate / f"{metric}.npy"

    def gate_metrics(self, stratum: str, gate: str) -> dict:
        """Point and B replicates of every D8.5 metric for one gate in one stratum (cached)."""
        key = f"{stratum}/{gate}"
        if key in self.points:
            return self.points[key]
        t = self.t
        idx = t.gate_idx(stratum, gate)
        cell = t.cell[idx]
        y = t.y[idx]
        neg = 1.0 - y
        sg, sr = t.scores[gate][idx], t.scores[REF][idx]
        ag, ar = t.acc[gate][idx], t.acc[REF][idx]
        nc = len(t.cells)
        prep_g = _desc_prep(sg, cell, neg)
        prep_r = _desc_prep(sr, cell, neg)
        refacc = cellsum(cell, ar, nc)
        cnt = cellsum(cell, np.ones(len(idx)), nc)
        nat = cellsum(cell, ag, nc)
        natf = cellsum(cell, ag * neg, nc)

        def block(Wc):
            m = Wc @ refacc
            mg = matched_fpr_chunk(Wc, prep_g, m)
            mr = matched_fpr_chunk(Wc, prep_r, m)
            tot = Wc @ cnt
            na = Wc @ nat
            nf = Wc @ natf
            with np.errstate(invalid="ignore", divide="ignore"):
                rate = np.where(tot > 0, na / np.where(tot > 0, tot, 1.0), np.nan)
                fpr = np.where(na > 0, nf / np.where(na > 0, na, 1.0), np.nan)
            return {"matched_fpr": mg, "matched_fpr_ref": mr, "matched_dfpr": mg - mr, "native_fpr": fpr,
                    "native_rate": rate}

        pt = block(np.ones((1, nc)))
        point = {k: fnum(v[0]) for k, v in pt.items()}
        paths = {k: self._cpath(stratum, gate, k) for k in self.METRICS}
        if all(p.is_file() for p in paths.values()):
            reps = {k: np.load(p) for k, p in paths.items()}
        else:
            parts = {k: [] for k in self.METRICS}
            for _, Wc in self._chunks(len(idx)):
                bl = block(Wc)
                for k in self.METRICS:
                    parts[k].append(bl[k])
            reps = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()}
            for k, p in paths.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, reps[k])
        for k in ("matched_dfpr", "native_fpr", "native_rate"):
            self.arrays[f"{stratum}/{gate}/{k}"] = reps[k]
        info = t.set_info(idx)
        info["edit_set"] = "all" if len(idx) == t.resolved_count(stratum) else "subset"
        res = {"point": point, "reps": reps, "info": info, "idx": idx}
        self.points[key] = res
        self.index.setdefault(stratum, {}).setdefault("gates", {})[gate] = {**info, "points": point}
        return res

    def pair_auc(self, stratum: str) -> dict:
        key = f"{stratum}/{PAIR_NAME}"
        if key in self.points:
            return self.points[key]
        t = self.t
        idx = t.pair_idx(stratum, *OCCAM_PAIR)
        cell, y = t.cell[idx], t.y[idx]
        nc = len(t.cells)
        preps = {g: _asc_prep(t.scores[g][idx], cell, y) for g in OCCAM_PAIR}
        pts = {g: fnum(auc_chunk(np.ones((1, nc)), preps[g])[0]) for g in OCCAM_PAIR}
        reps = {}
        for g in OCCAM_PAIR:
            p = self.cache / safe_stratum(stratum) / PAIR_NAME / g / "auc.npy"
            if p.is_file():
                reps[g] = np.load(p)
            else:
                reps[g] = np.concatenate([auc_chunk(Wc, preps[g]) for _, Wc in self._chunks(len(idx))]) \
                    if t.B > 0 else np.zeros(0)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, reps[g])
            self.arrays[f"{stratum}/{PAIR_NAME}/{g}/auc"] = reps[g]
        diff = reps[OCCAM_PAIR[0]] - reps[OCCAM_PAIR[1]]
        dpt = None if (pts[OCCAM_PAIR[0]] is None or pts[OCCAM_PAIR[1]] is None) else \
            pts[OCCAM_PAIR[0]] - pts[OCCAM_PAIR[1]]
        info = t.set_info(idx)
        res = {"points": pts, "diff_point": dpt, "diff_reps": diff, "info": info}
        self.points[key] = res
        self.index.setdefault(stratum, {}).setdefault("pairs", {})[PAIR_NAME] = {**info, "points": pts}
        return res

    def describe_all(self):
        """n_edits, n_loops, edit_set and edit_set_sha256 of every gate in every stratum, for the index."""
        t = self.t
        for s in t.strata:
            for g in t.gates:
                if g in self.index.get(s, {}).get("gates", {}):
                    continue
                idx = t.gate_idx(s, g)
                info = t.set_info(idx)
                info["edit_set"] = "all" if len(idx) == t.resolved_count(s) else "subset"
                self.index.setdefault(s, {}).setdefault("gates", {})[g] = info

    def export(self, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{self.t.name}.npz"
        np.savez(p, **{k: np.asarray(v, dtype=np.float64) for k, v in sorted(self.arrays.items())})
        with open(p, "rb") as f:
            h = sha256_bytes(f.read())
        return {"path": rel(p), "sha256": h}

    def index_json(self) -> dict:
        return {"seed_string": seed_string(self.t.seed_parts), "B": self.t.B,
                "cells": [list(c) for c in self.t.cells], "strata": self.index,
                "edits_sha256": self.t.edits_sha, "loops_sha256": self.t.loops_sha}


def matched_weights(score: np.ndarray, m: float) -> np.ndarray:
    """Sheet D8.8: per-edit matched weights at unit weights."""
    E = len(score)
    if m <= 0 or E == 0:
        return np.zeros(E)
    s = np.sort(score)[::-1]
    pos = int(math.ceil(m - 1e-9))
    c = s[pos - 1]
    above = score > c
    eq = score == c
    w = np.zeros(E)
    w[above] = 1.0
    w[eq] = (m - above.sum()) / eq.sum()
    return w


# ---------------------------------------------------------------------------------------------------------------
# Online counts (sheet D16, members 12-17)
# ---------------------------------------------------------------------------------------------------------------

def online_counts(ctx: Ctx, run: str, loop: str) -> dict:
    p = Path(ctx.args.raw_root) / run / "loops" / loop / "proposals.jsonl"
    if not p.is_file():
        missing(f"inputs only on the 285H: proposals of run {run} not present", "missing-input")
    recs = parse_jsonl(ctx.inputs.read(p, proposals=True), f"{run}/{loop}/proposals.jsonl")
    try:
        recs = sorted(recs, key=lambda r: int(r["a"]))
    except (KeyError, TypeError, ValueError):
        raise Refused("proposals")
    if not recs or int(recs[0]["a"]) != 0:
        raise Refused("proposals")
    ks = [r.get("k") for r in recs]
    if any(k is None for k in ks):
        raise Refused("proposals")
    last_k = int(ks[-1])
    made = [r for r in recs if int(r["k"]) <= 100] if 100 <= last_k else recs
    acc = [r for r in made if int(r["a"]) > 0 and r.get("status") == "valid" and r.get("accepted") is True]
    res = [r for r in acc if r.get("label_status") == "resolved" and isinstance(r.get("label"), bool)]
    nf = sum(1 for r in res if r["label"] is False)
    return {"n_accepted": len(acc), "n_resolved": len(res), "n_false": nf,
            "fpr": (nf / len(res)) if res else None}


def online_member(ctx: Ctx, gated_rows: list, greedy_rows: list, ns_tag: str, label: str, B: int):
    da, db = {}, {}
    for rows, d in ((gated_rows, da), (greedy_rows, db)):
        for r in rows:
            k = (r["namespace"], r["instance_id"], r["draw"], r["n_val"])
            if k in d:
                raise Refused("two-loops-one-cell")
            d[k] = r
    shared = sorted([k for k in da if k in db], key=lambda k: (str(k[1]), str(k[0]), k[2]))
    only_a = sum(1 for k in da if k not in db)
    only_b = sum(1 for k in db if k not in da)
    use = np.zeros(len(shared))
    dval = np.zeros(len(shared))
    for i, k in enumerate(shared):
        ca = online_counts(ctx, da[k]["run_id"], da[k]["loop_id"])
        cb = online_counts(ctx, db[k]["run_id"], db[k]["loop_id"])
        if ca["fpr"] is not None and cb["fpr"] is not None:
            use[i] = 1.0
            dval[i] = ca["fpr"] - cb["fpr"]
    labels = [k[1] for k in shared]
    W = two_stage(labels, B, ("inference", "online-fpr", ns_tag, label))
    num = W @ (use * dval)
    den = W @ use
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    point = float(np.mean(dval[use > 0])) if use.sum() > 0 else None
    point = r12(point) if point is not None else None
    reps = r12(reps)
    ev = Boot(point, reps, "against")
    extra = {"shared_cells": len(shared), "usable_cells": int(use.sum()),
             "instances": len({k[1] for k in shared}), "only_a": only_a, "only_b": only_b}
    return ev, extra


# ---------------------------------------------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------------------------------------------

def check_pins(ctx: Ctx, paths: dict):
    """Section 3.6: the committed files are checked in every run, the try included."""
    out = []
    for key, path in paths.items():
        expected = PINS[key]
        p = Path(path)
        if not p.is_absolute():
            p = REPO / p
        if not p.is_file():
            out.append({"file": key, "path": rel(p), "expected": expected, "found": None, "match": False})
            ctx.meta["pins"] = out
            raise Refused("missing-input")
        b = ctx.inputs.read(p)
        h = sha256_bytes(b)
        out.append({"file": key, "path": rel(p), "expected": expected, "found": h, "match": h == expected})
        if h != expected:
            ctx.meta["pins"] = out
            raise Refused("pin-mismatch")
    ctx.meta["pins"] = out


def load_top2_order(ctx: Ctx, path: Path) -> list:
    """Only order[*].gate and order[*].rank are read (sheet 3.5); nothing is printed from this file."""
    obj = json.loads((REPO / path if not Path(path).is_absolute() else Path(path)).read_text(encoding="utf-8"))
    out = []
    for row in obj.get("order") or []:
        out.append({"gate": row.get("gate"), "rank": row.get("rank")})
    return out


def run(ctx: Ctx) -> int:
    args = ctx.args
    out = ctx.out
    try_mode = ctx.try_mode
    _STATE["try"] = try_mode
    ctx.meta["h4_routes_agree"] = None
    ctx.meta["h4_gate_from_own_order_equal"] = None
    Bp, Bm = int(args.B_primary), int(args.B_members)
    if not try_mode and (Bp != B_PRIMARY or Bm != B_MEMBERS):
        raise Refused("b-values")
    if Bp < 1 or Bm < 1:
        raise Refused("b-values")
    ctx.meta["B"] = {"primary": Bp, "members": Bm}
    loops_out = Path(args.loops_out) if args.loops_out else out.parent / "loops"
    edits_out = Path(args.edits_out) if args.edits_out else out.parent / "edits"
    ctx.meta["roots"] = {"loops_out": rel(loops_out), "edits_out": rel(edits_out), "raw_root": rel(Path(args.raw_root))}

    # ---- pins (section 3.6) -----------------------------------------------------------------------------------
    check_pins(ctx, {
        "results/g3-runlist/g3-runlist-20261127/runlist.json": args.runlist,
        "results/g3-runlist/g3-real-eval-20261127/real_eval.json": args.real_eval,
        "results/gates-top2/m2-top2/top2.json": args.top2,
        "harness/configs/m2-f1-grid.json": "harness/configs/m2-f1-grid.json",
        "harness/configs/m3-real-greedy.json": "harness/configs/m3-real-greedy.json",
    })
    runlist = json.loads((REPO / args.runlist if not Path(args.runlist).is_absolute() else Path(args.runlist))
                         .read_text(encoding="utf-8"))
    real_eval = json.loads((REPO / args.real_eval if not Path(args.real_eval).is_absolute()
                            else Path(args.real_eval)).read_text(encoding="utf-8"))
    top2 = load_top2_order(ctx, Path(args.top2))
    excluded = set(runlist.get("excluded") or [])
    not_complete = set(real_eval.get("not_complete") or [])
    print("pins checked: 5")

    # ---- edit tables (sheet 3.3, D8) --------------------------------------------------------------------------
    tables: dict = {}
    cross = []
    for tname, seed_ns, copies_key in (("scm", "scm", "b6"), ("real", "real", "real")):
        folder = edits_out / tname
        if not (folder / "edits.jsonl").is_file():
            if try_mode:
                tables[tname] = NC(f"edit table {tname} not built here")
                continue
            raise Refused("missing-input")
        tb = Table(ctx, tname, folder, seed_ns, Bp)
        tables[tname] = tb
        stored = {s.get("run"): s for s in (tb.tj.get("settings") or {}).get("stored_files") or []}
        copies = (runlist["b6"]["copies"] if copies_key == "b6" else real_eval["copies"])
        for k, v in copies.items():
            if not k.endswith("/results.jsonl"):
                continue
            run_name = k.split("/")[0]
            found = (stored.get(run_name) or {}).get("sha256")
            ok = found == v
            cross.append({"table": tname, "copy": k, "expected": v, "found": found, "match": ok})
            if not ok and not try_mode:
                ctx.meta["cross_links"] = cross
                raise Refused("copies-mismatch")
        extra_runs = [r for r in stored if f"{r}/results.jsonl" not in copies]
        if extra_runs and not try_mode:
            ctx.meta["cross_links"] = cross
            raise Refused("copies-mismatch")
        if tname == "scm":
            ok = tb.tj.get("loop_states_sha256") == runlist["b6"]["loop_list_sha256"]
            cross.append({"table": "scm", "copy": "loop_states_sha256", "expected": runlist["b6"]["loop_list_sha256"],
                          "found": tb.tj.get("loop_states_sha256"), "match": ok})
            if not ok and not try_mode:
                ctx.meta["cross_links"] = cross
                raise Refused("loop-states-mismatch")
        if tb.tj.get("not_computed") and not try_mode:
            gates_nc = [g for g in tb.tj["not_computed"] if g in set(tb.tj.get("gates") or [])]
            if gates_nc:
                raise Refused("records-only-table")
        print(f"edit table {tname}: rows {tb.n_edits}, loops {len(tb.loops)}, cells {len(tb.cells)}; "
              f"edits.jsonl sha256 {tb.edits_sha}")
    ctx.meta["cross_links"] = cross

    # ---- the evaluator's arrays (sheet D8.7) -------------------------------------------------------------------
    cache_root = out / "cache"
    evals: dict = {}
    for tname, tb in tables.items():
        if isinstance(tb, NC):
            evals[tname] = tb
            continue
        evals[tname] = Evaluator(tb, cache_root)
    h4_gate, h4_gate_why = choose_h4_gate(ctx, tables, top2, not_complete)
    build_exports(ctx, evals, h4_gate)
    ctx.meta["exports"] = {}
    for tname, ev in evals.items():
        if isinstance(ev, NC):
            continue
        ev.describe_all()
        info = ev.export(out / "exports")
        ctx.meta["exports"][tname] = info
        print(f"export {tname}: arrays {len(ev.arrays)}; {info['path']} sha256 {info['sha256']}")
    idx_obj = {t: e.index_json() for t, e in evals.items() if not isinstance(e, NC)}
    h = write_json(out / "exports" / "index.json", idx_obj)
    ctx.meta["exports"]["index.json"] = {"path": rel(out / "exports" / "index.json"), "sha256": h}
    print(f"export index: {rel(out / 'exports' / 'index.json')} sha256 {h}")
    if args.stage == "exports":
        ctx.meta["stage"] = "exports"
        return 0

    # ---- loop lines and selections (sheet D1, D2) --------------------------------------------------------------
    lb = ctx.inputs.read(loops_out / "loops.jsonl")
    lines = parse_jsonl(lb, "loops.jsonl")
    rb = ctx.inputs.read(loops_out / "runs.jsonl")
    runs_info = {r["run_id"]: r for r in parse_jsonl(rb, "runs.jsonl")}
    print(f"loop lines: {len(lines)} lines, {len(runs_info)} runs; loops.jsonl sha256 {sha256_bytes(lb)}")
    sels = {}
    for name in SELECTIONS:
        sel = (runlist.get("selections") or {}).get(name)
        if sel is None:
            raise Refused("runlist-selection")
        sels[name] = build_selection(ctx, name, sel, lines, runs_info, excluded)
        s = sels[name]
        print(f"selection {name}: " + (f"{len(s)} done loops" if not isinstance(s, NC) else "not read here"))

    R = compute_all(ctx, sels, tables, evals, h4_gate, h4_gate_why, not_complete, lines, runs_info, excluded)
    write_outputs(ctx, R)
    if args.try_counts:
        write_try_counts(ctx, lines)
    return 0


def choose_h4_gate(ctx: Ctx, tables: dict, top2: list, not_complete: set):
    """Sheet D15: among top2's ranked rows whose gate is one of tau's gates (D14), the lowest rank."""
    try:
        tau_ok = tau_gate_status(tables, not_complete)
    except NotComputed as e:
        return None, e.reason
    ranked = [r for r in top2 if r.get("rank") is not None and r.get("gate") in tau_ok["gates"]]
    if not ranked:
        return None, "no ranked tau gate (not testable)"
    best = min(ranked, key=lambda r: r["rank"])
    return best["gate"], None


def tau_gate_status(tables: dict, not_complete: set) -> dict:
    """Which of tau's six gates have edit_set 'all' in every stratum of both tables (sheet D14)."""
    for t in ("scm", "real"):
        if isinstance(tables.get(t), NC):
            raise NotComputed(tables[t].reason)
    gates, left_out = [], {}
    for g in TAU_GATES:
        ok = True
        for t in ("scm", "real"):
            tb = tables[t]
            for s in tb.strata:
                if g not in tb.has:
                    if g in not_complete:
                        ok = False
                        left_out[g] = "not complete (real_eval.json)"
                        break
                    missing(f"gate {g} absent from table {t} (records-only, or its results only on the 285H)",
                            "gate-absent")
                if len(tb.gate_idx(s, g)) != tb.resolved_count(s):
                    ok = False
                    left_out[g] = f"scored on part of the edits ({t} {s})"
                    break
            if not ok:
                break
        if ok:
            gates.append(g)
    return {"gates": gates, "left_out": left_out}


def build_exports(ctx: Ctx, evals: dict, h4_gate):
    """Rebuild the arrays sheet D8.7 lists (the gates present; absent gates are skipped and noted)."""
    skipped = []

    def want(tname, stratum, gate):
        ev = evals.get(tname)
        if isinstance(ev, NC) or ev is None:
            return
        if stratum not in ev.t.strata:
            skipped.append(f"{tname}:{stratum}/{gate} (stratum absent)")
            return
        try:
            ev.gate_metrics(stratum, gate)
        except NotComputed:
            skipped.append(f"{tname}:{stratum}/{gate}")

    for g in H3_N200:
        want("scm", "n=200", g)
    for s in ("n>=2000", "n=2000", "n=20000"):
        for g in H3_BIG:
            want("scm", s, g)
    for s in ("n=200", "n=2000"):
        for g in TAU_GATES:
            want("scm", s, g)
            want("real", s, g)
    for s in ("pooled", "n=200", "n=2000"):
        for g in ([h4_gate] if h4_gate else []) + ["greedy"]:
            want("real", s, g)
    ev = evals.get("scm")
    if ev is not None and not isinstance(ev, NC) and "pooled" in ev.t.strata:
        try:
            ev.pair_auc("pooled")
        except NotComputed:
            skipped.append(f"scm:pooled/{PAIR_NAME}")
    ctx.meta["exports_skipped"] = skipped


# ---------------------------------------------------------------------------------------------------------------
# The statistics
# ---------------------------------------------------------------------------------------------------------------

def compute_all(ctx: Ctx, sels: dict, tables: dict, evals: dict, h4_gate, h4_gate_why, not_complete: set,
                lines: list, runs_info: dict, excluded: set) -> dict:
    args = ctx.args
    Bp, Bm = int(args.B_primary), int(args.B_members)
    R = {"tests": {}, "members": {}, "sens": {}, "desc": {}}
    fits = {}
    ctx.meta["mixed_fits"] = fits

    def rows_of(name, n=None, K=100, stop=True, drop_truncated=False):
        s = need(sels[name])
        ls = [ln for ln in s if not (drop_truncated and ln.get("truncated"))]
        rows, _ = rows_at(ls, K, "no-row" if stop else None, ctx, n=n)
        return rows

    # ---- h1_slope (D9, D5b) ----
    def t_h1():
        rows = rows_of("luna")
        rows = [r for r in rows if r["n_val"] in NS]
        per = {}
        for nv in NS:
            O = [r["O"] for r in rows if r["n_val"] == nv]
            per[nv] = {"loops": len(O), "mean_O": (float(np.mean(O)) if O else None)}
        x = np.log(np.asarray(NS, dtype=np.float64))
        c = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        Ms = [per[nv]["mean_O"] for nv in NS]
        point = None
        if all(m is not None and m > 0 for m in Ms):
            point = float(sum(c[i] * math.log(Ms[i]) for i in range(3)))
        uidx, labels = cell_units(rows)
        W = two_stage(labels, Bp, ("inference", "h1-slope"))
        Wr = W[:, uidx]
        O = np.asarray([r["O"] for r in rows])
        reps = np.zeros(Bp)
        ok = np.ones(Bp, dtype=bool)
        for i, nv in enumerate(NS):
            sel = np.asarray([r["n_val"] == nv for r in rows])
            Mn = wmean(Wr[:, sel], O[sel])
            good = np.isfinite(Mn) & (Mn > 0)
            ok &= good
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = reps + c[i] * np.log(np.where(good, Mn, 1.0))
        reps = np.where(ok, reps, np.nan)
        ev = Boot(point, reps)
        fit = loglink_fit(rows)
        fits["h1_slope"] = {k: fit.get(k) for k in ("status", "why", "held", "boundary", "nodes", "attempts", "df")}
        mixed = wald_from_fit(fit)
        return {"boot": ev, "mixed": mixed, "extra": {"per_n": per, "undefined_share": ev.undefined_share},
                "fit": fit, "orient": 1.0}

    # ---- h2_share (D10) ----
    def t_h2():
        rows = rows_of("luna", n=200)
        cvals = np.asarray([(1 - H2_SHARE) * r["vgain_SU"] - r["tgain_SU"] for r in rows])
        ev, _, _ = mean_boot(rows, cvals, "loop", Bp, ("inference", "h2-share"))
        fit = lmm_reml(cvals, [r["instance_id"] for r in rows], [cell_key(r) for r in rows])
        fits["h2_share"] = {k: fit.get(k) for k in ("status", "why", "held", "boundary", "draw_term", "df")}
        return {"boot": ev, "mixed": wald_from_fit(fit), "extra": {}, "fit": fit, "orient": 1.0}

    def paired_test(name_a, name_b, fn, parts, stop=True):
        ra = rows_of(name_a, n=200)
        rb = rows_of(name_b, n=200)
        pairs, only_a, only_b = pair_rows(ra, rb)
        ev, d, extra = paired_boot(pairs, fn, Bp, parts)
        extra.update(only_a=only_a, only_b=only_b)
        fit = lmm_reml(d, [a["instance_id"] for a, _ in pairs], [cell_key(a) for a, _ in pairs])
        return ev, fit, extra

    def t_tpe():
        ev, fit, extra = paired_test("luna", "tpe", lambda a, b: a["O_SU"] - b["O_SU"],
                                     ("inference", "paired", "O_SU", 1.0, "h2-tpe"))
        fits["tpe_contrast"] = {k: fit.get(k) for k in ("status", "why", "held", "boundary", "draw_term", "df")}
        return {"boot": ev, "mixed": wald_from_fit(fit), "extra": extra, "fit": fit, "orient": 1.0}

    def t_f0():
        ev, fit, extra = paired_test("f0", "luna", lambda a, b: a["tgain"] - F0_RATIO * b["tgain"],
                                     ("inference", "paired", "tgain", 0.7, "f0-f1"))
        fits["f0_f1"] = {k: fit.get(k) for k in ("status", "why", "held", "boundary", "draw_term", "df")}
        return {"boot": ev, "mixed": wald_from_fit(fit), "extra": extra, "fit": fit, "orient": 1.0}

    for name, fn in (("h1_slope", t_h1), ("h2_share", t_h2), ("tpe_contrast", t_tpe), ("f0_f1", t_f0)):
        try:
            R["tests"][name] = fn()
        except NotComputed as e:
            R["tests"][name] = NC(e.reason)
        print(f"test {name}: " + ("computed" if not isinstance(R["tests"][name], NC) else "not computed"))

    # ---- H3 (D12) and members 5, 6 ----
    scm_ev = evals.get("scm")

    def h3_boot(stratum, cands):
        ev = need(scm_ev) if isinstance(scm_ev, NC) else scm_ev
        if ev is None:
            raise NotComputed("edit table scm not built here")
        t = ev.t
        for g in cands:
            if g not in t.has:
                missing(f"candidate {g} absent from table scm (records-only, or its results only on the 285H)",
                        "gate-absent")
        mats, pts = [], []
        for g in cands:
            gm = ev.gate_metrics(stratum, g)
            mats.append(r12(gm["reps"]["matched_dfpr"]))
            pv = gm["point"]["matched_dfpr"]
            pts.append(r12(pv) if pv is not None else np.nan)
        A = np.vstack(mats)
        filled = np.where(np.isnan(A), np.inf, A)
        j = np.argmin(filled, axis=0)
        best = filled[j, np.arange(A.shape[1])]
        defined = np.isfinite(best)
        theta = np.where(defined, r12(-np.where(defined, best, 0.0)) + 0.0, np.nan)
        P = np.asarray(pts, dtype=np.float64)
        Pf = np.where(np.isnan(P), np.inf, P)
        chosen = None
        tpoint = None
        if np.any(np.isfinite(Pf)):
            ci = int(np.argmin(Pf))
            chosen = cands[ci]
            tpoint = r12(-float(P[ci])) + 0.0
        share = {g: float(np.sum(defined & (j == i))) / A.shape[1] for i, g in enumerate(cands)}
        ties = [g for i, g in enumerate(cands) if chosen is not None and P[i] == P[cands.index(chosen)]]
        return Boot(tpoint, theta), {"chosen_at_point": chosen, "selected_share": share, "ties_at_point": ties}, P

    def h3_mixed(stratum, cands, P, n200: bool):
        ev = scm_ev
        t = ev.t
        Pf = np.where(np.isnan(P), np.inf, P)
        if not np.any(np.isfinite(Pf)):
            return NoEv("not testable: every candidate undefined"), {"chosen": None}, None
        ci = int(np.argmin(Pf))
        g = cands[ci]
        idx = t.gate_idx(stratum, g)
        y = t.y[idx]
        m = float(np.sum(t.acc[REF][idx]))
        if not m > 0:
            raise Refused("h3-mixed-m")
        wg = matched_weights(t.scores[g][idx], m)
        wr = matched_weights(t.scores[REF][idx], m)
        if abs(wg.sum() - m) > 1e-9:
            raise Refused("h3-mixed-weights")
        loops = list(dict.fromkeys(t.loop_ids[i] for i in idx))
        L = len(loops)
        lpos = {lid: i for i, lid in enumerate(loops)}
        s_l = np.zeros(L)
        for k, i in enumerate(idx):
            s_l[lpos[t.loop_ids[i]]] += (wg[k] - wr[k]) * (1.0 - y[k])
        d = (L / m) * s_l
        if abs(float(np.mean(d)) - float(P[ci])) > 1e-9 + 1e-9 * abs(float(P[ci])):
            raise Refused("h3-mixed-mean")
        first = {}
        for i in idx:
            first.setdefault(t.loop_ids[i], i)
        inst = [t.inst[first[lid]] for lid in loops]
        cells = [(t.inst[first[lid]], t.draw[first[lid]]) for lid in loops]
        fit = lmm_reml(d, inst, cells)
        mult = 2 if (n200 and fit.get("status") == "fitted") else 1
        return wald_from_fit(fit, orient=-1.0, multiplicity=mult), {"chosen": g}, fit

    for name, stratum, cands, n200 in (("h3_n200", "n=200", H3_N200, True),
                                       ("h3_n2000plus", "n>=2000", H3_BIG, False)):
        try:
            b, extra, P = h3_boot(stratum, cands)
            mixed, mextra, fit = h3_mixed(stratum, cands, P, n200)
            extra["mixed"] = mextra
            if fit is not None:
                fits[name] = {k: fit.get(k) for k in ("status", "why", "held", "boundary", "draw_term", "df")}
            else:
                fits[name] = {"status": "not testable"}
            R["tests"][name] = {"boot": b, "mixed": mixed, "extra": extra, "fit": fit or {"status": "not testable"},
                                "orient": -1.0}
        except NotComputed as e:
            R["tests"][name] = NC(e.reason)
        print(f"test {name}: " + ("computed" if not isinstance(R["tests"][name], NC) else "not computed"))
    for mname, stratum in (("m05", "n=2000"), ("m06", "n=20000")):
        try:
            b, extra, _ = h3_boot(stratum, H3_BIG)
            R["members"][mname] = {"ev": b, "extra": {}}
        except NotComputed as e:
            R["members"][mname] = NC(e.reason)

    # ---- tau (D14) ----
    tau_info = {}
    try:
        st = tau_gate_status(tables, not_complete)
        tau_info = st
        R["tests"]["tau"] = compute_tau(st, evals)
    except NotComputed as e:
        R["tests"]["tau"] = NC(e.reason)
    print("test tau: " + ("computed" if not isinstance(R["tests"]["tau"], NC) else "not computed"))

    # ---- h4_cut (D15) and D18d ----
    R["desc"]["h4n"] = {}
    if h4_gate is None:
        if h4_gate_why and h4_gate_why.startswith("no ranked"):
            ev0 = NoEv("not testable: no gate")
            R["tests"]["h4_cut"] = {"boot": ev0, "mixed": ev0, "extra": {"gate": None}, "fit": {}, "orient": -1.0}
            for s in ("n=200", "n=2000"):
                R["desc"]["h4n"][s] = NC("H4 has no gate")
        else:
            R["tests"]["h4_cut"] = NC(h4_gate_why or "H4's gate not determined")
            for s in ("n=200", "n=2000"):
                R["desc"]["h4n"][s] = NC(h4_gate_why or "H4's gate not determined")
    else:
        try:
            R["tests"]["h4_cut"] = compute_h4(ctx, evals, h4_gate, "pooled", mixed=True)
        except NotComputed as e:
            R["tests"]["h4_cut"] = NC(e.reason)
        for s in ("n=200", "n=2000"):
            try:
                R["desc"]["h4n"][s] = compute_h4(ctx, evals, h4_gate, s, mixed=False)
            except NotComputed as e:
                R["desc"]["h4n"][s] = NC(e.reason)
    t4 = R["tests"]["h4_cut"]
    if not isinstance(t4, NC) and t4.get("fit"):
        fits["h4_cut"] = {k: t4["fit"].get(k) for k in ("status", "why", "held", "boundary", "draw_term", "df")}
    print("test h4_cut: " + ("computed" if not isinstance(R["tests"]["h4_cut"], NC) else "not computed"))
    own_order_check(ctx, evals, tau_info, h4_gate)

    # ---- members ----
    def m01():
        rows = [r for r in rows_of("luna") if r["n_val"] in NS]
        v = np.asarray([r["O_SU"] for r in rows])
        ev, _, _ = mean_boot(rows, v, "cell", Bm, ("inference", "mean"))
        return {"ev": ev, "extra": {"n_loops": len(rows), "instances": len({r["instance_id"] for r in rows})}}

    def m02(drop_truncated=False):
        s = need(sels["k300"])
        ls = [ln for ln in s if not (drop_truncated and ln.get("truncated"))]
        ls = sorted(ls, key=lambda r: (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"])))
        x = np.log(np.asarray(K_CURVE, dtype=np.float64))
        c = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        kept, left = [], {}
        for ln in ls:
            if ln.get("K") != 300:
                left["K not 300"] = left.get("K not 300", 0) + 1
                continue
            rk = []
            for K in K_CURVE:
                r, why = make_row(ln, K)
                if r is None:
                    break
                rk.append(r)
            if len(rk) != len(K_CURVE):
                left["no usable read at every K"] = left.get("no usable read at every K", 0) + 1
                continue
            slope = float(sum(c[i] * rk[i]["O_SU"] for i in range(len(K_CURVE))))
            kept.append({**rk[2], "slope": slope, "per_k": [r["O_SU"] for r in rk]})
        seen = set()
        for r in kept:
            k = (r["namespace"], r["instance_id"], r["draw"], r["n_val"])
            if k in seen:
                raise Refused("member")
            seen.add(k)
        if not kept:
            return {"ev": NoEv("untested"), "extra": {"n_loops": 0, "instances": None, "status": "untested"},
                    "left_out": left, "W": None, "kept": []}
        v = np.asarray([r["slope"] for r in kept])
        ev, W, uidx = mean_boot(kept, v, "cell", Bm, ("inference", "h1-logk"))
        return {"ev": ev, "extra": {"n_loops": len(kept), "instances": len({r["instance_id"] for r in kept}),
                                    "status": "tested"}, "left_out": left, "W": W, "uidx": uidx, "kept": kept}

    def paired_member(a, b, fn, parts, n=200, drop_truncated=False):
        ra = rows_of(a, n=n, drop_truncated=drop_truncated)
        rb = rows_of(b, n=n, drop_truncated=drop_truncated)
        pairs, only_a, only_b = pair_rows(ra, rb)
        ev, d, extra = paired_boot(pairs, fn, Bm, parts)
        extra.update(only_a=only_a, only_b=only_b)
        return {"ev": ev, "extra": extra}

    def m07():
        ev = scm_ev
        if ev is None or isinstance(ev, NC):
            raise NotComputed("edit table scm not built here")
        for g in OCCAM_PAIR:
            if g not in ev.t.has:
                missing(f"gate {g} absent from table scm (records-only, or its results only on the 285H)",
                        "gate-absent")
        pa = ev.pair_auc("pooled")
        return {"ev": Boot(pa["diff_point"], pa["diff_reps"]), "extra": {}}

    def online(m, gated, n, drop_truncated=False):
        partner = PARTNERS[gated]
        ns_tag = "real" if gated.startswith("real") else "scm"
        ga = rows_of(gated, n=n, drop_truncated=drop_truncated)
        gb = rows_of(partner, n=n, drop_truncated=drop_truncated)
        ev, extra = online_member(ctx, ga, gb, ns_tag, SEED_LABELS[m], Bm)
        return {"ev": ev, "extra": extra}

    tgsu = (lambda a, b: a["tgain_SU"] - b["tgain_SU"])
    member_fns = {
        "m01": m01,
        "m02": m02,
        "m03": lambda: paired_member("luna", "c2", lambda a, b: a["O_SU"] - b["O_SU"],
                                     ("inference", "paired", "O_SU", 1.0)),
        "m04": lambda: paired_member("luna", "tpe", tgsu, ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m04"])),
        "m07": m07,
        "m08": lambda: paired_member("online_rank1", "luna", tgsu,
                                     ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m08"]), n=200),
        "m09": lambda: paired_member("online_rank1", "luna", tgsu,
                                     ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m09"]), n=2000),
        "m10": lambda: paired_member("online_rank2", "luna", tgsu,
                                     ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m10"]), n=200),
        "m11": lambda: paired_member("online_rank2", "luna", tgsu,
                                     ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m11"]), n=2000),
        "m12": lambda: online("m12", "online_rank1", 200),
        "m13": lambda: online("m13", "online_rank1", 2000),
        "m14": lambda: online("m14", "online_rank2", 200),
        "m15": lambda: online("m15", "online_rank2", 2000),
        "m16": lambda: online("m16", "real_online_rank1", 200),
        "m17": lambda: online("m17", "real_online_rank2", 200),
    }
    for m in MEMBERS:
        if m in ("m05", "m06"):
            continue
        try:
            R["members"][m] = member_fns[m]()
        except NotComputed as e:
            R["members"][m] = NC(e.reason)
    print("members computed: " + str(sum(1 for m in MEMBERS if not isinstance(R["members"][m], NC))) + " of 17")

    # ---- Holm (both methods) and BH ----
    nc_tests = [t for t in FAMILY if isinstance(R["tests"].get(t), NC)]
    if nc_tests:
        R["holm"] = {"boot": NC("Holm needs all 8 tests; not computed: " + ", ".join(nc_tests)),
                     "mixed": NC("Holm needs all 8 tests; not computed: " + ", ".join(nc_tests))}
    else:
        R["holm"] = {
            "boot": holm([(t, R["tests"][t]["boot"], CLAIMS[t]) for t in FAMILY]),
            "mixed": holm([(t, R["tests"][t]["boot"] if t == "tau" else R["tests"][t]["mixed"], CLAIMS[t])
                           for t in FAMILY]),
        }
    mmissing = [m for m in MEMBERS if isinstance(R["members"].get(m), NC)]
    if mmissing:
        R["bh"] = NC("BH needs all 17 members; not computed: " + ", ".join(mmissing))
    else:
        ps = [p_value(R["members"][m]["ev"], CLAIMS[m]) for m in MEMBERS]
        R["bh"] = dict(zip(MEMBERS, bh(ps)))
        R["member_p"] = dict(zip(MEMBERS, ps))

    # ---- sensitivity without truncated loops (D17) ----
    for m, fn in (("m02", lambda: m02(drop_truncated=True)),
                  ("m08", lambda: paired_member("online_rank1", "luna", tgsu,
                                                ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS["m08"]),
                                                n=200, drop_truncated=True)),
                  ("m12", lambda: online("m12", "online_rank1", 200, drop_truncated=True))):
        try:
            R["sens"][m] = fn()
        except NotComputed as e:
            R["sens"][m] = NC(e.reason)
        except Refused as e:
            R["sens"][m] = NC(f"refused its input ({e.code})")

    # ---- descriptive readings (D18) ----
    R["desc"]["e1"], R["desc"]["adj"] = e1_readings(ctx, lines, runs_info, excluded, sels)
    mm = R["members"].get("m02")
    R["desc"]["perk"] = {}
    for K in K_CURVE:
        if isinstance(mm, NC):
            R["desc"]["perk"][K] = NC(mm.reason)
            continue
        if not mm.get("kept"):
            R["desc"]["perk"][K] = NC("member 2 untested: no kept loop")
            continue
        kept = mm["kept"]
        v = np.asarray([r["per_k"][K_CURVE.index(K)] for r in kept])
        reps = wmean(mm["W"][:, mm["uidx"]], v)
        R["desc"]["perk"][K] = Boot(float(np.mean(v)), reps, rule="drop")

    if ctx.try_mode:
        # Format tests of code paths the try's inputs cannot reach with the real gates: they run on stand-in gates
        # the records-only tables carry, and record only whether each ran (never a value, never a token).
        ex = {}

        def attempt(name, fn):
            try:
                ex[name] = fn()
            except NotComputed as e:
                ex[name] = f"not computed: {e.reason}"
            except Refused as e:
                ex[name] = f"refused: {e.code}"
        stand = ["effect_size_k1", "greedy", "fresh_seed", "train_cv", "effect_size_k2", "bonferroni"]

        def ex_tau():
            r = compute_tau({"gates": stand, "left_out": {}}, evals, gate_list=stand)
            b = r["boot"]
            return f"ran; point {'defined' if b.point is not None else 'undefined'}; B {b.B}"

        def ex_h3(stratum, cands, n200):
            b, extra, P = h3_boot(stratum, cands)
            mixed, mextra, fit = h3_mixed(stratum, cands, P, n200)
            fit = fit or {}
            return (f"ran; point {'defined' if b.point is not None else 'undefined'}; mixed "
                    f"{fit.get('status', 'not testable')} ({fit.get('why')}; held {fit.get('held')}; boundary "
                    f"{fit.get('boundary')}; at upper {fit.get('at_upper')}; draw term {fit.get('draw_term')})")

        def ex_h4():
            r = compute_h4(ctx, evals, "effect_size_k2", "pooled", mixed=True, tag="exercise:")
            return f"ran; mixed {r['fit'].get('status')}"

        def ex_holm():
            ents_b, ents_m = [], []
            for t in FAMILY:
                tt = R["tests"].get(t)
                eb = NoEv("placeholder") if isinstance(tt, NC) else tt["boot"]
                em = eb if t == "tau" else (NoEv("placeholder") if isinstance(tt, NC) else tt["mixed"])
                ents_b.append((t, eb, CLAIMS[t]))
                ents_m.append((t, em, CLAIMS[t]))
            holm(ents_b)
            holm(ents_m)
            ps = [1.0 if isinstance(R["members"].get(m), NC) else p_value(R["members"][m]["ev"], CLAIMS[m])
                  for m in MEMBERS]
            bh(ps)
            return "ran with placeholders"

        attempt("tau_on_stand_in_gates", ex_tau)
        attempt("h3_n200_on_stand_in_candidates", lambda: ex_h3("n=200", ["fresh_seed", "train_cv"], True))
        attempt("h3_n2000plus_on_stand_in_candidates",
                lambda: ex_h3("n>=2000", ["train_cv", "fresh_seed", "greedy"], False))
        attempt("h4_on_stand_in_gate", ex_h4)
        attempt("holm_and_bh", ex_holm)
        ctx.meta["try_exercise"] = ex
    return R


def compute_tau(st: dict, evals: dict, gate_list: list = TAU_GATES) -> dict:
    from scipy import stats
    gates = st["gates"]
    if len(gates) < 6:
        ev0 = NoEv("not testable: fewer than 6 of tau's gates")
        return {"boot": ev0, "mixed": None, "extra": {"tau_gates": gates, "left_out": st["left_out"]}}
    cols = {}
    per_stratum = {}
    nt = False
    for side in ("scm", "real"):
        ev = evals[side]
        for s in ("n=200", "n=2000"):
            pts, reps = [], []
            for g in gate_list:
                gm = ev.gate_metrics(s, g)
                p = gm["point"]["matched_dfpr"]
                pts.append(np.nan if p is None else r12(p))
                reps.append(r12(gm["reps"]["matched_dfpr"]))
            cols[(side, s)] = (np.asarray(pts), np.vstack(reps))
    taus = []
    for s in ("n=200", "n=2000"):
        x, y = cols[("scm", s)][0], cols[("real", s)][0]
        if np.any(np.isnan(x)) or np.any(np.isnan(y)):
            nt = True
            per_stratum[s] = None
            continue
        tv = stats.kendalltau(x, y, variant="b").statistic
        tv = float(tv) if tv is not None and np.isfinite(tv) else None
        per_stratum[s] = tv
        if tv is None:
            nt = True
        taus.append(tv)
    point = None if nt else r12((taus[0] + taus[1]) / 2) + 0.0
    B = min(evals["scm"].t.B, evals["real"].t.B)
    reps = np.full(B, np.nan)
    for b in range(B):
        vals = []
        for s in ("n=200", "n=2000"):
            x = cols[("scm", s)][1][:, b]
            y = cols[("real", s)][1][:, b]
            if np.any(np.isnan(x)) or np.any(np.isnan(y)):
                vals = None
                break
            tv = stats.kendalltau(x, y, variant="b").statistic
            if tv is None or not np.isfinite(tv):
                vals = None
                break
            vals.append(float(tv))
        if vals is not None:
            reps[b] = r12((vals[0] + vals[1]) / 2) + 0.0
    ev = Boot(point, reps)
    return {"boot": ev, "mixed": None, "extra": {"tau_gates": gates, "left_out": st["left_out"],
                                                 "per_stratum": per_stratum, "B": B}}


def compute_h4(ctx: Ctx, evals: dict, gate: str, stratum: str, mixed: bool, tag: str = "") -> dict:
    ev = evals.get("real")
    if ev is None or isinstance(ev, NC):
        raise NotComputed("edit table real not built here")
    t = ev.t
    if gate not in t.has or "greedy" not in t.has:
        missing(f"gate {gate} or greedy absent from table real (records-only, or its results only on the 285H)",
                "gate-absent")
    idx = t.gate_idx(stratum, gate)
    gidx = t.gate_idx(stratum, "greedy")
    loops = list(dict.fromkeys(t.loop_ids[i] for i in idx))
    lpos = {lid: i for i, lid in enumerate(loops)}
    L = len(loops)
    Nl, Al, FPgr, FPg = np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L)
    first = {}
    for i in idx:
        k = lpos[t.loop_ids[i]]
        first.setdefault(t.loop_ids[i], i)
        acc = t.acc[gate][i]
        neg = 1.0 - t.y[i]
        Nl[k] += 1
        Al[k] += acc
        FPgr[k] += neg
        FPg[k] += acc * neg
    N, A = float(Nl.sum()), float(Al.sum())
    fpr_gate = float(FPg.sum()) / A if A > 0 else None
    fpr_greedy = float(FPgr.sum()) / N if N > 0 else None
    cut = None
    if fpr_gate is not None and fpr_greedy is not None and fpr_greedy != 0:
        cut = 1 - fpr_gate / fpr_greedy
    share = A / N if N > 0 else None
    datasets = len({t.inst[first[lid]] for lid in loops})
    # export route
    gm = ev.gate_metrics(stratum, gate)
    rm = ev.gate_metrics(stratum, "greedy")
    if gm["info"]["edit_set"] != "all" or rm["info"]["edit_set"] != "all" or not np.array_equal(idx, gidx):
        raise Refused("h4-edit-sets")
    rate = rm["point"]["native_rate"]
    if rate is None or abs(rate - 1.0) > 1e-12:
        raise Refused("h4-greedy-rate")
    g_pt, r_pt = gm["point"]["native_fpr"], rm["point"]["native_fpr"]
    for a_, b_ in ((g_pt, fpr_gate), (r_pt, fpr_greedy)):
        if (a_ is None) != (b_ is None) or (a_ is not None and abs(a_ - b_) > 1e-9 * max(abs(b_), 1e-300)):
            raise Refused("h4-native-fpr")
    point = None
    if g_pt is not None and r_pt is not None and r_pt > 0:
        point = 1 - g_pt / r_pt
    g, r = gm["reps"]["native_fpr"], rm["reps"]["native_fpr"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(g) & np.isfinite(r) & (r > 0)
        reps = np.where(ok, 1 - g / np.where(ok, r, 1.0), np.nan)
    boot = Boot(point, reps)
    # counts route, as a check
    W = t.W()
    lc = np.asarray([t.cell[first[lid]] for lid in loops], dtype=np.int64)
    Wl = W[:, lc]
    with np.errstate(invalid="ignore", divide="ignore"):
        sA, sN = Wl @ Al, Wl @ Nl
        fg = np.where(sA > 0, (Wl @ FPg) / np.where(sA > 0, sA, 1.0), np.nan)
        fr = np.where(sN > 0, (Wl @ FPgr) / np.where(sN > 0, sN, 1.0), np.nan)
        ok2 = np.isfinite(fg) & np.isfinite(fr) & (fr > 0)
        reps2 = np.where(ok2, 1 - fg / np.where(ok2, fr, 1.0), np.nan)
    same_nan = bool(np.array_equal(np.isnan(reps), np.isnan(reps2)))
    agree = same_nan and bool(np.allclose(np.nan_to_num(reps), np.nan_to_num(reps2), rtol=1e-9, atol=1e-12))
    ctx.meta.setdefault("h4_routes_agree_by_stratum", {})[tag + stratum] = agree
    if stratum == "pooled" and not tag:
        ctx.meta["h4_routes_agree"] = agree
    extra = {"gate": gate, "acceptance_share": share, "fpr_gate": fpr_gate, "fpr_greedy": fpr_greedy,
             "cut_counts": cut, "datasets": datasets, "loops": L}
    out = {"boot": boot, "extra": extra, "orient": -1.0, "fit": {}}
    if mixed:
        if cut is None or A == 0:
            out["mixed"] = NoEv("not testable: cut undefined or A = 0")
            out["fit"] = {"status": "not testable"}
        else:
            fg0, fr0 = fpr_gate, fpr_greedy
            d = (fg0 - fr0) + L * ((FPg - fg0 * Al) / A - (FPgr - fr0 * Nl) / N)
            inst = [t.inst[first[lid]] for lid in loops]
            cells = [(t.inst[first[lid]], t.draw[first[lid]]) for lid in loops]
            fit = lmm_reml(d, inst, cells)
            out["fit"] = fit
            out["mixed"] = wald_from_fit(fit, orient=-1.0, condition_point=cut)
    return out


def own_order_check(ctx: Ctx, evals: dict, tau_info: dict, h4_gate):
    """meta check line: is the tau gate with the lowest mean r12 scm matched_dfpr point (n=200, n=2000) H4's gate?"""
    ev = evals.get("scm")
    if ev is None or isinstance(ev, NC) or not tau_info or h4_gate is None:
        ctx.meta["h4_gate_from_own_order_equal"] = None
        return
    best, bestv = None, None
    for g in tau_info.get("gates", []):
        try:
            p1 = ev.gate_metrics("n=200", g)["point"]["matched_dfpr"]
            p2 = ev.gate_metrics("n=2000", g)["point"]["matched_dfpr"]
        except NotComputed:
            continue
        if p1 is None or p2 is None:
            continue
        v = (r12(p1) + r12(p2)) / 2
        if bestv is None or v < bestv:
            best, bestv = g, v
    ctx.meta["h4_gate_from_own_order_equal"] = (best == h4_gate) if best is not None else None


def e1_readings(ctx: Ctx, lines: list, runs_info: dict, excluded: set, sels: dict):
    """D18a (E1 per arm) and D18b (E1 adjusted)."""
    Bm = int(ctx.args.B_members)
    runs = ["m2-f1-grid", "m2-controls"]
    present = [r for r in runs if r in runs_info]
    missing_runs = [r for r in runs if r not in runs_info]
    if missing_runs and not ctx.try_mode:
        raise Refused("missing-input")
    rows, reasons = [], {}
    for run_id in present:
        for ln in lines:
            if ln.get("run_id") != run_id or not ln.get("done"):
                continue
            if f"{run_id}/{ln.get('loop_id')}" in excluded:
                continue
            r, why = make_row(ln, 100)
            if r is None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            rows.append(r)
    rows = sort_rows(rows)
    ctx.meta["e1_rows"] = {"rows": len(rows), "no_row": reasons, "runs_missing": missing_runs}
    seen = set()
    for r in rows:
        k = (r["arm_key"], r["namespace"], r["instance_id"], r["draw"], r["n_val"])
        if k in seen:
            raise Refused("two-loops-one-cell")
        seen.add(k)
    e1 = {}
    arms = list(dict.fromkeys(r["arm_key"] for r in rows))
    for a in arms:
        for nv in sorted({r["n_val"] for r in rows if r["arm_key"] == a}):
            sub = [r for r in rows if r["arm_key"] == a and r["n_val"] == nv]
            v = np.asarray([r["O_SU"] for r in sub])
            ev, _, _ = mean_boot(sub, v, "loop", Bm, ("inference", "mean", "g3-e1", a, nv))
            e1.setdefault(a, {})[nv] = ev
    if missing_runs:
        e1["_missing"] = NC("inputs only on the 285H: run(s) " + ", ".join(missing_runs) + " not read")
        adj = NC("inputs only on the 285H: run(s) " + ", ".join(missing_runs)
                 + " not read (beta pools every starter arm)")
        return e1, adj
    starter = [a for a in arms if all(r["index0_kind"] == "starter" for r in rows if r["arm_key"] == a)]
    srows = [r for r in rows if r["arm_key"] in starter]
    uidx, labels = cell_units(srows)
    W = two_stage(labels, Bm, ("inference", "e1-adjusted"))
    Wr = W[:, uidx]
    x = np.asarray([r["x"] for r in srows])
    e = np.asarray([r["O_SU"] for r in srows])
    adj = {}
    luna = LUNA_ARM
    for nv in sorted({r["n_val"] for r in srows}):
        at = np.asarray([r["n_val"] == nv for r in srows])
        arms_n = [a for a in starter if any(r["arm_key"] == a and r["n_val"] == nv for r in srows)]
        res_pt = _adjusted(np.ones((1, len(srows))), srows, x, e, at, arms_n)
        res_rep = _adjusted(Wr, srows, x, e, at, arms_n)
        arms_ev = {a: Boot(fnum(res_pt[a][0]), res_rep[a], rule="drop") for a in arms_n}
        pairs = {}
        for a in arms:
            if a == luna:
                continue
            if luna in arms_n and a in arms_n:
                pp = res_pt[luna][0] - res_pt[a][0]
                pairs[f"{luna} - {a}"] = Boot(fnum(pp), res_rep[luna] - res_rep[a], rule="drop")
        adj[nv] = {"arms": arms_ev, "pairs": pairs}
    return e1, adj


def _adjusted(Wr: np.ndarray, rows: list, x: np.ndarray, e: np.ndarray, at: np.ndarray, arms_n: list) -> dict:
    """D18b's computing form at one n; returns per arm the adjusted values (one per replicate)."""
    nb = Wr.shape[0]
    stats_ = {}
    Sxx = np.zeros(nb)
    Sraw = np.zeros(nb)
    Sxe = np.zeros(nb)
    for a in arms_n:
        m = at & np.asarray([r["arm_key"] == a for r in rows])
        w = Wr[:, m]
        xa, ea = x[m], e[m]
        s = w.sum(axis=1)
        sx = w @ xa
        se_ = w @ ea
        sxx = w @ (xa * xa)
        sxe = w @ (xa * ea)
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = np.where(s > 0, sx / np.where(s > 0, s, 1.0), np.nan)
            eb = np.where(s > 0, se_ / np.where(s > 0, s, 1.0), np.nan)
        Sxx += np.where(s > 0, sxx - s * xb * xb, 0.0)
        Sraw += sxx
        Sxe += np.where(s > 0, sxe - s * xb * eb, 0.0)
        stats_[a] = (xb, eb)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(Sxx > 1e-12 * Sraw, Sxe / np.where(Sxx > 1e-12 * Sraw, Sxx, 1.0), np.nan)
    return {a: stats_[a][1] - beta * stats_[a][0] for a in arms_n}


# ---------------------------------------------------------------------------------------------------------------
# Tokens (sheet section 5)
# ---------------------------------------------------------------------------------------------------------------

def _test(R, t):
    return need(R["tests"][t])


def _boot(R, t):
    return _test(R, t)["boot"]


def _mixed(R, t):
    return _test(R, t)["mixed"]


def _holm(R, run, t):
    return need(R["holm"][run])[t]


def _mem(R, m):
    return need(R["members"][m])


def _e1(R, arm, n):
    e1 = R["desc"]["e1"]
    if arm in e1 and n in e1[arm]:
        return e1[arm][n]
    if "_missing" in e1:
        raise NotComputed(e1["_missing"].reason)
    raise NotComputed(f"no rows of arm {arm} at n={n}")


def _adj(R, n):
    a = need(R["desc"]["adj"])
    if n not in a:
        raise NotComputed(f"no starter-arm rows at n={n}")
    return a[n]


def _adj_arm(R, arm, n):
    a = _adj(R, n)["arms"]
    if arm not in a:
        raise NotComputed(f"arm {arm} not a starter arm present at n={n}")
    return a[arm]


def _adj_pair(R, arm, n):
    p = _adj(R, n)["pairs"]
    k = f"{LUNA_ARM} - {arm}"
    if k not in p:
        raise NotComputed(f"pair {k} not formed at n={n}")
    return p[k]


def _bh(R, m):
    return need(R["bh"])[m]


def _sens(R, m):
    return need(R["sens"][m])


def _perk(R, K):
    return need(R["desc"]["perk"][K])


def _h4n(R, s):
    return need(R["desc"]["h4n"][s])


def _ci(ev, i):
    return ev.ci95()[i]


ARMS = {"c2": "F1/D1/K100/c2", "c3r": "F1/D1/K100/c3r", "c3t": "F1/D1/K100/c3t", "c5": "F1/D1/K100/c5"}


def token_table() -> list:
    T = []

    def add(tid, fn, cls="E", note=None):
        T.append((tid, fn, cls, note))

    # C13, C14, C70: E1 of the luna arm (D18a)
    add("C13.e1_4dp", lambda R: _e1(R, LUNA_ARM, 200).point)
    add("C13.e1_hi", lambda R: _ci(_e1(R, LUNA_ARM, 200), 1), "B")
    add("C13.e1_lo", lambda R: _ci(_e1(R, LUNA_ARM, 200), 0), "B")
    for n, tag in ((2000, "n2000"), (20000, "n20000")):
        add(f"C14.e1_{tag}", lambda R, n=n: _e1(R, LUNA_ARM, n).point)
        add(f"C14.e1_{tag}_hi", lambda R, n=n: _ci(_e1(R, LUNA_ARM, n), 1), "B")
        add(f"C14.e1_{tag}_lo", lambda R, n=n: _ci(_e1(R, LUNA_ARM, n), 0), "B")
    add("C70.scm_e1_n200", lambda R: _e1(R, LUNA_ARM, 200).point)
    add("C70.scm_e1_n2000", lambda R: _e1(R, LUNA_ARM, 2000).point)
    # C15, C20, C21: h1_slope
    for n in NS:
        add(f"C15.e1_nats_n{n}_6dp", lambda R, n=n: _test(R, "h1_slope")["extra"]["per_n"][n]["mean_O"])
    add("C21.loops_n200", lambda R: _test(R, "h1_slope")["extra"]["per_n"][200]["loops"])
    add("C20.boot", lambda R: _boot(R, "h1_slope").point)
    add("C20.mixed", lambda R: _mixed(R, "h1_slope").point, "M")
    add("C20.undef_share", lambda R: _boot(R, "h1_slope").undefined_share, "B")
    # Holm fields of the tests
    holm_tokens = {
        "h1_slope": ("C20", {"mixed_hi", "mixed_lo", "mixed_level", "rank_boot", "rank_mixed"}),
        "h2_share": ("C18", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                             "rank_boot", "rank_mixed"}),
        "tpe_contrast": ("C28", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                                 "rank_boot", "rank_mixed"}),
        "h3_n2000plus": ("C43", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                                 "rank_boot", "rank_mixed"}),
        "h3_n200": ("C44", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                            "rank_boot", "rank_mixed"}),
        "f0_f1": ("C58", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                          "rank_boot", "rank_mixed"}),
        "h4_cut": ("C67", {"boot_hi", "boot_lo", "boot_level", "mixed_hi", "mixed_lo", "mixed_level",
                           "rank_boot", "rank_mixed"}),
    }
    for t, (pre, fields) in holm_tokens.items():
        for f in sorted(fields):
            run = "boot" if f.endswith("_boot") or f.startswith("boot_") else "mixed"
            cls = "E"
            if f.endswith("_hi") or f.endswith("_lo"):
                cls = "B" if run == "boot" else "M"
            if f.endswith("_hi"):
                fn = (lambda R, t=t, run=run: _holm(R, run, t)["interval"][1])
            elif f.endswith("_lo"):
                fn = (lambda R, t=t, run=run: _holm(R, run, t)["interval"][0])
            elif f.endswith("_level"):
                fn = (lambda R, t=t, run=run: _holm(R, run, t)["interval_level"])
            else:
                fn = (lambda R, t=t, run=run: _holm(R, run, t)["rank"])
            add(f"{pre}.{f}", fn, cls)
    add("C18.boot", lambda R: _boot(R, "h2_share").point)
    add("C28.point", lambda R: _boot(R, "tpe_contrast").point)
    add("C28.band_hi", lambda R: CLAIMS["tpe_contrast"].hi, "T", "PREREG.md:124 (LLM optimism within +-0.5 SU of TPE's)")
    add("C28.band_lo", lambda R: CLAIMS["tpe_contrast"].lo, "T", "PREREG.md:124 (LLM optimism within +-0.5 SU of TPE's)")
    add("C43.gain", lambda R: _boot(R, "h3_n2000plus").point)
    add("C44.gain", lambda R: _boot(R, "h3_n200").point)
    add("C44.alpha", lambda R: _holm(R, "boot", "h3_n200")["step_alpha"])
    add("C44.p_boot", lambda R: p_value(_boot(R, "h3_n200"), CLAIMS["h3_n200"]), "B")
    add("C44.sel_share", lambda R: _test(R, "h3_n200")["extra"]["selected_share"]["fresh_seed"], "B")
    add("C58.f0_f1", lambda R: _boot(R, "f0_f1").point)
    add("C58.instances", lambda R: _test(R, "f0_f1")["extra"]["instances"])
    add("C58.pairs", lambda R: _test(R, "f0_f1")["extra"]["n_pairs"])
    # C19: member 1
    add("C19.band_hi", lambda R: CLAIMS["m01"].hi, "T", "PREREG.md:157 (band: 1 < theta < 4)")
    add("C19.band_lo", lambda R: CLAIMS["m01"].lo, "T", "PREREG.md:157 (band: 1 < theta < 4)")
    add("C19.m01", lambda R: _mem(R, "m01")["ev"].point)
    add("C19.m01_hi", lambda R: _ci(_mem(R, "m01")["ev"], 1), "B")
    add("C19.m01_lo", lambda R: _ci(_mem(R, "m01")["ev"], 0), "B")
    add("C19.p_bh", lambda R: _bh(R, "m01"), "B")
    # C23: member 2
    add("C23.instances", lambda R: _mem(R, "m02")["extra"]["instances"])
    add("C23.m02", lambda R: _mem(R, "m02")["ev"].point)
    add("C23.m02_hi", lambda R: _ci(_mem(R, "m02")["ev"], 1), "B")
    add("C23.m02_lo", lambda R: _ci(_mem(R, "m02")["ev"], 0), "B")
    add("C23.p_bh", lambda R: _bh(R, "m02"), "B")
    # C24: per-K curve
    for K in K_CURVE:
        add(f"C24.k{K}", lambda R, K=K: _perk(R, K).point)
        add(f"C24.k{K}_hi", lambda R, K=K: _ci(_perk(R, K), 1), "B")
        add(f"C24.k{K}_lo", lambda R, K=K: _ci(_perk(R, K), 0), "B")
    # C26: E1 per control arm at n = 200
    for tag, arm in ARMS.items():
        add(f"C26.{tag}", lambda R, arm=arm: _e1(R, arm, 200).point)
        add(f"C26.{tag}_hi", lambda R, arm=arm: _ci(_e1(R, arm, 200), 1), "B")
        add(f"C26.{tag}_lo", lambda R, arm=arm: _ci(_e1(R, arm, 200), 0), "B")
    # C29, C30: members 3, 4
    for pre, m in (("C29", "m03"), ("C30", "m04")):
        add(f"{pre}.{m}", lambda R, m=m: _mem(R, m)["ev"].point)
        add(f"{pre}.{m}_hi", lambda R, m=m: _ci(_mem(R, m)["ev"], 1), "B")
        add(f"{pre}.{m}_lo", lambda R, m=m: _ci(_mem(R, m)["ev"], 0), "B")
        add(f"{pre}.p_bh", lambda R, m=m: _bh(R, m), "B")
    # C33: E1 adjusted
    for tag, arm in (("c3r", ARMS["c3r"]), ("c3t", ARMS["c3t"]), ("c5", ARMS["c5"]), ("luna", LUNA_ARM)):
        add(f"C33.adj_{tag}", lambda R, arm=arm: _adj_arm(R, arm, 200).point)
        add(f"C33.adj_{tag}_hi", lambda R, arm=arm: _ci(_adj_arm(R, arm, 200), 1), "B")
        add(f"C33.adj_{tag}_lo", lambda R, arm=arm: _ci(_adj_arm(R, arm, 200), 0), "B")
    for tag, n in (("c3r", 200), ("c3t", 2000), ("c3t", 20000), ("c5", 200), ("c5", 2000), ("c5", 20000)):
        arm = ARMS[tag]
        add(f"C33.pair_{tag}_n{n}", lambda R, arm=arm, n=n: _adj_pair(R, arm, n).point)
        add(f"C33.pair_{tag}_n{n}_hi", lambda R, arm=arm, n=n: _ci(_adj_pair(R, arm, n), 1), "B")
        add(f"C33.pair_{tag}_n{n}_lo", lambda R, arm=arm, n=n: _ci(_adj_pair(R, arm, n), 0), "B")
    # C45, C46: members 5-7
    for m in ("m05", "m06"):
        add(f"C45.{m}", lambda R, m=m: _mem(R, m)["ev"].point)
        add(f"C45.{m}_hi", lambda R, m=m: _ci(_mem(R, m)["ev"], 1), "B")
        add(f"C45.{m}_lo", lambda R, m=m: _ci(_mem(R, m)["ev"], 0), "B")
        add(f"C45.{m}_p_bh", lambda R, m=m: _bh(R, m), "B")
    add("C46.band_hi", lambda R: CLAIMS["m07"].hi, "T", "PREREG.md:162 (within +-0.03 of fresh-seed replay)")
    add("C46.m07", lambda R: _mem(R, "m07")["ev"].point)
    add("C46.m07_hi", lambda R: _ci(_mem(R, "m07")["ev"], 1), "B")
    add("C46.m07_lo", lambda R: _ci(_mem(R, "m07")["ev"], 0), "B")
    add("C46.p_bh", lambda R: _bh(R, "m07"), "B")
    # C61: members 12-15
    add("C61.instances_m12", lambda R: _mem(R, "m12")["extra"]["instances"])
    for m in ("m12", "m13", "m14", "m15"):
        add(f"C61.{m}", lambda R, m=m: _mem(R, m)["ev"].point)
        add(f"C61.{m}_hi", lambda R, m=m: _ci(_mem(R, m)["ev"], 1), "B")
        add(f"C61.{m}_lo", lambda R, m=m: _ci(_mem(R, m)["ev"], 0), "B")
        add(f"C61.p_bh_{m}", lambda R, m=m: _bh(R, m), "B")
    # C62, G: members 8-11
    for m in ("m08", "m09", "m10", "m11"):
        add(f"C62.{m}", lambda R, m=m: _mem(R, m)["ev"].point)
        add(f"C62.{m}_hi", lambda R, m=m: _ci(_mem(R, m)["ev"], 1), "B")
        add(f"C62.{m}_lo", lambda R, m=m: _ci(_mem(R, m)["ev"], 0), "B")
        add(f"G.{m}_pbh", lambda R, m=m: _bh(R, m), "B")
    add("C62.pairs_m08", lambda R: _mem(R, "m08")["extra"]["n_pairs"])
    add("C62.unpaired_m08", lambda R: _mem(R, "m08")["extra"]["only_b"])
    # C66: tau
    add("C66.ci95_hi_3dp", lambda R: _ci(_boot(R, "tau"), 1), "B")
    add("C66.ci95_lo_3dp", lambda R: _ci(_boot(R, "tau"), 0), "B")
    add("C66.claim_lo", lambda R: CLAIMS["tau"].lo, "T", "PREREG.md:126 (Kendall tau at least 0.5)")
    add("C66.hi", lambda R: _holm(R, "boot", "tau")["interval"][1], "B")
    add("C66.hi_2dp", lambda R: _holm(R, "boot", "tau")["interval"][1], "B")
    add("C66.lo", lambda R: _holm(R, "boot", "tau")["interval"][0], "B")
    add("C66.lo_2dp", lambda R: _holm(R, "boot", "tau")["interval"][0], "B")
    add("C66.level", lambda R: _holm(R, "boot", "tau")["interval_level"])
    add("C66.rank", lambda R: _holm(R, "boot", "tau")["rank"])
    add("C66.tau", lambda R: _boot(R, "tau").point)
    add("C66.tau_2dp", lambda R: _boot(R, "tau").point)
    # C67: H4
    add("C67.acc_share", lambda R: _test(R, "h4_cut")["extra"]["acceptance_share"])
    add("C67.boot", lambda R: _boot(R, "h4_cut").point)
    add("C67.boot_pct", lambda R: _boot(R, "h4_cut").point)
    add("C67.claim_pct", lambda R: CLAIMS["h4_cut"].point_at_least, "T", "PREREG.md:126, :195 (an FPR cut of at least 30%)")
    add("C67.fpr_gate", lambda R: _test(R, "h4_cut")["extra"]["fpr_gate"])
    add("C67.fpr_greedy", lambda R: _test(R, "h4_cut")["extra"]["fpr_greedy"])
    add("C67.mixed", lambda R: _mixed(R, "h4_cut").point, "M")
    # C68: H4 per n
    for n in (200, 2000):
        s = f"n={n}"
        add(f"C68.cut_n{n}", lambda R, s=s: _h4n(R, s)["boot"].point)
        add(f"C68.cut_n{n}_hi", lambda R, s=s: _ci(_h4n(R, s)["boot"], 1), "B")
        add(f"C68.cut_n{n}_lo", lambda R, s=s: _ci(_h4n(R, s)["boot"], 0), "B")
        add(f"C68.share_n{n}", lambda R, s=s: _h4n(R, s)["extra"]["acceptance_share"])
    # C69: members 16, 17
    add("C69.m16", lambda R: _mem(R, "m16")["ev"].point)
    add("C69.m16_datasets", lambda R: _mem(R, "m16")["extra"]["instances"])
    add("C69.m16_hi", lambda R: _ci(_mem(R, "m16")["ev"], 1), "B")
    add("C69.m16_lo", lambda R: _ci(_mem(R, "m16")["ev"], 0), "B")
    add("C69.m16_pbh", lambda R: _bh(R, "m16"), "B")
    add("C69.m17", lambda R: _mem(R, "m17")["ev"].point)
    add("C69.m17_hi", lambda R: _ci(_mem(R, "m17")["ev"], 1), "B")
    add("C69.m17_lo", lambda R: _ci(_mem(R, "m17")["ev"], 0), "B")
    # C86: sensitivity without truncated loops
    add("C86.m02", lambda R: _sens(R, "m02")["ev"].point)
    add("C86.m02_hi", lambda R: _ci(_sens(R, "m02")["ev"], 1), "B")
    add("C86.m02_lo", lambda R: _ci(_sens(R, "m02")["ev"], 0), "B")
    add("C86.m02_loops", lambda R: _sens(R, "m02")["extra"]["n_loops"])
    add("C86.m08", lambda R: _sens(R, "m08")["ev"].point)
    add("C86.m08_hi", lambda R: _ci(_sens(R, "m08")["ev"], 1), "B")
    add("C86.m08_lo", lambda R: _ci(_sens(R, "m08")["ev"], 0), "B")
    add("C86.m08_pairs", lambda R: _sens(R, "m08")["extra"]["n_pairs"])
    add("C86.m12", lambda R: _sens(R, "m12")["ev"].point)
    add("C86.m12_cells", lambda R: _sens(R, "m12")["extra"]["usable_cells"])
    add("C86.m12_hi", lambda R: _ci(_sens(R, "m12")["ev"], 1), "B")
    add("C86.m12_lo", lambda R: _ci(_sens(R, "m12")["ev"], 0), "B")
    return T


M_NOTE_TESTS = {"C20": "h1_slope", "C18": "h2_share", "C28": "tpe_contrast", "C43": "h3_n2000plus",
                "C44": "h3_n200", "C58": "f0_f1", "C67": "h4_cut"}


def write_outputs(ctx: Ctx, R: dict):
    values, notes, nc = {}, {}, {}
    for tid, fn, cls, note in token_table():
        try:
            v = fn(R)
        except NotComputed as e:
            nc[tid] = e.reason
            continue
        if isinstance(v, (np.integer,)):
            v = int(v)
        if isinstance(v, (np.floating,)):
            v = float(v)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            nc[tid] = "undefined: the quantity has no value here (null point, unbounded interval end or no data)"
            continue
        values[tid] = v
        if cls == "T":
            notes[tid] = note
        if cls == "M":
            pre = tid.split(".")[0]
            t = M_NOTE_TESTS.get(pre)
            try:
                tt = _test(R, t)
                notes[tid] = fit_note(tt.get("fit") or {}, tt.get("orient", 1.0))
            except NotComputed:
                pass
    if ctx.try_mode:
        for tid in values:
            notes[tid] = (notes[tid] + "; try") if tid in notes else "try"
    obj = {"unit": UNIT, "values": values, "notes": notes, "not_computed": nc, "seed_scheme": "reproduced",
           "se": {}}
    if ctx.try_mode:
        obj["try"] = True
    h = write_json(ctx.out / "values.json", obj)
    ctx.meta.setdefault("outputs", {})["values.json"] = h
    print(f"values.json: {len(values)} values, {len(nc)} not computed; sha256 {h}")


def write_try_counts(ctx: Ctx, lines: list):
    out = []
    for run in ctx.args.try_counts:
        for ln in lines:
            if ln.get("run_id") != run or not ln.get("done"):
                continue
            try:
                c = online_counts(ctx, run, ln["loop_id"])
            except NotComputed as e:
                out.append({"run_id": run, "loop_id": ln["loop_id"], "not_computed": e.reason})
                continue
            out.append({"run_id": run, "loop_id": ln["loop_id"], "n_accepted": c["n_accepted"],
                        "n_resolved": c["n_resolved"], "n_false": c["n_false"]})
    data = "".join(json.dumps(o, sort_keys=True) + "\n" for o in out).encode("utf-8")
    p = ctx.out / "try_counts.jsonl"
    with open(p, "wb") as f:
        f.write(data)
    h = sha256_bytes(data)
    ctx.meta.setdefault("outputs", {})["try_counts.jsonl"] = h
    print(f"try_counts.jsonl: {len(out)} loops; sha256 {h}")


# ---------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------

def git_state() -> dict:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=60)
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                           text=True, timeout=120)
        return {"commit": c.stdout.strip() or None, "dirty": bool(d.stdout.strip())}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="analysis.rederive.g3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops-out", default=None)
    ap.add_argument("--edits-out", default=None)
    ap.add_argument("--raw-root", default="results/raw/loops")
    ap.add_argument("--runlist", default=DEFAULTS["runlist"])
    ap.add_argument("--real-eval", default=DEFAULTS["real_eval"])
    ap.add_argument("--top2", default=DEFAULTS["top2"])
    ap.add_argument("--B-primary", dest="B_primary", type=int, default=B_PRIMARY)
    ap.add_argument("--B-members", dest="B_members", type=int, default=B_MEMBERS)
    ap.add_argument("--stage", choices=["exports", "all"], default="all")
    ap.add_argument("--try", dest="try_", action="store_true")
    ap.add_argument("--try-counts", dest="try_counts", nargs="+", action="extend", default=[])
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _NUMPY_PRELOADED and os.environ.get("_REDERIVE_G3_REEXEC") != "1":
        env = dict(os.environ, _REDERIVE_G3_REEXEC="1")
        return subprocess.run([sys.executable, "-m", "analysis.rederive.g3", *argv], env=env).returncode
    args = parse_args(argv)
    ctx = Ctx(args)
    out = ctx.out
    out.mkdir(parents=True, exist_ok=True)
    t0, c0 = utc_now(), time.process_time()
    ctx.meta.update({"unit": UNIT, "git": git_state(), "command": ["python", "-m", "analysis.rederive.g3", *argv],
                     "started_utc": t0, "try": ctx.try_mode, "sheet": "docs/rederive/g3.md",
                     "versions": {"python": platform.python_version(), "numpy": np.__version__}})
    try:
        import scipy
        ctx.meta["versions"]["scipy"] = scipy.__version__
    except ImportError:  # pragma: no cover
        ctx.meta["versions"]["scipy"] = None
    ctx.meta["threads"] = {v: os.environ.get(v) for v in _THREAD_VARS}
    ctx.meta["seed_labels"] = SEED_LABELS
    if args.try_counts and not ctx.try_mode:
        print("refused: try-counts-needs-try", file=sys.stderr)
        return 2
    status = 0
    try:
        status = run(ctx)
        ctx.meta["exit"] = "done"
    except Refused as e:
        print(f"refused: {e.code}", file=sys.stderr)
        ctx.meta["exit"] = f"refused: {e.code}"
        status = 2
    except Exception:  # noqa: BLE001
        with open(out / "errors.txt", "a", encoding="utf-8", newline="\n") as f:
            f.write(traceback.format_exc() + "\n")
        print("error: see errors.txt", file=sys.stderr)
        ctx.meta["exit"] = "error"
        status = 3
    ctx.meta["ended_utc"] = utc_now()
    ctx.meta["cpu_seconds"] = time.process_time() - c0
    ctx.meta["inputs"] = [{"path": p, "sha256": h} for p, h in sorted(ctx.inputs.files.items())]
    ctx.meta["proposals"] = ctx.inputs.proposals_digest()
    h = write_json(out / "meta.json", ctx.meta)
    print(f"meta.json sha256 {h}")
    return status


if __name__ == "__main__":
    sys.exit(main())
