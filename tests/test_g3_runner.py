"""analysis/g3_runner.py, against a second implementation written here from ``docs/g3-interface.md`` sections 6-8 (the
seed strings and draw order of 6.1-6.3, the p-values and intervals of 6.4-6.6, Holm and the statuses of 6.7, BH of 6.8,
B4's rounding, the statistics of sections 7 and 8), on ``analysis/g3_synth.py``'s small profile only: generated loop
records, gate result files, two evaluator runs on them, a synthetic H1/H2 file. No loop record of a real run is read,
and nothing under ``results/`` is opened but the freeze record's settings, read by ``post_freeze``.

- the dry run end to end: its console lines, its outputs' shape, each of the 8 tests and 17 members against the hand
  computation (points, p-values, intervals, undefined shares), Holm on both methods and BH;
- Holm's statuses (supported, methods disagree, Holm stopped, mixed failed, not testable, bootstrap only), the
  family's tie order, BH with members of no data at p = 1;
- every stop-and-ask code, the H1/H2 file's refusals and its acceptance under ``--h1h2-commit``, the selections'
  not-done rules, the H4 routes check, a real loop's instance being its dataset, ``register``'s lines, and that the
  module imports none of the H1/H2 code;
- the main session's review (2026-11-26): H4 with a gate that accepts no real edit is not testable; errors.txt and
  ``--err`` are scrubbed; a refusal leaves the run id free; the online partners and B6's copy keys are fixed; a fitted
  block's df is at least 1; meta.json on a stop;
- interface section 16 (2026-11-27): members 12-17's point and replicates rounded (``numpy.round(x, 12) + 0.0``)
  before their p-values and intervals: on a hand-built online FPR fixture whose cells' d are ±2/3, ±1/2 and 0, the
  member's p is the p of exact rational arithmetic on the same weights, and it is unchanged when the weight matrix is
  given in the other memory layout."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from analysis import g3_runner as gr
from analysis import g3_synth as gs
from analysis import inference as inf
from analysis import mixed_model as mm
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parents[1]
B_DRY = 120
RUN_ID = "dry-g3-runner-test"
SEED = 20261016
ALPHA, Q = 0.05, 0.10
TAU_GATES = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar", "llm_judge")
H3_N200 = ("split_validation", "fresh_seed")
H3_N2000 = ("split_validation", "train_cv", "fresh_seed", "thresholdout", "reuse_sign", "bonferroni_mcnemar",
            "llm_judge", "fresh_agent_recovery", "occam_B32")
CLAIMS = {"h1_slope": {"kind": "band", "lo": -0.65, "hi": -0.35}, "h2_share": {"kind": "at_least", "lo": 0.0},
          "tpe_contrast": {"kind": "band", "lo": -0.5, "hi": 0.5}, "h3_n200": {"kind": "at_least", "lo": 0.05},
          "h3_n2000plus": {"kind": "at_most", "hi": 0.05}, "f0_f1": {"kind": "at_least", "lo": 0.0},
          "tau": {"kind": "at_least", "lo": 0.5},
          "h4_cut": {"kind": "nonzero", "point_at_least": 0.30, "side": "positive"}}
M_CLAIMS = {"m01": {"kind": "band", "lo": 1.0, "hi": 4.0}, "m02": {"kind": "at_least", "lo": 0.0},
            "m03": {"kind": "at_most", "hi": 0.0}, "m04": {"kind": "at_least", "lo": 0.0},
            "m05": {"kind": "at_most", "hi": 0.05}, "m06": {"kind": "at_most", "hi": 0.05},
            "m07": {"kind": "band", "lo": -0.03, "hi": 0.03},
            **{f"m{i:02d}": {"kind": "nonzero"} for i in range(8, 18)}}


# the second implementation (interface sections 6-8) ---------------------------------------------------------------------
def ref_rng(parts) -> np.random.Generator:
    """6.1: SeedSequence([20261016, crc32(str(p_1)), ...])."""
    return np.random.default_rng(np.random.SeedSequence([SEED, *[zlib.crc32(str(p).encode("utf-8")) for p in parts]]))


def ref_W(unit_instance, B: int, parts) -> np.ndarray:
    """6.2: groups by instance in first-appearance order; per replicate, the groups drawn (none drawn when one), then
    within each drawn group its units."""
    groups: dict = {}
    for i, lab in enumerate(unit_instance):
        groups.setdefault(lab, []).append(i)
    gl = list(groups.values())
    G = ref_rng(parts)
    W = np.zeros((B, len(unit_instance)))
    for b in range(B):
        drawn = gl if len(gl) == 1 else [gl[j] for j in G.integers(0, len(gl), len(gl))]
        for grp in drawn:
            for j in G.integers(0, len(grp), len(grp)):
                W[b, grp[j]] += 1
    return W


def ref_cell_units(rows):
    """6.3, by cell: (namespace, instance_id, draw) cells numbered in first appearance; each row's unit and each unit's
    instance."""
    cells: dict = {}
    idx = []
    for r in rows:
        k = (r["namespace"], r["instance_id"], int(r["draw"]))
        cells.setdefault(k, len(cells))
        idx.append(cells[k])
    return np.array(idx, int), [k[1] for k in cells]


def ref_wmean(W: np.ndarray, v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    tot = W.sum(axis=1)
    num = W @ v if v.size else np.zeros(W.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), np.nan)


def ref_quantile(s: np.ndarray, q: float) -> float:
    """6.4's quantile on sorted values that may hold ±inf."""
    h = (s.size - 1) * q
    i = int(math.floor(h))
    f = h - i
    lo, hi = s[i], s[min(i + 1, s.size - 1)]
    if f == 0 or lo == hi or not math.isfinite(lo):
        return float(lo)
    if not math.isfinite(hi):
        return float(hi)
    return float(lo + f * (hi - lo))


class Ev:
    """A reference evidence: "boot" (point, replicates, NaN undefined, "against"), "wald" (point, se, df) or "none"
    (no point: failed or not testable)."""

    def __init__(self, kind, point=None, reps=None, se=None, df=None, mult=1, cond=None, failed=False):
        self.kind, self.se, self.df, self.mult, self.cond, self.failed = kind, se, df, mult, cond, failed
        self.point = None if point is None or not math.isfinite(point) else float(point)
        self.reps = None if reps is None else np.asarray(reps, np.float64)

    def _tails(self, x):
        nan = np.isnan(self.reps)
        ok, u = self.reps[~nan], int(nan.sum())
        return int((ok <= x).sum()) + u, int((ok >= x).sum()) + u, self.reps.size

    def pg(self, x):
        if self.kind == "boot":
            le, _, B = self._tails(x)
            return min(1.0, (1 + le) / (B + 1))
        return 1.0 - self._cdf((self.point - x) / self.se)

    def pl(self, x):
        if self.kind == "boot":
            _, ge, B = self._tails(x)
            return min(1.0, (1 + ge) / (B + 1))
        return self._cdf((self.point - x) / self.se)

    def _cdf(self, z):
        return float(stats.norm.cdf(z) if self.df is None else stats.t.cdf(z, self.df))

    def interval(self, level):
        if self.kind == "boot":
            if self.reps.size == 0:
                return -math.inf, math.inf
            q = (1 - level) / 2
            nan = np.isnan(self.reps)
            return (ref_quantile(np.sort(np.where(nan, -np.inf, self.reps)), q),
                    ref_quantile(np.sort(np.where(nan, np.inf, self.reps)), 1 - q))
        if self.kind == "none" or self.point is None:
            return -math.inf, math.inf
        ppf = stats.norm.ppf if self.df is None else (lambda p: stats.t.ppf(p, self.df))
        h = float(ppf(1 - (1 - level) / 2)) * self.se
        return self.point - h, self.point + h


def p_single(ev: Ev, c: dict) -> float:
    if ev.point is None:
        return 1.0
    if c["kind"] == "band":
        return max(ev.pg(c["lo"]), ev.pl(c["hi"]))
    if c["kind"] == "at_least":
        return ev.pg(c["lo"])
    if c["kind"] == "at_most":
        return ev.pl(c["hi"])
    if c.get("side") == "positive":
        return min(1.0, 2 * ev.pg(0.0))
    if c.get("side") == "negative":
        return min(1.0, 2 * ev.pl(0.0))
    return min(1.0, 2 * min(ev.pg(0.0), ev.pl(0.0)))


def p_of(ev: Ev, c: dict) -> float:
    s = p_single(ev, c)
    return s if ev.mult == 1 else min(1.0, ev.mult * s)


def level_of(ev: Ev, c: dict, a: float) -> float:
    a = a / ev.mult
    return 1 - a if c["kind"] == "nonzero" else 1 - 2 * a


def check(ev: Ev, c: dict, a: float) -> bool:
    if ev.point is None:
        return False
    lo, hi = ev.interval(level_of(ev, c, a))
    k = c["kind"]
    if k == "band":
        return c["lo"] < lo and hi < c["hi"]
    if k == "at_least":
        return c["lo"] < lo
    if k == "at_most":
        return hi < c["hi"]
    if c.get("side") == "positive":
        return lo > 0
    if c.get("side") == "negative":
        return hi < 0
    return lo > 0 or hi < 0


def point_ok(ev: Ev, c: dict) -> bool:
    if ev.point is None:
        return False
    v = ev.point if ev.cond is None else ev.cond
    return c.get("point_at_least") is None or v >= c["point_at_least"]


def ref_holm(evs: list, claims: list, alpha: float = ALPHA) -> list[dict]:
    """6.7: a stable order by p, step levels α/(m − j), the first failed check stops the rest, p_holm a running
    max."""
    m = len(evs)
    ps = [p_of(e, c) for e, c in zip(evs, claims)]
    order = sorted(range(m), key=lambda i: (ps[i], i))
    out: list = [None] * m
    stopped, run = False, 0.0
    for j, i in enumerate(order):
        a = alpha / (m - j)
        run = max(run, min(1.0, (m - j) * ps[i]))
        chk = check(evs[i], claims[i], a)
        rej = (not stopped) and chk
        out[i] = {"p": ps[i], "p_holm": run, "rank": j, "step_alpha": a,
                  "interval_level": level_of(evs[i], claims[i], a),
                  "interval": evs[i].interval(level_of(evs[i], claims[i], a)), "interval_check": chk,
                  "holm_stopped": stopped, "rejected": rej, "point_ok": point_ok(evs[i], claims[i]),
                  "passed": rej and point_ok(evs[i], claims[i])}
        stopped = stopped or not rej
    return out


def ref_status(boot: Ev, mixed: Ev | None, rb: dict, rm: dict) -> str:
    """6.7's statuses, in their order of precedence."""
    if any(e is not None and not e.failed and e.point is None for e in (boot, mixed)):
        return "not supported (not testable)"
    if mixed is None:
        return ("supported" if rb["passed"] else "not supported") + " (bootstrap only)"
    if mixed.failed:
        return "not supported (mixed model failed)"
    if rb["passed"] and rm["passed"]:
        return "supported"
    if rb["passed"] or rm["passed"]:
        other, run = (rm, "mixed-model") if rb["passed"] else (rb, "bootstrap")
        if other["holm_stopped"] and other["interval_check"] and other["point_ok"]:
            return f"not supported (Holm stopped in the {run} run)"
        return "not supported (methods disagree)"
    return "not supported"


def ref_bh(ps: list, q: float = Q) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: (ps[i], i))
    adj, run = [None] * m, 1.0
    for j in range(m - 1, -1, -1):
        i = order[j]
        run = min(run, min(1.0, m * ps[i] / (j + 1)))
        adj[i] = run
    return adj


def close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)


def _end(v):
    return None if v is None or not math.isfinite(v) else float(v)


def assert_summary(s: dict, ev: Ev, c: dict, what: str) -> None:
    """A runner evidence summary against the reference evidence: point, p, the 95% and 90% intervals, the undefined
    share (bootstrap)."""
    assert close(s["point"], ev.point), (what, s["point"], ev.point)
    assert close(s["p"], p_of(ev, c)), (what, s["p"], p_of(ev, c))
    for lv, key in ((0.95, "ci95"), (0.90, "ci90")):
        lo, hi = ev.interval(lv)
        assert close(s[key][0], _end(lo)) and close(s[key][1], _end(hi)), (what, key, s[key], (lo, hi))
    if ev.kind == "boot":
        assert close(s["undefined_share"], float(np.isnan(ev.reps).mean()) if ev.reps.size else None), what


# statistics by hand (interface sections 7 and 8) --------------------------------------------------------------------
def boot_mean(rows, value, parts, B):
    u, inst = ref_cell_units(rows)
    v = np.array([r[value] for r in rows], np.float64)
    if not rows:
        return Ev("boot", None, np.full(B, np.nan))
    return Ev("boot", float(v.mean()), ref_wmean(ref_W(inst, B, parts)[:, u], v))


def boot_paired(rows_a, rows_b, value, coef, parts, B):
    """7.3/8: the shared (namespace, instance, draw, n) cells in side a's order, d = a − coef·b, units by cell."""
    by = {(r["namespace"], r["instance_id"], int(r["draw"]), int(r["n_val"])): r for r in rows_b}
    pairs = [(ra, by[k]) for ra in rows_a
             if (k := (ra["namespace"], ra["instance_id"], int(ra["draw"]), int(ra["n_val"]))) in by]
    if not pairs:
        return Ev("boot", None, np.full(B, np.nan)), 0
    d = np.array([ra[value] - coef * rb[value] for ra, rb in pairs], np.float64)
    u, inst = ref_cell_units([ra for ra, _ in pairs])
    return Ev("boot", float(d.mean()), ref_wmean(ref_W(inst, B, parts)[:, u], d)), len(pairs)


def r12(x):
    return np.round(np.asarray(x, np.float64), 12)


def boot_h3(rp, stratum, cands):
    """7.4/7.5: rounded candidates, the lowest defined (a tie to the earlier) in each replicate and at the point,
    θ = round(−best) + 0."""
    R = np.vstack([r12(rp.reps(stratum, g, "matched_dfpr")) for g in cands])
    P = np.array([np.nan if rp.point(stratum, g, "matched_dfpr") is None else
                  float(r12(rp.point(stratum, g, "matched_dfpr"))) for g in cands])

    def best(col):
        out = math.nan
        for v in col:
            if not math.isnan(v) and (math.isnan(out) or v < out):
                out = v
        return out

    theta = np.array([float(r12(-best(R[:, b]))) + 0.0 if not math.isnan(best(R[:, b])) else math.nan
                      for b in range(R.shape[1])])
    bp = best(P)
    return Ev("boot", None if math.isnan(bp) else float(r12(-bp)) + 0.0, theta)


def boot_tau(rs, rr):
    """7.7: τ-b of the six rounded points per stratum, its mean rounded; per replicate the same on the first B."""
    B = min(int(rs.index["B"]), int(rr.index["B"]))
    per, reps = [], np.zeros((2, B))
    for j, st in enumerate(("n=200", "n=2000")):
        xs = np.vstack([r12(rs.reps(st, g, "matched_dfpr")[:B]) for g in TAU_GATES])
        ys = np.vstack([r12(rr.reps(st, g, "matched_dfpr")[:B]) for g in TAU_GATES])
        for b in range(B):
            if np.isnan(xs[:, b]).any() or np.isnan(ys[:, b]).any():
                reps[j, b] = np.nan
            else:
                with np.errstate(all="ignore"):
                    reps[j, b] = stats.kendalltau(xs[:, b], ys[:, b], variant="b").statistic
        px = r12([rs.point(st, g, "matched_dfpr") for g in TAU_GATES])
        py = r12([rr.point(st, g, "matched_dfpr") for g in TAU_GATES])
        per.append(stats.kendalltau(px, py, variant="b").statistic)
    theta = r12(reps.mean(axis=0)) + 0.0
    point = float(r12(sum(per) / 2)) + 0.0 if all(math.isfinite(t) for t in per) else None
    return Ev("boot", point, theta)


def boot_h4(rr, gate):
    """7.8's export route: 1 − FPR_gate/FPR_greedy in the pooled stratum."""
    g = np.asarray(rr.reps("pooled", gate, "native_fpr"), np.float64)
    r = np.asarray(rr.reps("pooled", "greedy", "native_fpr"), np.float64)
    ok = np.isfinite(g) & np.isfinite(r) & (r > 0)
    reps = np.where(ok, 1.0 - g / np.where(ok, r, 1.0), np.nan)
    pg, pr = rr.point("pooled", gate, "native_fpr"), rr.point("pooled", "greedy", "native_fpr")
    point = 1.0 - pg / pr if pg is not None and pr is not None and pr > 0 else None
    return Ev("boot", point, reps)


def ref_logk(lines, B):
    """Member 2: per K = 300 loop the least-squares slope of O_SU at K = 10, 30, 100, 300 on ln K; units by cell."""
    ks = (10, 30, 100, 300)
    x = np.log(np.array(ks, np.float64))
    c = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    rows, slopes = [], []
    for ln in lines:
        if ln.get("K") != 300:
            continue
        vals = []
        for k in ks:
            got = inf.reads([ln], k)
            if not got:
                break
            vals.append(got[0]["O_SU"])
        else:
            rows.append(inf.reads([ln], 300)[0])
            slopes.append(float((np.array([vals]) @ c)[0]))
    if not rows:
        return Ev("none")
    u, inst = ref_cell_units(rows)
    s = np.array(slopes)
    return Ev("boot", float(s.mean()), ref_wmean(ref_W(inst, B, ("inference", "h1-logk"))[:, u], s))


def ref_fpr_counts(raw: Path, run_id: str, loop_id: str) -> tuple[int, int]:
    """8's online FPR: accepted edits by the read at K = 100 (k ≤ 100 when 100 ≤ the last k), resolved, false."""
    recs = sorted((json.loads(x) for x in (raw / run_id / "loops" / loop_id / "proposals.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()), key=lambda r: r["a"])
    assert recs[0]["a"] == 0
    done = [r for r in recs if r["k"] <= 100] if 100 <= recs[-1]["k"] else recs
    acc = [r for r in done if r["a"] > 0 and r["status"] == "valid" and r["accepted"] is True]
    res = [r for r in acc if r.get("label_status") == "resolved" and isinstance(r.get("label"), bool)]
    return len(res), sum(r["label"] is False for r in res)


def ref_online(raw, gated, greedy, ns, label, B):
    by = {(r["namespace"], r["instance_id"], int(r["draw"]), int(r["n_val"])): r for r in greedy}
    shared = [(ra, by[k]) for ra in gated
              if (k := (ra["namespace"], ra["instance_id"], int(ra["draw"]), int(ra["n_val"]))) in by]
    shared.sort(key=lambda p: (str(p[0]["instance_id"]), str(p[0]["namespace"]), int(p[0]["draw"])))
    use, d = [], []
    for ra, rb in shared:
        fa = ref_fpr_counts(raw, ra["run_id"], ra["loop_id"])
        fb = ref_fpr_counts(raw, rb["run_id"], rb["loop_id"])
        ok = fa[0] > 0 and fb[0] > 0
        use.append(ok)
        d.append(fa[1] / fa[0] - fb[1] / fb[0] if ok else 0.0)
    if not shared:
        return Ev("boot", None, np.full(B, np.nan)), []
    use, d = np.array(use, bool), np.array(d)
    inst = [ra["instance_id"] for ra, _ in shared]
    W = ref_W(inst, B, ("inference", "online-fpr", ns, label)) * use
    return Ev("boot", float(d[use].mean()) if use.any() else None, ref_wmean(W, d)), inst


# the dry run ------------------------------------------------------------------------------------------------------------
def _run(args, out_root, **patches):
    """g3_runner.main in-process, its console captured, its output root a temporary folder."""
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gr, "OUT_ROOT", out_root)
        for k, v in patches.items():
            mp.setattr(gr, k, v)
        with contextlib.redirect_stdout(buf):
            code = gr.main(args)
    return code, buf.getvalue().splitlines()


def _dry_args(root: Path, run_id: str, h1h2: Path, sha: str, B=B_DRY):
    return ["run", "--run-id", run_id, "--synthetic-root", str(root), "--h1h2", str(h1h2), "--h1h2-sha256", sha,
            "--bootstrap", str(B)]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3runner") / "root"
    m = gs.generate(root, profile="small", B=B_DRY, h1h2_run_id=RUN_ID)
    return root, m


@pytest.fixture(scope="module")
def dry(synth, tmp_path_factory):
    from gates import evaluate as gev

    root, m = synth
    out_root = tmp_path_factory.mktemp("g3out")
    code, lines = _run(_dry_args(root, RUN_ID, root / "h1h2_g3.json", m["h1h2_g3.json"]["sha256"]), out_root)
    out = out_root / RUN_ID
    rl = json.loads((root / "runlist.json").read_text(encoding="utf-8"))
    loops = gr.Loops(root / "raw", root / "committed", rl["excluded"])
    S = {n: loops.select(n, rl["selections"][n]) for n in gr.SELECTIONS}
    rows = {n: gr.rows_of(S[n].lines, 100, n) for n in gr.SELECTIONS if n != "k300"}
    return {"root": root, "m": m, "code": code, "lines": lines, "out": out, "rl": rl, "S": S, "rows": rows,
            "g3": json.loads((out / "g3.json").read_text(encoding="utf-8")) if (out / "g3.json").exists() else None,
            "inputs": json.loads((out / "inputs.json").read_text(encoding="utf-8")) if (out / "inputs.json").exists()
            else None,
            "meta": json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").exists()
            else None,
            "h1h2": json.loads((root / "h1h2_g3.json").read_text(encoding="utf-8")),
            "rp_scm": gev.read_replicates(root / "eval-scm" / "replicates"),
            "rp_real": gev.read_replicates(root / "eval-real" / "replicates"),
            "top2": json.loads((root / "top2.json").read_text(encoding="utf-8"))}


def test_the_dry_run_prints_only_the_fixed_lines(dry):
    assert dry["code"] == 0, dry["lines"]
    from analysis import g3_b6

    want = [f"{g3_b6.LINES[c]}: true" for c in g3_b6.CONDITIONS] + ["h1h2 checks true: null",
                                                                     "h4 routes agree: true"]
    assert dry["lines"][:5] == want
    shas = dry["lines"][5:8]
    for name, line in zip(("g3.json", "inputs.json", "meta.json"), shas):
        assert line == f"{name} sha256: {gr._sha_file(dry['out'] / name)}"
    assert dry["lines"][8:] == ["done"]
    assert not (dry["out"] / "errors.txt").exists() or "Traceback" not in (dry["out"] / "errors.txt").read_text(
        encoding="utf-8")


def test_the_outputs_have_interface_5_3s_shape(dry):
    g3, inputs, meta = dry["g3"], dry["inputs"], dry["meta"]
    assert g3["format"] == "bottomless-g3-results-v1" and g3["run_id"] == RUN_ID and g3["synthetic"] is True
    assert g3["family"] == list(gr.FAMILY) and g3["members_order"] == list(gr.MEMBERS)
    assert [t["name"] for t in g3["primary"]["tests"]] == list(gr.FAMILY)
    assert [m["name"] for m in g3["primary"]["members"]] == list(gr.MEMBERS)
    assert [m["member"] for m in g3["primary"]["members"]] == list(range(1, 18))
    assert g3["seed_labels"] == {m: f"g3-{m}" for m in ("m04", "m08", "m09", "m10", "m11", "m12", "m13", "m14",
                                                        "m15", "m16", "m17")}
    assert g3["b6_stop_conditions"] == {"run_id_list_unchanged": True, "no_pending_loop_became_done": True,
                                        "ranked_rows_unchanged": True}
    assert g3["h4_routes_agree"] is True and set(g3["not_done"]) == set(gr.SELECTIONS)
    tau = next(t for t in g3["primary"]["tests"] if t["name"] == "tau")
    assert tau["mixed"] is None and tau["status"].endswith("(bootstrap only)") or "not testable" in tau["status"]
    sens = g3["sensitivity"]
    assert sens["without_replacements"] == {"same_as_primary": True}
    wt = sens["without_truncated_loops"]
    assert wt["holm_run"] is False and wt["bh_run"] is False
    assert set(wt["not_computed"]) == {"h3_n200", "h3_n2000plus", "tau", "h4_cut", "m05", "m06", "m07"}
    assert {"e1", "e1_adjusted", "per_n"} <= set(g3["descriptive"])
    # E1 adjusted on every arm of m2-f1-grid and m2-controls, e1_adjusted's own rule leaving C2 unadjusted
    arms = {"F1/D1/K100/luna-flex", "F1/D1/K100/c3t", "F1/D1/K100/c2"}
    e1a = g3["descriptive"]["e1_adjusted"]
    assert set(e1a["arms_given"]) == arms and e1a["unadjusted_only"] == ["F1/D1/K100/c2"]
    assert set(g3["descriptive"]["e1"]["arms"]) == arms
    # inputs.json: exactly interface 15.1 item 1's keys; each copy's sha256 from its bytes (15.3 item 1)
    assert sorted(inputs) == sorted(["experiment", "run_id", "synthetic", "prereg_version", "runlist", "real_eval",
                                     "top2", "h1h2", "exports", "design_configs", "b6_loop_list_sha256", "current",
                                     "raw_root", "committed_root", "B", "seed_labels"])
    assert inputs["experiment"] == "g3" and inputs["synthetic"] is True and inputs["prereg_version"] == \
        gr.AMENDED_PREREG and inputs["h1h2"]["h1h2_commit"] is None
    for side in ("scm", "real"):
        E = inputs["exports"][side]
        assert sorted(E) == sorted(["run_id", "out_dir", "replicates_dir", "meta_sha256", "summary_sha256",
                                    "replicates_json_sha256", "fingerprint", "B", "prereg_sha256", "input_runs",
                                    "copies"])
        assert E["B"] == B_DRY and E["prereg_sha256"] == gr.AMENDED_PREREG
        assert sorted(E["copies"]) == sorted(k for k in E["copies"] if k.endswith("/results.jsonl")) and E["copies"]
        for k, v in E["copies"].items():
            assert v["sha256"] == gr._sha_file(dry["root"] / "copies" / k)
    assert sorted(inputs["B"]) == ["h3_h4", "members_1_4_8_17", "members_5_7", "primary_tests", "tau"]
    assert inputs["B"]["members_5_7"] == inputs["B"]["tau"] == B_DRY and inputs["B"]["h3_h4"] == {"scm": B_DRY,
                                                                                                    "real": B_DRY}
    assert inputs["B"]["primary_tests"] == B_DRY and inputs["B"]["members_1_4_8_17"] == min(B_DRY, 2000)
    assert inputs["seed_labels"] == g3["seed_labels"] and inputs["h1h2"]["sha256"] == dry["m"]["h1h2_g3.json"][
        "sha256"]
    assert meta["exit_reason"] == "done" and meta["tokens"] == 0 and meta["cost_usd"] == 0.0
    assert meta["cpu_seconds"] > 0 and meta["wall_seconds"] > 0 and meta["dry_replacements"]
    assert meta["outputs_sha256"] == {"g3.json": gr._sha_file(dry["out"] / "g3.json"),
                                      "inputs.json": gr._sha_file(dry["out"] / "inputs.json")}
    assert meta["threads"]["env"] is not None


def _hand_tests(dry) -> dict:
    """Each primary test's bootstrap evidence by hand."""
    f, rows = dry["h1h2"], dry["rows"]
    out = {}
    for t in gr.H1H2_TESTS:
        b = f["readings"]["primary"]["tests"][t]["bootstrap"]
        out[t] = Ev("boot", b["point"], gr.array_from_json(b["replicates"]))
    out["h3_n200"] = boot_h3(dry["rp_scm"], "n=200", H3_N200)
    out["h3_n2000plus"] = boot_h3(dry["rp_scm"], "n>=2000", H3_N2000)
    f0 = [r for r in rows["f0"] if r["n_val"] == 200]
    luna200 = [r for r in rows["luna"] if r["n_val"] == 200]
    out["f0_f1"], _ = boot_paired(f0, luna200, "tgain", 0.7, ("inference", "paired", "tgain", 0.7, "f0-f1"), B_DRY)
    out["tau"] = boot_tau(dry["rp_scm"], dry["rp_real"])
    ranked = [r for r in dry["top2"]["order"] if r.get("rank") is not None and r["gate"] in TAU_GATES]
    gate = min(ranked, key=lambda r: r["rank"])["gate"]
    out["h4_cut"] = boot_h4(dry["rp_real"], gate)
    return out


def _mixed_ev(row: dict) -> Ev | None:
    m = row["mixed"]
    if m is None:
        return None
    if "failed" in m:
        return Ev("none", failed=True)
    if m.get("point") is None:
        return Ev("none")
    return Ev("wald", m["point"], se=m["se"], df=m["df"], mult=m.get("multiplicity", 1),
              cond=m.get("condition_point"))


def test_the_8_tests_and_both_holm_runs_against_the_hand_computation(dry):
    rows = {r["name"]: r for r in dry["g3"]["primary"]["tests"]}
    boots = _hand_tests(dry)
    claims = [CLAIMS[t] for t in gr.FAMILY]
    for t in gr.FAMILY:
        assert {k: v for k, v in rows[t]["claim"].items() if v is not None} == CLAIMS[t], t
        if "not_testable" in rows[t]["bootstrap"]:  # NotTestable: no point, no replicates (τ-b with no value, say)
            assert boots[t].point is None and rows[t]["bootstrap"]["p"] == 1.0, t
            boots[t] = Ev("none")
            continue
        assert_summary(rows[t]["bootstrap"], boots[t], CLAIMS[t], t)
    mixed = [_mixed_ev(rows[t]) for t in gr.FAMILY]
    hb = ref_holm([boots[t] for t in gr.FAMILY], claims)
    hm = ref_holm([m if m is not None else boots[t] for t, m in zip(gr.FAMILY, mixed)], claims)
    for i, t in enumerate(gr.FAMILY):
        for side, ref in (("bootstrap", hb[i]), ("mixed", hm[i])):
            got = rows[t][side] if rows[t][side] is not None else None
            if got is None:
                continue
            for k in ("rank", "interval_check", "holm_stopped", "rejected", "point_ok", "passed"):
                assert got[k] == ref[k], (t, side, k, got[k], ref[k])
            for k in ("p", "p_holm", "step_alpha", "interval_level"):
                assert close(got[k], ref[k]), (t, side, k, got[k], ref[k])
            assert close(got["interval"][0], _end(ref["interval"][0])) and close(got["interval"][1],
                                                                                   _end(ref["interval"][1]))
        assert rows[t]["status"] == ref_status(boots[t], mixed[i], hb[i], hm[i]), t
    # the H3 n = 200 mixed side carries its multiplicity 2; H4's its condition point (the cut)
    assert rows["h3_n200"]["mixed"].get("multiplicity", 2) == 2 or "not_testable" in rows["h3_n200"]["mixed"]
    if "condition_point" in rows["h4_cut"]["mixed"]:
        assert close(rows["h4_cut"]["mixed"]["condition_point"], boots["h4_cut"].point)


def test_the_tests_mixed_sides_are_the_frozen_fits_on_the_same_inputs(dry):
    rows = {r["name"]: r for r in dry["g3"]["primary"]["tests"]}
    f = dry["h1h2"]["readings"]["primary"]["tests"]
    for t in gr.H1H2_TESTS:
        m = f[t]["mixed"]
        if m["status"] == "fitted":
            assert close(rows[t]["mixed"]["point"], m["point"]) and close(rows[t]["mixed"]["se"], m["se"])
            assert rows[t]["mixed"]["df"] == m["df"]
        else:
            assert rows[t]["status"] == "not supported (mixed model failed)" or "not testable" in rows[t]["status"]
    f0 = [r for r in dry["rows"]["f0"] if r["n_val"] == 200]
    luna200 = [r for r in dry["rows"]["luna"] if r["n_val"] == 200]
    fit = mm.f0_f1(f0, luna200)["contrast"]
    if isinstance(fit, inf.Wald):
        assert close(rows["f0_f1"]["mixed"]["point"], fit.point) and close(rows["f0_f1"]["mixed"]["se"], fit.se)
    ex = rows["f0_f1"]["extra"]
    assert ex["n_pairs"] == len(f0) and ex["only_a"] == 0 and ex["instances"] == gs.SMALL_INSTANCES
    assert rows["h4_cut"]["extra"]["gate"] in TAU_GATES and rows["tau"]["extra"]["tau_gates"] == list(TAU_GATES)


def _hand_members(dry) -> dict:
    rows, S, raw = dry["rows"], dry["S"], dry["root"] / "raw"
    luna, luna200 = rows["luna"], [r for r in rows["luna"] if r["n_val"] == 200]
    at = lambda rs, n: [r for r in rs if r["n_val"] == n]  # noqa: E731
    out = {"m01": boot_mean(luna, "O_SU", ("inference", "mean"), B_DRY),
           "m02": ref_logk(gr.order(S["k300"].lines), B_DRY),
           "m03": boot_paired(luna200, at(rows["c2"], 200), "O_SU", 1.0, ("inference", "paired", "O_SU", 1.0),
                              B_DRY)[0],
           "m04": boot_paired(luna200, at(rows["tpe"], 200), "tgain_SU", 1.0,
                              ("inference", "paired", "tgain_SU", 1.0, "g3-m04"), B_DRY)[0],
           "m05": boot_h3(dry["rp_scm"], "n=2000", H3_N2000), "m06": boot_h3(dry["rp_scm"], "n=20000", H3_N2000)}
    rp = dry["rp_scm"]
    pair = "occam_B32&fresh_seed"
    a, b = rp.pair_point("pooled", pair, "occam_B32", "auc"), rp.pair_point("pooled", pair, "fresh_seed", "auc")
    out["m07"] = Ev("boot", None if a is None or b is None else a - b,
                    np.asarray(rp.pair_reps("pooled", pair, "occam_B32", "auc"), np.float64)
                    - np.asarray(rp.pair_reps("pooled", pair, "fresh_seed", "auc"), np.float64))
    for m, (sel, n) in {"m08": ("online_rank1", 200), "m09": ("online_rank1", 2000), "m10": ("online_rank2", 200),
                        "m11": ("online_rank2", 2000)}.items():
        out[m] = boot_paired(at(rows[sel], n), at(luna, n), "tgain_SU", 1.0,
                             ("inference", "paired", "tgain_SU", 1.0, f"g3-{m}"), B_DRY)[0]
    for m, (sel, partner, n, ns) in {"m12": ("online_rank1", "luna", 200, "scm"),
                                     "m13": ("online_rank1", "luna", 2000, "scm"),
                                     "m14": ("online_rank2", "luna", 200, "scm"),
                                     "m15": ("online_rank2", "luna", 2000, "scm"),
                                     "m16": ("real_online_rank1", "real_greedy", 200, "real"),
                                     "m17": ("real_online_rank2", "real_greedy", 200, "real")}.items():
        # interface section 16: the point and replicates rounded (np.round(x, 12) + 0.0), ref_online left unrounded
        ev = ref_online(raw, at(rows[sel], n), at(rows[partner], n), ns, f"g3-{m}", B_DRY)[0]
        out[m] = Ev("boot", None if ev.point is None else float(np.round(ev.point, 12) + 0.0),
                    np.round(ev.reps, 12) + 0.0)
    return out


def test_the_17_members_and_bh_against_the_hand_computation(dry):
    rows = {r["name"]: r for r in dry["g3"]["primary"]["members"]}
    hand = _hand_members(dry)
    for m in gr.MEMBERS:
        assert {k: v for k, v in rows[m]["claim"].items() if v is not None} == M_CLAIMS[m], m
        if hand[m].kind == "none":
            assert rows[m]["p"] == 1.0 and rows[m]["evidence"]["point"] is None, m
            continue
        assert_summary(rows[m]["evidence"], hand[m], M_CLAIMS[m], m)
    ps = [p_of(hand[m], M_CLAIMS[m]) if hand[m].kind != "none" else 1.0 for m in gr.MEMBERS]
    adj = ref_bh(ps)
    for m, p, a in zip(gr.MEMBERS, ps, adj):
        assert close(rows[m]["p"], p) and close(rows[m]["p_bh"], a), m
        ok = hand[m].kind != "none" and point_ok(hand[m], M_CLAIMS[m])
        assert rows[m]["rejected"] == (a <= Q) and rows[m]["passed"] == (a <= Q and ok), m
        assert rows[m]["q"] == Q


def test_a_real_loops_instance_is_its_dataset(dry):
    """Runbook S4: on real data a loop's instance_id is its dataset, so the online FPR's first stage resamples
    datasets (members 16-17)."""
    rr = dry["rows"]["real_online_rank1"]
    assert rr and {r["namespace"] for r in rr} == {"real"} and {r["instance_id"] for r in rr} <= set(gs.SMALL_REAL)
    gated = [r for r in rr if r["n_val"] == 200]
    greedy = [r for r in dry["rows"]["real_greedy"] if r["n_val"] == 200]
    _, inst = ref_online(dry["root"] / "raw", gated, greedy, "real", "g3-m16", B_DRY)
    assert set(inst) <= set(gs.SMALL_REAL) and len(set(inst)) == len(gs.SMALL_REAL)
    res = gr.ofpr.contrast(gr.counts_rows(gated, dry["S"]["real_online_rank1"].logs),
                           gr.counts_rows(greedy, dry["S"]["real_greedy"].logs), seed_namespace="real", B=B_DRY,
                           parts=("g3-m16",))
    assert res["instances"] == len(gs.SMALL_REAL) and res["seed_string"] == "20261016/inference/online-fpr/real/g3-m16"
    with pytest.raises(ValueError, match="seed namespace"):
        gr.ofpr.contrast(gr.counts_rows(gated, dry["S"]["real_online_rank1"].logs),
                         gr.counts_rows(greedy, dry["S"]["real_greedy"].logs), seed_namespace="scm", B=10)


# interface section 16: members 12-17's point and replicates rounded before their p-values and intervals ---------------
S16_GATED = {"arm": "G-split", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}
S16_GREEDY = {"arm": "F1", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}
# a cell's (gated, greedy) counts (n_accepted, n_resolved, n_false), named by its d = FPR_gated − FPR_greedy; "none":
# the gated loop has no resolved edit, so the cell is not usable
S16_D = {"+2/3": ((3, 3, 2), (1, 1, 0)), "-2/3": ((3, 3, 0), (3, 3, 2)), "+1/2": ((2, 2, 1), (1, 1, 0)),
         "-1/2": ((2, 2, 0), (2, 2, 1)), "0": ((2, 2, 1), (4, 4, 2)), "none": ((1, 0, 0), (2, 2, 1))}
# 13 shared cells on 5 instances (instance, draw, d): ten usable, every d of section 16, and two instances with no
# usable cell, so some replicates draw none (undefined, counted against the claim)
S16_CELLS = (("i1", 0, "+2/3"), ("i1", 1, "-2/3"), ("i1", 2, "+1/2"), ("i1", 3, "-1/2"), ("i1", 4, "0"),
             ("i2", 0, "+2/3"), ("i2", 1, "-1/2"), ("i2", 2, "none"), ("i3", 0, "+1/2"), ("i3", 1, "-2/3"),
             ("i3", 2, "+2/3"), ("i4", 0, "none"), ("i5", 0, "none"))
S16_B, S16_LABEL = 2000, "g3-m12"


def s16_rows() -> tuple[list[dict], list[dict]]:
    """The gated and greedy per-loop count rows (``counts_rows``' form) of the hand-built member, at n = 200."""
    def row(setting, inst, draw, counts):
        acc, res, false = counts
        return {**setting, "namespace": "main", "instance_id": inst, "draw": draw, "n_val": 200, "K": 100,
                "loop_id": f"{setting['arm']}-{inst}-{draw}", "n_accepted": acc, "n_resolved": res,
                "n_false": false}

    return ([row(S16_GATED, i, d, S16_D[k][0]) for i, d, k in S16_CELLS],
            [row(S16_GREEDY, i, d, S16_D[k][1]) for i, d, k in S16_CELLS])


def s16_exact(B: int = S16_B):
    """The hand-built member in exact rational arithmetic (``fractions.Fraction``), written here from interface
    sections 6.2-6.6 and 8: the cells sorted by (instance, namespace, draw), each its own unit; d = n_false/n_resolved
    of the gated loop minus the greedy's, usable when both have a resolved edit; 6.2's weights (``ref_W``); replicate
    b = Σ w·use·d / Σ w·use, None when no usable cell is drawn; the point the mean of d over the usable cells; the
    two-sided p, min(1, 2·min(p_greater(0), p_less(0))), an exact 0 counting in both tails and a None in both.
    Returns (W, the replicates, the point, p)."""
    cells = sorted(S16_CELLS, key=lambda c: (str(c[0]), "main", int(c[1])))
    W = ref_W([c[0] for c in cells], B, ("inference", "online-fpr", "scm", S16_LABEL))
    d = []
    for _, _, k in cells:
        (_, g_res, g_false), (_, r_res, r_false) = S16_D[k]
        d.append(Fraction(g_false, g_res) - Fraction(r_false, r_res) if g_res and r_res else None)
    reps = []
    for b in range(B):
        num = sum((int(W[b, j]) * dj for j, dj in enumerate(d) if dj is not None), Fraction(0))
        tot = sum(int(W[b, j]) for j, dj in enumerate(d) if dj is not None)
        reps.append(num / tot if tot else None)
    usable = [dj for dj in d if dj is not None]
    point = sum(usable, Fraction(0)) / len(usable)
    U = sum(r is None for r in reps)
    le = sum(r is not None and r <= 0 for r in reps) + U
    ge = sum(r is not None and r >= 0 for r in reps) + U
    p = min(Fraction(1), 2 * min(Fraction(1 + le, B + 1), Fraction(1 + ge, B + 1)))
    return W, reps, point, p


def test_section_16_an_online_fpr_members_p_is_the_exact_rational_one():
    """Interface section 16: a member of 12-17 on a hand-built fixture whose cells' d are ±2/3, ±1/2 and 0, so many
    replicates are exactly 0: its p equals the p computed in exact rational arithmetic from the same weights; each
    rounded replicate has the exact one's sign (an exact 0 is 0.0, never −0.0; an undefined one is NaN); the point is
    the rounded exact point; the intervals move by no more than the rounding (5e-13)."""
    gated, greedy = s16_rows()
    W, exact, point, p = s16_exact()
    claim, ev, extra, res = gr.fpr_member(gated, greedy, "scm", S16_B, S16_LABEL)
    assert {c["d"] for c in res["cells"] if c["usable"]} == {2 / 3, -2 / 3, 1 / 2, -1 / 2, 0.0}
    assert np.array_equal(res["_W"], W)  # the same weights (interface 6.2, written here)
    assert claim == inf.nonzero() and ev.undefined == "against" and ev.B == S16_B
    assert extra == {"shared_cells": 13, "usable_cells": 10, "instances": 5, "only_a": 0, "only_b": 0}
    n_zero, n_none = sum(r == 0 for r in exact if r is not None), sum(r is None for r in exact)
    assert n_zero > 0 and n_none > 0  # the fixture has exact ties at 0 and undefined replicates
    for b, r in enumerate(exact):
        v = ev.reps[b]
        if r is None:
            assert np.isnan(v), b
        elif r == 0:
            assert v == 0.0 and not np.signbit(v), (b, v)
        else:
            assert (v > 0) == (r > 0) and v != 0.0, (b, v, r)
    assert ev.p(claim) == float(p) and ev.summary(claim)["p"] == float(p)
    assert ev.point == float(np.round(float(point), 12))
    s = ev.summary(claim)
    assert s["undefined"] == n_none and s["undefined_share"] == n_none / S16_B
    raw = res["contrast"]
    zero = np.array([r is not None and r == 0 for r in exact])
    assert np.any(raw.reps[zero] != 0.0)  # the fixture exercises the bug: some exact 0 is off 0.0 before the rounding
    for lv in (0.90, 0.95):
        for a, b in zip(ev.interval(lv), raw.interval(lv)):
            assert (a == b) if not (math.isfinite(a) and math.isfinite(b)) else abs(a - b) <= 5e-13, (lv, a, b)


def test_section_16_the_p_is_unchanged_in_the_other_memory_layout(monkeypatch):
    """Interface section 16: the hand-built member with its weight matrix given to the weighted mean
    (``inference._wmean``, where the replicates are summed) in C order and in Fortran order: the rounded replicates are
    the same, NaN for NaN, and the p and the whole summary are the same and the exact rational p. And the rounding
    itself: ±1e-17 where the exact value is 0 becomes 0.0 (never −0.0), NaN stays NaN, a missing point stays None."""
    gated, greedy = s16_rows()
    _, _, _, p = s16_exact()
    wmean = inf._wmean
    got = {}
    for name, layout in (("C", np.ascontiguousarray), ("F", np.asfortranarray)):
        seen: list = []

        def given(W, v, layout=layout, seen=seen):
            W = layout(W)
            seen.append((W.flags.c_contiguous, W.flags.f_contiguous))
            return wmean(W, v)

        monkeypatch.setattr(inf, "_wmean", given)
        got[name] = gr.fpr_member(gated, greedy, "scm", S16_B, S16_LABEL)
        monkeypatch.undo()
        assert seen == [(name == "C", name == "F")], (name, seen)  # the member's one sum, in that layout
    (cc, ec, _, _), (cf, ef, _, _) = got["C"], got["F"]
    # the fixture exercises the bug: the unrounded replicates differ between the two layouts
    assert not np.array_equal(got["C"][3]["contrast"].reps, got["F"][3]["contrast"].reps, equal_nan=True)
    assert np.array_equal(ec.reps, ef.reps, equal_nan=True) and np.array_equal(np.signbit(ec.reps),
                                                                                np.signbit(ef.reps))
    assert ec.p(cc) == ef.p(cf) == float(p)
    assert ec.summary(cc) == ef.summary(cf)
    x = gr.r12_zero(np.array([1e-17, -1e-17, -0.0, np.nan, 2 / 3, -2 / 3]))
    assert np.array_equal(x, [0.0, 0.0, 0.0, np.nan, 0.666666666667, -0.666666666667], equal_nan=True)
    assert not np.signbit(x[:3]).any()
    assert gr.r12_zero(None) is None and gr.r12_zero(-1e-17) == 0.0 and math.copysign(1.0, gr.r12_zero(-1e-17)) > 0
    ev = inf.Boot(gr.r12_zero(1 / 15), gr.r12_zero(np.array([-1e-17, 1e-17, np.nan, 0.5])), undefined="against")
    assert ev.p_greater(0.0) == 4 / 5 and ev.p_less(0.0) == 1.0  # both ties at 0 and the undefined one in each tail


# Holm's statuses, the tie order and BH on constructed families ------------------------------------------------------
def _wald(point, se=0.01, df=11.0, mult=1, cond=None):
    return inf.Wald(point, se, df, condition_point=cond, multiplicity=mult)


def _family(overrides: dict) -> list[inf.Test]:
    """Eight tests of the family's names and claims, each passing on both methods unless overridden."""
    claims = {"h1_slope": inf.band(-0.65, -0.35), "h2_share": inf.at_least(0.0), "tpe_contrast": inf.band(-0.5, 0.5),
              "h3_n200": inf.at_least(0.05), "h3_n2000plus": inf.at_most(0.05), "f0_f1": inf.at_least(0.0),
              "tau": inf.at_least(0.5), "h4_cut": inf.H4_CUT}
    good = {"h1_slope": -0.5, "h2_share": 0.2, "tpe_contrast": 0.0, "h3_n200": 0.2, "h3_n2000plus": -0.1,
            "f0_f1": 0.3, "tau": 0.9, "h4_cut": 0.5}
    out = []
    for t in gr.FAMILY:
        boot, mixed = overrides.get(t, (None, None))
        boot = boot if boot is not None else _wald(good[t], cond=good[t] if t == "h4_cut" else None)
        mixed = mixed if mixed is not None else (None if t == "tau" else _wald(good[t],
                                                                              cond=good[t] if t == "h4_cut" else None))
        if mixed == "none":
            mixed = None
        out.append(inf.Test(t, claims[t], boot, mixed))
    return out


def _ref_ev(e):
    if e is None:
        return None
    if isinstance(e, inf.MixedFailed):
        return Ev("none", failed=True)
    if e.point is None:
        return Ev("none")
    return Ev("wald", e.point, se=e.se, df=e.df, mult=e.multiplicity, cond=e.condition_point)


def _claim_dict(c: inf.Claim) -> dict:
    return {k: v for k, v in c.__dict__.items() if v is not None}


@pytest.mark.parametrize("case,overrides,want", [
    ("supported", {}, {t: "supported" for t in gr.FAMILY if t != "tau"} | {"tau": "supported (bootstrap only)"}),
    ("methods disagree", {"f0_f1": (None, _wald(0.001, se=0.01))}, {"f0_f1": "not supported (methods disagree)"}),
    # h2's mixed side (z = 2.0, p about 0.035) fails its own check at rank 6 (α = 0.025); f0's (z = 1.9, p about
    # 0.042) ranks after it and passes its own check at α = 0.05, so its mixed run had stopped before it
    ("Holm stopped", {"h2_share": (None, _wald(0.02, se=0.01)), "f0_f1": (None, _wald(0.019, se=0.01))},
     {"h2_share": "not supported (methods disagree)", "f0_f1": "not supported (Holm stopped in the mixed-model run)"}),
    ("mixed failed", {"tpe_contrast": (None, inf.MixedFailed("the fit did not converge"))},
     {"tpe_contrast": "not supported (mixed model failed)"}),
    ("not testable", {"h4_cut": (inf.NotTestable("no gate"), inf.NotTestable("no gate"))},
     {"h4_cut": "not supported (not testable)"}),
    ("bootstrap only", {"tau": (_wald(0.6, se=0.2), "none")}, {"tau": "not supported (bootstrap only)"}),
])
def test_holms_statuses(case, overrides, want):
    fam = _family(overrides)
    rows = gr.test_rows(inf.decide(fam), {t.name: {"case": case} for t in fam})
    claims = [_claim_dict(t.claim) for t in fam]
    boots, mixed = [_ref_ev(t.boot) for t in fam], [_ref_ev(t.mixed) for t in fam]
    hb = ref_holm(boots, claims)
    hm = ref_holm([m if m is not None else b for b, m in zip(boots, mixed)], claims)
    for i, (t, r) in enumerate(zip(fam, rows)):
        assert r["status"] == ref_status(boots[i], mixed[i], hb[i], hm[i]), (case, t.name)
        assert r["extra"] == {"case": case}
        if t.name in want:
            assert r["status"] == want[t.name], (case, t.name, r["status"])


def test_the_familys_order_breaks_holms_ties():
    fam = [inf.Test(t, inf.at_least(0.0), _wald(0.5), _wald(0.5)) for t in gr.FAMILY]
    rows = inf.decide(fam)
    assert [r["bootstrap"]["rank"] for r in rows] == list(range(8))
    assert [r["mixed"]["rank"] for r in rows] == list(range(8))


def test_bh_with_members_of_no_data_at_p_1():
    rng = np.random.default_rng(3)
    members = []
    for i, m in enumerate(gr.MEMBERS):
        if m == "m02":
            members.append((m, inf.at_least(0.0), inf.NotTestable("no data")))
        elif m in ("m16", "m17"):
            members.append((m, inf.nonzero(), inf.Boot(None, np.full(50, np.nan))))
        else:
            members.append((m, inf.at_least(0.0), inf.Boot(0.1 * i, 0.1 * i + 0.3 * rng.standard_normal(50))))
    rows = gr.member_rows(inf.bh_decide(members), {m: {"i": i} for i, (m, _, _) in enumerate(members)})
    ps = [r["p"] for r in rows]
    assert ps[1] == 1.0 and ps[15] == 1.0 and ps[16] == 1.0
    assert all(close(r["p_bh"], a) for r, a in zip(rows, ref_bh(ps)))
    assert [r["member"] for r in rows] == list(range(1, 18)) and rows[3]["extra"] == {"i": 3}


def test_a_member_with_no_data_enters_at_p_1(dry):
    S = dict(dry["S"])
    S["online_rank1"] = gr.Selected("online_rank1", S["online_rank1"].sel, [], {}, [])
    lm = gr.loop_members(S, lambda _ln: True, B_DRY, guarded=False)
    for m in ("m08", "m09", "m12", "m13"):
        claim, ev = lm[m][0], lm[m][1]
        assert ev.point is None and ev.p(claim) == 1.0, m
    assert lm["m10"][1].point is not None


# the H1/H2 file ---------------------------------------------------------------------------------------------------------
def _real_form(obj: dict, commit="a" * 40) -> dict:
    o = json.loads(json.dumps(obj))
    o.update(synthetic=False, checks={"replicates_match_g2": True, "points_match_g2": True}, commit=commit,
             prereg_route=gr.ROUTE_AMENDED, prereg_sha256=gr.AMENDED_PREREG)
    return o


def _problems(o, **kw):
    args = dict(run_id=RUN_ID, B=B_DRY, dry=False, prereg_version=gr.AMENDED_PREREG, commit="a" * 40,
                h1h2_commit=None)
    args.update(kw)
    return gr.h1h2_file_problems(o, **args)


def test_the_h1h2_files_refusals_and_its_acceptance_under_the_fallback(dry):
    base = _real_form(dry["h1h2"])
    assert _problems(base) == []
    o = json.loads(json.dumps(base))
    o["checks"]["points_match_g2"] = False
    assert any("points_match_g2" in p for p in _problems(o))
    o = json.loads(json.dumps(base))
    reps = o["readings"]["primary"]["tests"]["h2_share"]["bootstrap"]["replicates"]
    i = next(j for j, v in enumerate(reps) if v is not None)
    reps[i] = reps[i] + 1e-6
    assert any("replicates' sha256" in p for p in _problems(o))
    assert any("run_id" in p for p in _problems(dict(base, run_id="another-run")))
    assert any("commit" in p for p in _problems(base, commit="b" * 40))
    frozen = dict(base, prereg_route=gr.ROUTE_FROZEN, prereg_sha256=gr.FROZEN_PREREG)
    assert any("PREREG route" in p for p in _problems(frozen))
    # under the approved fallback: the commit passed as --h1h2-commit, route frozen, the frozen PREREG
    fb = dict(frozen, commit="c" * 40)
    assert _problems(fb, h1h2_commit="c" * 40) == []
    assert any("--h1h2-commit" in p for p in _problems(fb, h1h2_commit="d" * 40))
    assert any("fallback" in p for p in _problems(dict(fb, prereg_route=gr.ROUTE_AMENDED), h1h2_commit="c" * 40))
    assert any("B " in p for p in _problems(base, B=B_DRY + 1))
    assert any("synthetic" in p for p in _problems(dict(base, synthetic=True)))
    # a dry run accepts null checks and does not read the commit or route
    assert _problems(dict(base, synthetic=True, checks={"replicates_match_g2": None, "points_match_g2": None},
                          commit=None, prereg_route=None), dry=True) == []


def test_a_fitted_mixed_blocks_df_is_a_number_of_at_least_1(dry):
    """Review point 6: a fitted H1/H2 mixed block's df is a number of at least 1 (every mixed model's t reference on
    instances − 1 df, interface 6.5), outside the sensitivity reading, where null is still taken."""
    base = _real_form(dry["h1h2"])
    tests = base["readings"]["primary"]["tests"]
    fitted = [t for t in gr.H1H2_TESTS if tests[t]["mixed"]["status"] == "fitted"]
    assert fitted and all(tests[t]["mixed"]["df"] >= 1 for t in fitted)
    for df in (None, 0.5, 0, True, "2", math.inf, math.nan):
        o = json.loads(json.dumps(base))
        o["readings"]["primary"]["tests"][fitted[0]]["mixed"]["df"] = df
        assert any("df" in p for p in _problems(o)), df
    wt = (base["readings"]["without_truncated_loops"].get("tests") or {}).get(fitted[0])
    if wt and wt["mixed"].get("status") == "fitted":
        o = json.loads(json.dumps(base))
        o["readings"]["without_truncated_loops"]["tests"][fitted[0]]["mixed"]["df"] = None
        assert _problems(o) == []


def test_the_run_id_lists_partners_and_its_b6_copies(dry):
    """Review points 4 and 5: each online selection's partner is the one interface 2.1 and 8 fix (luna for the SCM
    ones, real_greedy for the real ones) and every other selection's is null; ``b6.copies``' ``*/results.jsonl`` keys
    are exactly the gate runs' (a file beside them, such as the Occam decide's decisions.jsonl, is not one)."""
    rl = dry["rl"]
    assert gr.runlist_problems(rl) == []
    assert {n: s["partner"] for n, s in rl["selections"].items() if s["partner"] is not None} == gr.PARTNERS
    for name, partner in (("online_rank1", "tpe"), ("online_rank2", None), ("real_online_rank1", "luna"),
                          ("real_online_rank2", "real_online_rank1"), ("luna", "c2"), ("real_greedy", "luna")):
        o = json.loads(json.dumps(rl))
        o["selections"][name]["partner"] = partner
        assert any(p.startswith(f"selection {name}: partner") for p in gr.runlist_problems(o)), name
    assert any(not k.endswith("/results.jsonl") for k in rl["b6"]["copies"])
    more = json.loads(json.dumps(rl))
    more["b6"]["copies"]["m2-other/results.jsonl"] = "0" * 64
    less = json.loads(json.dumps(rl))
    less["b6"]["copies"].pop(sorted(k for k in less["b6"]["copies"] if k.endswith("/results.jsonl"))[0])
    for o in (more, less):
        assert any("results.jsonl keys" in p for p in gr.runlist_problems(o))


# every stop-and-ask code ---------------------------------------------------------------------------------------------
def _patched_file(tmp: Path, name: str, src: Path, change) -> Path:
    obj = json.loads(src.read_text(encoding="utf-8"))
    obj = change(obj)
    p = tmp / name
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return p


def _stop(synth, tmp_path, run_id, *, h1h2=None, syn=None, **patches):
    root, m = synth
    h1h2 = h1h2 or root / "h1h2_g3.json"
    obj = json.loads(Path(h1h2).read_text(encoding="utf-8"))
    obj["run_id"] = run_id
    hp = tmp_path / "h1h2_g3.json"
    hp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    patches = {"SYN": dict(gr.SYN, **(syn or {})), **patches}
    return _run(_dry_args(root, run_id, hp, gr._sha_file(hp)), tmp_path / "out", **patches)


def _no_home(text: str) -> bool:
    """Review point 2: the text holds no home path (``harness.runner.scrub``'s rule)."""
    home = str(Path.home())
    return home not in text and home.replace("\\", "/") not in text


def test_a_false_b6_line_stops(synth, tmp_path):
    root, _ = synth
    cur = tmp_path / "current"
    shutil.copytree(root / "current", cur)
    p = cur / "m2-judge" / "results.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows[0]["score"] = rows[0]["score"] + 0.5
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    code, lines = _stop(synth, tmp_path, "dry-b6-stop", syn={"current": str(cur)})
    assert code == 3 and lines[2].endswith(": false") and lines[-1] == "stop and ask: b6-stop-conditions"
    # review point 7: meta.json on every exit once the folder exists, its sha line before the exit line, with the exit
    # reason and no output written before it; review point 2: errors.txt scrubbed
    out = tmp_path / "out" / "dry-b6-stop"
    assert sorted(p.name for p in out.iterdir()) == ["errors.txt", "meta.json"]
    assert lines[-2] == f"meta.json sha256: {gr._sha_file(out / 'meta.json')}" and len(lines) == 5
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "stop and ask: b6-stop-conditions" and meta["outputs_sha256"] == {}
    assert meta["run_id"] == "dry-b6-stop" and meta["started_utc"] and meta["finished_utc"]
    assert meta["wall_seconds"] > 0 and meta["git_checked"] is False and "git_commit" in meta
    text = (out / "errors.txt").read_text(encoding="utf-8")
    assert "b6-stop-conditions" in text and _no_home(text)


def test_a_changed_h1h2_array_stops_and_a_wrong_sha256_is_refused(synth, tmp_path):
    root, m = synth

    def change(o):
        reps = o["readings"]["primary"]["tests"]["h1_slope"]["bootstrap"]["replicates"]
        j = next(i for i, v in enumerate(reps) if v is not None)
        reps[j] += 1e-3
        return o

    bad = _patched_file(tmp_path, "bad.json", root / "h1h2_g3.json", change)
    code, lines = _stop(synth, tmp_path, "dry-h1h2-stop", h1h2=bad)
    assert code == 3 and lines[3] == "h1h2 checks true: null" and lines[-1] == "stop and ask: h1h2-file"
    code, lines = _run(_dry_args(root, RUN_ID + "-sha", root / "h1h2_g3.json", "0" * 64), tmp_path / "o2")
    assert code == 2 and lines == ["refused: h1h2-sha256"]


@pytest.mark.parametrize("what,code_", [("replacement", "h1h2-replacement"), ("real-eval", "real-eval"),
                                        ("top2", "top2-export")])
def test_the_stops_after_b6(synth, tmp_path, what, code_):
    root, _ = synth
    syn = {}
    if what == "replacement":
        def ch(o):
            o["excluded"] = [f"{gs.CONTROLS_RUN}/main-pool-000-d0-n200-F1-D1-K100-c2"]
            return o
        syn["runlist"] = str(_patched_file(tmp_path, "runlist.json", root / "runlist.json", ch))
        # interface 15.2 item 18: a relative design config resolves under the run-id list's folder first
        shutil.copytree(root / "configs", tmp_path / "configs")
        # the real-evaluation file names the patched list's sha256, so only the replacement stops
        syn["real_eval"] = str(_patched_file(tmp_path, "real_eval.json", root / "real_eval.json",
                                             lambda o: dict(o, runlist_sha256=gr._sha_file(Path(syn["runlist"])))))
    elif what == "real-eval":
        syn["real_eval"] = str(_patched_file(tmp_path, "real_eval.json", root / "real_eval.json",
                                             lambda o: dict(o, runlist_sha256="0" * 64)))
    else:
        syn["top2"] = str(_patched_file(tmp_path, "top2.json", root / "top2.json", lambda o: dict(o, export="0" * 64)))
    code, lines = _stop(synth, tmp_path, f"dry-stop-{what}", syn=syn)
    assert code == 3 and lines[:3] == [line for line in lines[:3] if line.endswith(": true")]
    assert lines[-1] == f"stop and ask: {code_}"


@pytest.mark.parametrize("what,code_", [("real-copy", "real-evaluation"), ("real-input-runs", "real-eval"),
                                        ("export-B", "scm-evaluation")])
def test_section_15_3s_stops(synth, tmp_path, what, code_):
    """Interface 15.3 items 1-3: a real copy whose bytes are not the recorded ones, a real-evaluation file whose
    input_runs are not the real export's, an export whose B is not the runner's."""
    root, _ = synth
    syn, B = {}, B_DRY
    if what == "real-copy":
        shutil.copytree(root / "copies", tmp_path / "copies")
        p = tmp_path / "copies" / "m3-real-judge" / "results.jsonl"
        p.write_bytes(p.read_bytes() + b"\n")
        syn["copies"] = str(tmp_path / "copies")
    elif what == "real-input-runs":
        syn["real_eval"] = str(_patched_file(tmp_path, "real_eval.json", root / "real_eval.json",
                                             lambda o: dict(o, input_runs=[gs.REAL_RUN, "m3-other"])))
    else:
        B = B_DRY + 1
    obj = json.loads((root / "h1h2_g3.json").read_text(encoding="utf-8"))
    obj["run_id"] = f"dry-15-{what}"
    hp = tmp_path / "h1h2_g3.json"
    hp.write_text(json.dumps(obj), encoding="utf-8")
    code, lines = _run(_dry_args(root, f"dry-15-{what}", hp, gr._sha_file(hp), B=B), tmp_path / "out",
                       SYN=dict(gr.SYN, **syn))
    assert code == 3 and lines[-1] == f"stop and ask: {code_}", lines
    assert lines[:3] == [line for line in lines[:3] if line.endswith(": true")]


def test_a_whole_refused_sensitivity_reading_is_accepted(dry):
    """Interface 4.4 and 15.3 item 4: ``readings.without_truncated_loops`` written whole as refused counts its three
    tests as refused there."""
    obj = json.loads(json.dumps(dry["h1h2"]))
    obj["readings"]["without_truncated_loops"] = {"computed": False, "refused": "ValueError"}
    assert gr.h1h2_file_problems(obj, run_id=RUN_ID, B=B_DRY, dry=True, prereg_version=None, commit=None,
                                 h1h2_commit=None) == []
    tests = gr.h1h2_tests(obj, "without_truncated_loops")
    assert all(t.boot is None and t.mixed is None and t.refused == {"reading": "ValueError"} for t in tests.values())
    # the primary reading written so is still refused
    bad = json.loads(json.dumps(dry["h1h2"]))
    bad["readings"]["primary"] = {"computed": False, "refused": "ValueError"}
    assert gr.h1h2_file_problems(bad, run_id=RUN_ID, B=B_DRY, dry=True, prereg_version=None, commit=None,
                                 h1h2_commit=None)


def test_the_refusals_before_any_record(synth, tmp_path):
    root, m = synth
    h, sha = root / "h1h2_g3.json", m["h1h2_g3.json"]["sha256"]
    assert _run(_dry_args(root, "not-dry", h, sha), tmp_path / "a")[1] == ["refused: run-id"]
    args = _dry_args(root, "dry-x", h, sha) + ["--commit", "a" * 40]
    assert _run(args, tmp_path / "b")[1] == ["refused: arguments"]
    assert _run(_dry_args(root, "dry-y", h, sha, B=0), tmp_path / "c")[1] == ["refused: bootstrap"]
    (tmp_path / "d" / "dry-z").mkdir(parents=True)
    assert _run(_dry_args(root, "dry-z", h, sha), tmp_path / "d")[1] == ["refused: output-exists"]
    assert _run(_dry_args(tmp_path / "empty", "dry-w", h, sha), tmp_path / "e")[1] == ["refused: synthetic-root"]
    assert _run(["run", "--run-id", "real-1"], tmp_path / "f")[1] == ["refused: arguments"]
    assert _run(["--help"], tmp_path / "g")[1] == ["refused: arguments"]


def test_a_refusal_leaves_the_run_id_free_and_its_errors_beside_it_scrubbed(synth, tmp_path):
    """Review points 3 and 2: a refusal before any record makes no ``<run_id>/`` folder, so the same id is taken
    again (refused the second time for the same reason, not ``output-exists``); each refusal's errors.txt goes to its
    own ``<run_id>.refused-<UTC stamp>/``, scrubbed of the home path."""
    root, _ = synth
    out_root = tmp_path / "out"
    for _ in range(2):
        code, lines = _run(_dry_args(root, "dry-free", root / "h1h2_g3.json", "0" * 64), out_root)
        assert code == 2 and lines == ["refused: h1h2-sha256"]
    assert not (out_root / "dry-free").exists()
    refused = sorted(p for p in out_root.iterdir() if p.name.startswith("dry-free" + gr.REFUSED_INFIX))
    assert len(refused) == 2 and sorted(p.name for p in out_root.iterdir()) == [p.name for p in refused]
    for p in refused:
        assert [q.name for q in p.iterdir()] == ["errors.txt"]
        text = (p / "errors.txt").read_text(encoding="utf-8")
        assert "h1h2-sha256" in text and _no_home(text)
        if str(REPO).startswith(str(Path.home())):  # the traceback named the checkout: scrubbed to "~"
            assert "~" in text
    # an id the run-id check refuses gets no folder at all
    assert _run(_dry_args(root, "not-dry", root / "h1h2_g3.json", "0" * 64), tmp_path / "o2")[1] == \
        ["refused: run-id"]
    assert not (tmp_path / "o2").exists() or not any((tmp_path / "o2").iterdir())


def test_the_selection_stops(dry, tmp_path):
    root, rl = dry["root"], dry["rl"]
    loops = gr.Loops(root / "raw", root / "committed", [])
    sel = rl["selections"]["online_rank1"]
    with pytest.raises(gr.StopAndAsk) as e:
        loops.select("online_rank1", dict(sel, expected_loops=sel["expected_loops"] + 1))
    assert e.value.codes == ("selection-count",)
    with pytest.raises(gr.StopAndAsk) as e:
        loops.select("f0", dict(rl["selections"]["f0"], spec_fields={"full_scoring": "all"}))
    assert e.value.codes == ("spec-fields",)
    lid = dry["S"]["online_rank1"].lines[0]["loop_id"]
    with pytest.raises(gr.StopAndAsk) as e:
        loops.select("online_rank1", dict(sel, not_done=[{"loop": f"{gs.ONLINE_RUN}/{lid}", "state": "pending",
                                                          "why": "listed"}]))
    assert e.value.codes == ("not-done-list",)
    with pytest.raises(gr.StopAndAsk) as e:
        loops.select("x", dict(sel, runs=["no-such-run"]))
    assert e.value.codes == ("selection",)
    # excluded loops are left out before the count
    excl = gr.Loops(root / "raw", root / "committed", [f"{gs.ONLINE_RUN}/{lid}"])
    s = excl.select("online_rank1", dict(sel, expected_loops=sel["expected_loops"] - 1))
    assert len(s.lines) == sel["expected_loops"] - 1
    # a line without a read at K = 100 gives no row
    line = dict(dry["S"]["luna"].lines[0], reads=[])
    with pytest.raises(gr.StopAndAsk) as e:
        gr.rows_of([line], 100, "luna")
    assert e.value.codes == ("no-row",)


def test_a_listed_not_done_loop_is_left_out_and_listed_and_an_unlisted_one_stops(dry, tmp_path):
    """A copy of three online loops, one of them made not done."""
    root = dry["root"]
    run = gs.ONLINE_RUN
    lines = dry["S"]["online_rank1"].lines[:3]
    raw, com = tmp_path / "raw", tmp_path / "committed"
    for ln in lines:
        shutil.copytree(root / "raw" / run / "loops" / ln["loop_id"], raw / run / "loops" / ln["loop_id"])
    (com / run).mkdir(parents=True)
    for f in ("meta.json", "sessions.jsonl"):
        shutil.copyfile(root / "committed" / run / f, com / run / f)
    (com / run / "partition.json").write_text(json.dumps({"loops": [ln["loop_id"] for ln in lines]}),
                                              encoding="utf-8")
    info = raw / run / "loops" / lines[1]["loop_id"] / "loop.json"
    obj = json.loads(info.read_text(encoding="utf-8"))
    obj.update(done=False, exit_reason="stopped")
    info.write_text(json.dumps(obj), encoding="utf-8")
    sel = dict(dry["rl"]["selections"]["online_rank1"], expected_loops=3)
    with pytest.raises(gr.StopAndAsk) as e:
        gr.Loops(raw, com, []).select("online_rank1", sel)
    assert e.value.codes == ("unlisted-not-done",)
    key = f"{run}/{lines[1]['loop_id']}"
    s = gr.Loops(raw, com, []).select("online_rank1", dict(sel, not_done=[{"loop": key, "state": "abandoned",
                                                                             "why": "luna retired"}]))
    assert len(s.lines) == 2 and key not in {f"{run}/{ln['loop_id']}" for ln in s.lines}
    assert s.not_done == [{"cell": [lines[1]["namespace"], lines[1]["instance_id"], lines[1]["draw"],
                                    lines[1]["n_val"]], "loop": key, "state": "abandoned", "why": "luna retired"}]


def test_the_stage_codes_family_size_and_gate_settings():
    def raise_(e):
        def f():
            raise e
        return f

    for exc, want in ((pf.Incomplete("x"), ("b1-incomplete",)), (pf.Refused("x"), ("h3",)),
                      (ValueError("x"), ("h3",)), (KeyError("x"), ("h3",))):
        with pytest.raises(gr.StopAndAsk) as e:
            gr._stage("h3", raise_(exc))
        assert e.value.codes == want
    fam = _family({})
    members = [(m, inf.at_least(0.0), inf.NotTestable("no data"), {}) for m in gr.MEMBERS]
    gr.check_family(fam, members)
    with pytest.raises(gr.StopAndAsk) as e:
        gr.check_family(fam[:7], members)
    assert e.value.codes == ("family-size",)
    with pytest.raises(gr.StopAndAsk) as e:
        gr.check_family(fam, members[:16])
    assert e.value.codes == ("family-size",)
    from gates.scores import GateSettings

    version = {"expected_settings": pf.frozen_settings(pf.PREREG_CHAIN[-1], "scm"),
               "gate_settings": dict(GateSettings().to_json(), thresholdout_threshold=1.0)}
    with pytest.raises(gr.StopAndAsk) as e:
        gr.edit_table(["m2-f1-grid"], Path("."), [], version, prereg_version=gr.AMENDED_PREREG, check_git=False)
    assert e.value.codes == ("gate-settings",)


def test_the_h4_routes_check(synth, tmp_path):
    a = np.array([0.1, np.nan, 0.3])
    assert gr.routes_agree(a, a + 1e-14) and not gr.routes_agree(a, np.array([0.1, 0.2, 0.3]))
    assert not gr.routes_agree(a, a[:2]) and not gr.routes_agree(a, a + 1e-6)
    # a false agreement writes every output and ends "stop and ask: h4-routes"
    root, m = synth

    def fake(c, run):
        run.phase = "reading"
        ex = {"B": 1, "out_dir": None, "copies": {}}
        return {"body": {"format": gr.RESULTS_FORMAT}, "routes": False, "exports": {"scm": ex, "real": ex},
                "configs": {}, "loop_list_sha256": None}

    obj = json.loads((root / "h1h2_g3.json").read_text(encoding="utf-8"))
    obj["run_id"] = "dry-routes"
    hp = tmp_path / "h.json"
    hp.write_text(json.dumps(obj), encoding="utf-8")
    code, lines = _run(_dry_args(root, "dry-routes", hp, gr._sha_file(hp)), tmp_path / "out", readings=fake)
    assert code == 3 and lines[0] == "h4 routes agree: false" and lines[-1] == "stop and ask: h4-routes"
    assert {"g3.json", "inputs.json", "meta.json"} <= {p.name for p in (tmp_path / "out" / "dry-routes").iterdir()}
    meta = json.loads((tmp_path / "out" / "dry-routes" / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "stop and ask: h4-routes"
    assert set(meta["outputs_sha256"]) == {"g3.json", "inputs.json"} and lines.count(
        f"meta.json sha256: {gr._sha_file(tmp_path / 'out' / 'dry-routes' / 'meta.json')}") == 1


def test_h4_whose_gate_accepts_no_real_edit_is_not_testable(synth, dry, tmp_path):
    """Review point 1 (PREREG.md:142; interface 7.8): when H4's gate accepts none of the real accepted edits (A = 0),
    FPR_gate and the cut are undefined, so H4 enters Holm at p = 1 as "not supported (not testable)" on both methods
    (the bootstrap's NotTestable, ``mixed_model.h4_fpr_cut``'s own), with no routes check (null), and the run ends
    done instead of "stop and ask: h4". The gate accepts nothing: its acceptance on each of the real table's edits
    (``gates.evaluate.matched_points``) is 0 in H4's counts."""
    from gates import evaluate as gev

    def none_accepted(tab, s, stratum, gate):
        p = gev.matched_points(tab, gev.strata_masks(tab, s)[stratum], gate, s)
        return inf.h4_loop_counts([str(x) for x in p["loop"]], [str(x) for x in p["instance"]],
                                  np.asarray(p["label"], bool), np.zeros(len(p["loop"])),
                                  draw=[int(d) for d in p["draw"]])

    code, lines = _stop(synth, tmp_path, "dry-h4-none", h4_counts=none_accepted)
    assert code == 0, lines
    assert lines[4] == "h4 routes agree: null" and lines[-1] == "done" and len(lines) == 9
    g3 = json.loads((tmp_path / "out" / "dry-h4-none" / "g3.json").read_text(encoding="utf-8"))
    assert g3["h4_routes_agree"] is None
    row = next(r for r in g3["primary"]["tests"] if r["name"] == "h4_cut")
    assert row["status"] == "not supported (not testable)"
    for side in ("bootstrap", "mixed"):
        assert row[side]["not_testable"] == gr.H4_NO_ACCEPTANCE and row[side]["p"] == 1.0, (side, row[side])
    gate = next(r for r in dry["g3"]["primary"]["tests"] if r["name"] == "h4_cut")["extra"]["gate"]
    assert gate is not None and row["extra"]["gate"] == gate
    assert row["extra"]["fpr_gate"] is None and row["extra"]["acceptance_share"] == 0.0
    # the per-n cuts, which read the export route, are recorded as not computed (descriptive: not a stop)
    per_n = g3["descriptive"]["per_n"]["h4_cut_per_n"]
    assert all(v == {"computed": False, "refused": "ValueError"} for v in per_n.values()), per_n


# register ---------------------------------------------------------------------------------------------------------------
def test_registers_lines(tmp_path):
    root = tmp_path / "repo"
    for i, p in enumerate(gr.REGISTER_FILES):
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(f"# file {i}\n".encode())
    for p in gr.FROZEN_FILES_SHA256:
        shutil.copyfile(REPO / p, root / p)
    (root / gr.POST_FREEZE).write_bytes(b"# post_freeze stand-in\n")
    lines = gr.register_lines(root)
    import hashlib

    def sha(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    want = [f"{p} sha256: {sha(('# file %d' % i).encode() + bytes([10]))}" for i, p in enumerate(gr.REGISTER_FILES)]
    assert lines[:8] == want
    assert lines[8] == "four frozen files match PREREG.md:1155: true"
    assert lines[9] == "post_freeze.py sha256: " + sha(b"# post_freeze stand-in" + bytes([10]))
    (root / "analysis" / "loop_replay.py").write_bytes(b"changed\n")
    assert gr.register_lines(root)[8] == "four frozen files match PREREG.md:1155: false"
    (root / gr.REGISTER_FILES[0]).unlink()
    with pytest.raises(gr.Refused) as e:
        gr.register_lines(root)
    assert e.value.codes == ("missing-file",)
    code, out = _run(["register", "--err", str(tmp_path / "err.txt")], tmp_path / "o", REGISTER_ROOT=root)
    assert code == 2 and out == ["refused: missing-file"]
    text = (tmp_path / "err.txt").read_text(encoding="utf-8")  # review point 2: --err scrubbed too
    assert "missing-file" in text and _no_home(text)
    (root / gr.REGISTER_FILES[0]).write_bytes(b"# file 0\n")
    code, out = _run(["register", "--err", str(tmp_path / "err2.txt")], tmp_path / "o", REGISTER_ROOT=root)
    assert code == 0 and out[:8] == want and out[-1] == "done" and len(out) == 11


def test_the_b_constants_and_the_seed_labels():
    assert gr.REAL_PRIMARY_B == 20_000 == inf.PRIMARY_BOOTSTRAP and gr.REAL_MEMBER_B == 2_000 == inf.BOOTSTRAP
    assert len(gr.FAMILY) == 8 and len(gr.MEMBERS) == 17 and len(set(gr.SEED_LABELS.values())) == 11


# imports ----------------------------------------------------------------------------------------------------------------
FORBIDDEN = ("analysis.h1h2", "analysis.h1h2_launch", "analysis.g3_h1h2", "analysis.g3_fixture_check")


def test_the_module_imports_none_of_the_h1h2_code():
    for f in ("analysis/g3_runner.py", "analysis/g3_b6.py", "analysis/g3_synth.py"):
        tree = ast.parse((REPO / f).read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names.add(mod)
                names |= {f"{mod}.{a.name}" for a in node.names}
        assert not names & set(FORBIDDEN), (f, names & set(FORBIDDEN))
    code = ("import sys, analysis.g3_runner, analysis.g3_b6, analysis.g3_synth; "
            f"print([m for m in {FORBIDDEN!r} if m in sys.modules])")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip().splitlines()[-1] == "[]"
