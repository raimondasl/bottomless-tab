"""Comment 94 (M4): how the accepted edits' summed true gain splits between the truly improving edits and the false
promotions, at each n, on the loops and reads of R23 (``analysis/m4_fpr_slow.py``: the luna F1 grid, read at K = 100).

    uv run python -m analysis.m4_gain_split --run-id <run_id> --loops FILE [--raw-root DIR] [--out DIR]
        [--fpr-summary FILE]

For example (the N100, on the committed loops file and this machine's raw records of the grid): ``uv run python -m
analysis.m4_gain_split --run-id m4-gain-split-20261204 --loops results/loops/m2-f1-grid/loops.jsonl``.

**Role.** Exploratory and descriptive. It is not pre-registered: the researcher asked for it in comment 94 on the
draft of 2026-12-04, and the statistic below was recorded in ``results/decisions.md`` before it was first computed.
It is described, never tested, and is outside Holm and BH.

**The statistic** (``STATISTIC``, verbatim from the decisions entry): at each n, every accepted edit up to the read at
K = 100 of each of R23's loops, with its logged full-set ΔT over its parent (``dT_ll``) in its loop's SU and its
logged label (truly improving: ΔT > δ; else a false promotion). The share is Σ true gain of the truly improving edits
/ Σ true gain of all accepted edits, pooled over the loops (a ratio of sums in SU, as the true share E6 is pooled),
with the class counts and each class's mean true gain per edit beside it. Its 95% interval is the two-stage cluster
bootstrap's at B = 2,000 from the seed string ``20261016/gain-split/n<n>``.

**What is computed.**

- *Which loops and edits.* The loops file is selected and each loop's read is taken exactly as R23 takes them
  (``m4_fpr_slow.select`` and ``read_counts``: the setting ``F1/D1/K100/luna-flex``, namespace ``main``, n ∈ {200,
  2,000, 20,000}; a loop left out there is left out here, counted by reason). Each kept loop's records are read from
  its raw folder ``<raw-root>/<run_id>/loops/<loop_id>/`` (``spec.json``, ``loop.json``, ``proposals.jsonl``). Its
  accepted edits are those ``analysis/loop_summary.py`` counts (``:634-636``): attempts made by the read
  (``loop_summary.upto``), a > 0, accepted.
- *An edit's true gain* is its record's ``dT_ll`` (nats; the scorer's paired parent − child mean exact log loss on the
  rows of its label, ``harness/loopscore.py``), divided by its loop's SU, σ0_ll / √n (``loop_summary.py:602``, with
  σ0_ll from the line and ``loop.json``, which must agree). Its class is its logged ``label``.
- *Checks, each a refusal.* Per loop: the records' read at K = 100 gives the line's incumbent and K_read; the
  accepted edits form one chain (each one's parent is the one before it, the first's is index 0, and the last is the
  read's incumbent); every accepted edit is resolved, labelled on the full private set (``label_rows`` equal to index
  0's ``T_rows``), with a finite ``dT_ll`` and ``delta``, its label equal to ``dT_ll > delta``, and its ``dT_full``
  (when logged) equal to ``dT_ll``; the edits' ΔT sum to T_0 − T_K (``loop_summary.full_T``) within 1e-9 nats; and
  the line's counts (n_accepted, n_accepted_false, n_accepted_unresolved = 0), its E2 (within 1e-12 nats) and its
  E2_SU (within 1e-9 SU) equal those computed here. So the split is of exactly R23's edits and of the loops' true gain
  that Table 2 reports.
- *Per n*: the counts of accepted, truly improving and false-promotion edits; Σ true gain of each class and of all
  (SU, and nats beside it); the mean true gain per loop (Σ all / loops, the mean E2 in SU); each class's mean true
  gain per edit (SU); and the share with its interval and SE.
- *The bootstrap*, per n: ``inference.stream_weights`` over the loops (instances with replacement, then loops within
  each drawn instance) from ``SeedSequence([20261016, crc32("gain-split"), crc32("n<n>")])``; the share on each
  replicate by ``inference._ratio`` (a replicate whose Σ true gain of all accepted edits is ≤ 0 is undefined, dropped
  and counted). Interval: the equal-tailed 95% percentile interval of the defined replicates. SE: their SD, ddof 1.
- *The cross-check* sets each n's counts beside R23's committed summary (``--fpr-summary``): the accepted (resolved)
  and false counts there must equal those here. It is made when that file is tracked and unchanged against HEAD.

**What it prints** (stdout, fixed lines only, never an outcome): ``read <count> lines from <path>``, ``read the raw
records of <count> loops``, then ``wrote <path> sha256 <hex>`` for ``summary.json``, ``summary.md`` and ``meta.json``.
A refusal is one stderr line, ``refused: <reason>``, with exit code 2; any other error prints only its type, with exit
code 3. Every path written into an output is relative to the repository root.

No Docker, no key and no master seed are used. It reads one committed ``loops.jsonl``, R23's committed summary for the
cross-check, and the grid's raw per-proposal records (gitignored), whose digest ``meta.json`` records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import m4_fpr_slow as fs
from bottomless.seeds import REPO_ROOT
from harness import records

EXPERIMENT = "m4-gain-split"
FORMAT = "bottomless-m4-gain-split-v1"
READING = "comment 94"
ROLE = "exploratory, descriptive (not pre-registered; no test; not in Holm or BH)"
K_READ = fs.K_READ
B_FIXED = fs.B_FIXED
SEED_PART = "gain-split"
TEL_TOL = 1e-9  # nats: Σ ΔT of the accepted edits against T_0 − T_K
E2_TOL = 1e-12  # nats: this T_0 − T_K against the line's E2 (the same computation)
E2_SU_TOL = 1e-9  # SU: Σ true gain in SU against the line's E2_SU
OUT_ROOT = REPO_ROOT / "results" / "m4-gain-split"
RAW_ROOT = ls.RAW_ROOT
FPR_SUMMARY = REPO_ROOT / "results" / "m4-fpr-slow" / "m4-fpr-slow-20261129" / "summary.json"
PREREG_PATH = REPO_ROOT / "PREREG.md"
LF = "\n"
OUTPUTS = ("summary.json", "summary.md", "meta.json")

STATISTIC_SOURCE = "results/decisions.md, 2026-12-04 (evening): the gain split, recorded before first use"
# the decisions entry's statistic, verbatim
STATISTIC = (
    "**The gain split** (comment 94 on the draft; exploratory: not pre-registered): at each n ∈ {200, 2,000, "
    "20,000}, over the loops and reads of R23 (`analysis/m4_fpr_slow.py`: the luna F1 grid's loops in "
    "`results/loops/m2-f1-grid/loops.jsonl`, up to the read at K = 100), each accepted edit's true gain is its logged "
    "full-set ΔT over its parent (`dT_ll`, in nats) divided by its loop's SU (σ0_ll / √n), and its class is its "
    "logged label: truly improving when ΔT > δ, a false promotion otherwise. The share is Σ true gain of the truly "
    "improving edits / Σ true gain of all accepted edits, pooled over the loops (a ratio of sums in SU, as the true "
    "share E6 is pooled), with the class counts and each class's mean true gain per edit beside it. Its 95% interval "
    "is the percentile interval of the two-stage cluster bootstrap (instances, then loops within each drawn instance) "
    "at B = 2,000, seed 20261016, from the seed string `20261016/gain-split/n<n>`. It is described, never tested.")
ESTIMATOR = ("share_n = Σ_loops Σ_(accepted, label true) dT_ll / SU_loop ÷ Σ_loops Σ_(accepted) dT_ll / SU_loop, "
             "SU_loop = σ0_ll / √n; the class counts and Σ per class beside it")
BOOTSTRAP_TEXT = ("two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops "
                  "with replacement within each drawn instance), B replicates from the seed string "
                  "20261016/gain-split/n<n>; the share on the replicates by inference._ratio; a replicate whose "
                  "Σ true gain of all accepted edits is ≤ 0 is undefined, dropped and counted")
INTERVAL_TEXT = fs.INTERVAL_TEXT
SE_TEXT = fs.SE_TEXT
READINGS = (
    "Loops and edits (Claude's reading): the loops, the reads and the accepted edits are R23's, taken by its own "
    "functions (m4_fpr_slow.select and read_counts), so the counts here equal Table 2's FPR counts; a loop left out "
    "there is left out here.",
    "Units (Claude's reading): the gains are summed in SU, each loop's ΔT divided by its own σ0_ll / √n, because the "
    "true share E6 and Table 2's true gain are ratios and means in SU. The nats sums are reported beside them.",
    "Unit order (Claude's reading): within each n the loops are sorted by (instance, namespace, draw, loop id) before "
    "resampling, as R23 sorts them.",
)
DOES_NOT_SHOW = (
    "It is exploratory and descriptive: no claim was registered for it, and no test is made.",
    "It describes how the true gain the loops kept is spread over their accepted edits. It does not say which edits a "
    "loop could have told apart without the truth.",
    "It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1, K = 100) on this "
    "design's SCM tasks. It says nothing about other arms, proposers or real data.",
    "Its interval reflects resampling of this design's instances and loops at B = 2,000, not uncertainty about other "
    "instance families.",
)


class Refused(fs.Refused):
    """The records cannot be read as R23's accepted edits, or the call is not the fixed statistic."""


def seed_parts(n: int) -> tuple[str, str]:
    return SEED_PART, f"n{int(n)}"


def seed_string(n: int) -> str:
    return "/".join([str(inf.SEED), *seed_parts(n)])


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# one loop -------------------------------------------------------------------------------------------------------------
def load_loop(raw_root: Path, run_id: str, loop_id: str) -> ls.LoopLog:
    """A loop's raw folder as ``loop_summary.load_run`` reads it (spec.json, loop.json, proposals.jsonl)."""
    d = Path(raw_root) / run_id / "loops" / loop_id
    try:
        spec = records.read_json(d / "spec.json")
        info = records.read_json(d / "loop.json")
    except (OSError, ValueError):
        raise Refused(f"loop {loop_id}: its raw spec.json or loop.json cannot be read") from None
    if not (d / "proposals.jsonl").is_file():
        raise Refused(f"loop {loop_id}: it has no raw proposals.jsonl")
    try:
        recs = sorted(records.read_jsonl(d / "proposals.jsonl"), key=lambda r: r["a"])
    except (records.RecordsDamaged, KeyError, TypeError):
        raise Refused(f"loop {loop_id}: its raw proposals.jsonl is damaged") from None
    lg = ls.LoopLog(run_id, d, spec, info, recs, ls.loop_keys(spec))
    if lg.loop_id != loop_id:
        raise Refused(f"loop {loop_id}: its raw spec.json describes another loop")
    return lg


def raw_digest(lg: ls.LoopLog) -> str:
    """sha256 over the loop's three raw files, in a fixed order (for meta.json's digest of the records read)."""
    h = hashlib.sha256()
    for name in ("spec.json", "loop.json", "proposals.jsonl"):
        h.update(name.encode() + b"\0" + hashlib.sha256((lg.dir / name).read_bytes()).digest())
    return h.hexdigest()


def loop_split(line: dict, lg: ls.LoopLog, K: int = K_READ) -> dict:
    """One loop's accepted edits up to the read at K, split by label, with every check of the module docstring."""
    lid = str(line["loop_id"])
    if lg.loop_id != lid:
        raise Refused(f"loop {lid}: the records are another loop's")
    recs = lg.records
    if not recs or [r.get("a") for r in recs] != list(range(len(recs))):
        raise Refused(f"loop {lid}: its attempts are not numbered 0, 1, 2, ...")
    e = next((x for x in line.get("reads") or [] if isinstance(x, dict) and x.get("K") == K), None)
    rd = ls.read(lg, K)
    if e is None or rd is None or rd["incumbent"] is None:
        raise Refused(f"loop {lid}: the records give no incumbent at K = {K}")
    if rd["incumbent"] != e.get("incumbent") or rd["K_read"] != e.get("K_read"):
        raise Refused(f"loop {lid}: the records' read at K = {K} is not the line's")
    M = recs[0].get("T_rows")
    acc = [r for r in ls.upto(recs, K) if r["a"] > 0 and r["accepted"]]
    parent = 0
    for r in acc:
        if r.get("parent_attempt") != parent:
            raise Refused(f"loop {lid}: its accepted edits do not form one chain")
        dT, dl = r.get("dT_ll"), r.get("delta")
        if r.get("label_status") != "resolved" or not isinstance(r.get("label"), bool):
            raise Refused(f"loop {lid}: an accepted edit is not resolved and labelled")
        if not (_finite(dT) and _finite(dl)) or r.get("label_rows") != M:
            raise Refused(f"loop {lid}: an accepted edit has no full-set ΔT and δ")
        if r["label"] != (dT > dl) or (r.get("dT_full") is not None and r["dT_full"] != dT):
            raise Refused(f"loop {lid}: an accepted edit's label or dT_full does not match its ΔT")
        parent = r["a"]
    if parent != rd["incumbent"]:
        raise Refused(f"loop {lid}: the last accepted edit is not the read's incumbent")
    Tf = ls.full_T(recs)
    T0, TK = (Tf.get(0) or (None,))[0], (Tf.get(rd["incumbent"]) or (None,))[0]
    if not (_finite(T0) and _finite(TK)):
        raise Refused(f"loop {lid}: T_0 or T_K is not known on the full set")
    dts = [float(r["dT_ll"]) for r in acc]
    if abs(math.fsum(dts) - (T0 - TK)) > TEL_TOL:
        raise Refused(f"loop {lid}: its accepted edits' ΔT do not sum to T_0 − T_K")
    sig, sig_info = line.get("sigma0_ll"), (lg.info or {}).get("sigma0_ll")
    if not (_finite(sig) and sig > 0) or sig != sig_info:
        raise Refused(f"loop {lid}: its σ0_ll is not positive or differs from loop.json's")
    su = sig / math.sqrt(lg.n)
    if int(line["n_val"]) != lg.n:
        raise Refused(f"loop {lid}: the line's n is not the spec's")
    imp = [float(r["dT_ll"]) for r in acc if r["label"]]
    fal = [float(r["dT_ll"]) for r in acc if not r["label"]]
    if (e.get("n_accepted"), e.get("n_accepted_false"), e.get("n_accepted_unresolved")) != (len(acc), len(fal), 0):
        raise Refused(f"loop {lid}: the line's accepted-edit counts are not the records'")
    if not _finite(e.get("E2")) or abs(e["E2"] - (T0 - TK)) > E2_TOL:
        raise Refused(f"loop {lid}: the line's E2 is not T_0 − T_K")
    g_imp, g_fal = math.fsum(imp) / su, math.fsum(fal) / su
    if not _finite(e.get("E2_SU")) or abs(e["E2_SU"] - (g_imp + g_fal)) > E2_SU_TOL:
        raise Refused(f"loop {lid}: the line's E2_SU is not the edits' summed true gain in SU")
    return {"loop_id": lid, "instance_id": str(line["instance_id"]), "namespace": str(line["namespace"]),
            "draw": int(line["draw"]), "accepted": len(acc), "improving": len(imp), "false": len(fal),
            "su": su, "gain_su_improving": g_imp, "gain_su_false": g_fal,
            "gain_nats_improving": math.fsum(imp), "gain_nats_false": math.fsum(fal)}


# per n ----------------------------------------------------------------------------------------------------------------
def share_boot(units: list[dict], n: int, B: int = B_FIXED) -> inf.Boot:
    if not units:
        return inf.Boot(None, np.full(B, np.nan), undefined="drop")
    num = np.array([u["gain_su_improving"] for u in units], np.float64)
    den = np.array([u["gain_su_improving"] + u["gain_su_false"] for u in units], np.float64)
    W = inf.stream_weights([u["instance_id"] for u in units], B, seed_parts(n))
    return inf._ratio(W, num, den)


def _div(a: float, b: int) -> float | None:
    return a / b if b else None


def row_at(units: list[dict], n: int, left: dict, B: int = B_FIXED) -> dict:
    units = sorted(units, key=lambda x: (x["instance_id"], x["namespace"], x["draw"], x["loop_id"]))
    b = share_boot(units, n, B)
    n_imp, n_fal = sum(u["improving"] for u in units), sum(u["false"] for u in units)
    gi = math.fsum(u["gain_su_improving"] for u in units)
    gf = math.fsum(u["gain_su_false"] for u in units)
    return {"n_val": n, "loops": len(units), "instances": len({u["instance_id"] for u in units}),
            "accepted": n_imp + n_fal, "improving": n_imp, "false": n_fal,
            "gain_su": {"improving": gi, "false": gf, "all": gi + gf},
            "gain_nats": {"improving": math.fsum(u["gain_nats_improving"] for u in units),
                          "false": math.fsum(u["gain_nats_false"] for u in units)},
            "mean_gain_su_per_loop": _div(gi + gf, len(units)),
            "mean_gain_su_per_edit": {"improving": _div(gi, n_imp), "false": _div(gf, n_fal)},
            "share_improving": {"point": b.point,
                                "ci95": inf._pair(b.interval(0.95)) if b.point is not None else [None, None],
                                "se": fs.boot_se(b.reps), "undefined": b.n_undefined},
            "left_out": left}


def analyse(lines: list[dict], loader, *, K: int = K_READ, B: int = B_FIXED) -> tuple[dict, list[str]]:
    """The summary (without its cross-check) and the raw digests of the loops read, from the loops.jsonl lines and
    ``loader(run_id, loop_id) -> LoopLog``."""
    sel = fs.select(lines)
    rows, digests = [], []
    for n in fs.NS:
        units, left = [], Counter()
        for line in sel:
            if line["n_val"] != n:
                continue
            _, why = fs.read_counts(line, K)
            if why is not None:
                left[why] += 1
                continue
            lg = loader(str(line["run_id"]), str(line["loop_id"]))
            units.append(loop_split(line, lg, K))
            digests.append(f"{line['loop_id']} {raw_digest(lg)}")
        rows.append(row_at(units, n, dict(sorted(left.items())), B))
    return {"format": FORMAT, "reading": READING, "experiment": EXPERIMENT, "role": ROLE, "exploratory": True,
            "statistic": STATISTIC, "statistic_source": STATISTIC_SOURCE,
            "selection": {"setting": fs.ARM, "namespace": fs.NAMESPACE, "n_values": list(fs.NS), "K": K,
                          "as": "R23 (analysis/m4_fpr_slow.py select and read_counts)"},
            "estimator": ESTIMATOR, "bootstrap": BOOTSTRAP_TEXT, "interval": INTERVAL_TEXT, "se": SE_TEXT,
            "B": B, "seed": inf.SEED, "seed_strings": {str(n): seed_string(n) for n in fs.NS},
            "tolerances": {"sum_vs_T0_minus_TK_nats": TEL_TOL, "E2_nats": E2_TOL, "E2_SU": E2_SU_TOL},
            "rows": rows, "readings": list(READINGS), "does_not_show": list(DOES_NOT_SHOW)}, sorted(digests)


def cross_check(rows: list[dict], path: Path, *, check_git: bool = True) -> tuple[dict, dict | None]:
    """Each n's counts beside R23's committed summary: accepted (resolved) and false must be equal."""
    path = Path(path)
    out = {"source": fs._rel(path)}
    if not path.is_file():
        return {**out, "status": "absent", "rows": []}, None
    raw = path.read_bytes()
    committed = fs._committed_unchanged(path)
    rec = {"role": "fpr_summary", "path": fs._rel(path), "sha256": fs._sha(raw), "committed_unchanged": committed}
    if check_git and committed is not True:
        return {**out, "status": "not committed", "rows": []}, rec
    try:
        theirs = {int(r["n_val"]): r for r in json.loads(raw.decode("utf-8"))["rows"]}
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return {**out, "status": "unreadable", "rows": []}, rec
    res = []
    for r in rows:
        t = theirs.get(r["n_val"]) or {}
        res.append({"n_val": r["n_val"], "accepted_here": r["accepted"], "accepted_resolved_there":
                    t.get("accepted_resolved"), "false_here": r["false"], "false_there": t.get("false"),
                    "agree": t.get("accepted_resolved") == r["accepted"] and t.get("false") == r["false"]})
    return {**out, "status": "compared", "rows": res}, rec


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 4) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def render(summary: dict, meta: dict) -> str:
    L = [f"# {READING}: how the accepted edits' true gain splits", "",
         f"**Role: {summary['role']}.** The researcher asked for it on the draft (comment 94). The statistic was "
         f"recorded before it was first computed ({STATISTIC_SOURCE}).", "",
         f"Run `{meta['run_id']}`, from `{meta['inputs'][0]['path']}` (sha256 `{meta['inputs'][0]['sha256']}`) and "
         f"the raw records of {meta['raw_records']['loops']} loops (digest `{meta['raw_records']['digest']}`). The "
         f"loops, reads and edits are R23's; B = {summary['B']:,}.", "",
         "## The statistic (verbatim)", "", f"> {STATISTIC}", "",
         f"- *Estimator:* {ESTIMATOR}.", f"- *Interval:* {BOOTSTRAP_TEXT}; {INTERVAL_TEXT}.", f"- *SE:* {SE_TEXT}.", "",
         "## Readings", "",
         "| n | loops | accepted | truly improving | false promotions | Σ true gain, SU: improving | false | all | "
         "mean per loop, SU | mean per edit, SU: improving | false | share carried by the improving edits | 95% "
         "interval | SE | undefined |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in summary["rows"]:
        g, me, s = r["gain_su"], r["mean_gain_su_per_edit"], r["share_improving"]
        ci = "–" if s["ci95"][0] is None else f"[{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"
        L.append(f"| {r['n_val']:,} | {r['loops']} | {r['accepted']} | {r['improving']} | {r['false']} | "
                 f"{_f(g['improving'])} | {_f(g['false'])} | {_f(g['all'])} | {_f(r['mean_gain_su_per_loop'])} | "
                 f"{_f(me['improving'])} | {_f(me['false'])} | {_f(s['point'])} | {ci} | {_f(s['se'])} | "
                 f"{s['undefined']} of {summary['B']:,} |")
    L += ["", "Nats sums (improving, false): " + "; ".join(
        f"n = {r['n_val']:,}: {r['gain_nats']['improving']:.6f}, {r['gain_nats']['false']:.6f}"
        for r in summary["rows"]) + ".",
        "Loops left out: " + ("; ".join(f"n = {r['n_val']:,}: " + ", ".join(f"{c} {w}" for w, c in
                                                                           r["left_out"].items())
                                       for r in summary["rows"] if r["left_out"]) or "none") + ".", ""]
    cc = summary["cross_check"]
    L += ["## Cross-check against R23's summary", ""]
    if cc["status"] == "compared":
        L += [f"- n = {x['n_val']:,}: accepted {x['accepted_here']} here, {x['accepted_resolved_there']} there; false "
              f"{x['false_here']} here, {x['false_there']} there; agree: {'yes' if x['agree'] else 'no'}."
              for x in cc["rows"]]
    else:
        L.append(f"Not made: `{cc['source']}` (status `{cc['status']}`).")
    L += ["", "## What this does not show", ""] + [f"- {x}" for x in DOES_NOT_SHOW]
    L += ["", "## Claude's readings", ""] + [f"{i}. {x}" for i, x in enumerate(READINGS, 1)]
    L += ["", "## Provenance", "",
          f"- git commit `{meta['git'].get('commit')}`, dirty (tracked) {meta['git'].get('dirty_tracked')}, "
          f"untracked code {meta['git'].get('untracked_code')}; PREREG.md sha256 `{meta['prereg']['sha256']}`.",
          *[f"- `{k}` sha256 `{v}`." for k, v in meta["code_sha256"].items()],
          f"- Command (effective: rebuilt from the parsed arguments, defaults filled in): `{meta['command']}`.", ""]
    return LF.join(L)


def _command(run_id: str, loops: Path, raw_root: Path, out: Path, fpr: Path) -> str:
    return (f"uv run python -m analysis.m4_gain_split --run-id {run_id} --loops {fs._rel(loops)} --raw-root "
            f"{fs._rel(raw_root)} --out {fs._rel(out)} --fpr-summary {fs._rel(fpr)}")


def run(run_id: str, loops: Path, *, raw_root: Path = RAW_ROOT, out: Path | None = None,
        fpr_summary: Path = FPR_SUMMARY, check_git: bool = True, argv: list[str] | None = None) -> dict:
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not fs.SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    loops = Path(loops)
    try:
        raw = loops.read_bytes()
    except OSError as e:
        raise Refused(f"the loops file cannot be read ({type(e).__name__})") from None
    lines = fs.parse_lines(raw)
    summary, digests = analyse(lines, lambda rid, lid: load_loop(raw_root, rid, lid))
    summary["cross_check"], cc_input = cross_check(summary["rows"], Path(fpr_summary), check_git=check_git)
    inputs = [{"role": "loops", "path": fs._rel(loops), "sha256": fs._sha(raw), "lines": len(lines),
               "committed_unchanged": fs._committed_unchanged(loops)}]
    if cc_input is not None:
        inputs.append(cc_input)
    code = {p: fs._sha((REPO_ROOT / p).read_bytes()) for p in ("analysis/m4_gain_split.py", "analysis/m4_fpr_slow.py")}
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "reading": READING, "format": FORMAT,
            "generated_by": "analysis/m4_gain_split.py", "role": ROLE, "exploratory": True,
            "git": fs.git_record(), "prereg": {"path": "PREREG.md", "sha256": fs._sha(PREREG_PATH.read_bytes())},
            "code_sha256": code, "command": _command(run_id, loops, Path(raw_root), out, Path(fpr_summary)),
            "command_form": fs.COMMAND_FORM,
            "argv": None if argv is None else fs.typed_args(argv, (loops, out, Path(raw_root), Path(fpr_summary))),
            "packages": fs._packages(), "inputs": inputs,
            "raw_records": {"root": fs._rel(Path(raw_root)), "loops": len(digests),
                            "digest": fs._sha((LF.join(digests) + LF).encode("utf-8")),
                            "digest_form": "sha256 of the sorted lines '<loop_id> <sha256 over spec.json, loop.json "
                                           "and proposals.jsonl>' (m4_gain_split.raw_digest), joined by LF"},
            "input_runs": sorted({str(x["run_id"]) for x in lines}),
            "settings": {"setting": fs.ARM, "namespace": fs.NAMESPACE, "n_values": list(fs.NS), "K": K_READ,
                         "B": B_FIXED, "seed": inf.SEED, "seed_strings": {str(n): seed_string(n) for n in fs.NS}},
            "out": fs._rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": fs._sha(sj), "summary.md": fs._sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((fs._rel(out / name), fs._sha(b)))
    return {"lines": len(lines), "loops": fs._rel(loops), "raw_loops": len(digests), "written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", type=Path, required=True, help="the committed loops.jsonl of the luna F1 grid")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT, help="default results/raw/loops")
    ap.add_argument("--out", type=Path, default=None, help="default results/m4-gain-split/<run_id>")
    ap.add_argument("--fpr-summary", type=Path, default=FPR_SUMMARY, help="R23's committed summary.json")
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        res = run(a.run_id, a.loops, raw_root=a.raw_root, out=a.out, fpr_summary=a.fpr_summary, argv=typed)
    except fs.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value
        print(f"failed: {type(e).__name__}", file=sys.stderr)
        return 3
    print(f"read {res['lines']} lines from {res['loops']}")
    print(f"read the raw records of {res['raw_loops']} loops")
    for path, sha in res["written"]:
        print(f"wrote {path} sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
