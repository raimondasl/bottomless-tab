"""Section 13's item 9: an independent second implementation of the three bootstrap point estimates of H1 and H2 at
G2, compared with the H1/H2 runner's output to 1e-9.

    uv run python -m analysis.h1h2_check --runner-output <the runner's h1h2.json> --out-dir <a folder that does not
        exist yet, under this checkout's results/raw/> [--raw-root DIR]

It prints exactly one line, ``all three points agree to 1e-9: true`` (exit 0) or the same line ending in ``false``
(exit 3), and nothing else on stdout or stderr. No value, count or loop id ever reaches the console.

``--out-dir`` must resolve (``..`` and links followed) to a folder strictly under this checkout's ``results/raw/``,
which is gitignored and found from this file's location, never the working directory; and it must not exist yet, since
this command makes it. Any other ``--out-dir``, an existing one included, gives the false line with nothing written.

Every exception and warning (a warning is raised as an exception here) goes to ``errors.txt`` in ``--out-dir``. Beside
a true line errors.txt says only that the verdict is true. Beside a false line it holds only exception texts and the
fixed reason codes of ``REASONS``, which carry no value and say nothing of whether a point is defined: no pair's own
status is written (one could show whether H1's slope is undefined), a runner number too large for a float (a JSON
10**400) disagrees without raising (a traceback met only against a number would show the check's point defined), and
output printed while computing is replaced by its code, never written. If errors.txt cannot be written, only the false
line prints. The interface it shares with the runner (the three fields, the verdict rule, the console line, the exit
codes) is ``docs/h1h2-interface.md``, committed unchanged from the N100 session's scratchpad ``h1h2/interface.md``;
nothing else of the runner was seen by this file's author. The pointers to that file, here and in two test comments,
were changed with no code change by a session that has seen the runner (section 19, item 9).

What it computes, from the raw loop records only (``--raw-root``, default this checkout's ``results/raw/loops``, from
this file's location), each a full-sample point, with no bootstrap replicate, interval or mixed model:
1. H1's slope (PREREG §8, lines 1128-1130; §3.1, line 145): each loop's optimism O = (V_0 − V_K) − (T_0 − T_K) in
   metric units (log-loss, nats) at K = 100 (§6.1, lines 694-698; §4.1, line 208); its mean over the luna F1 grid's
   loops at each n ∈ {200, 2,000, 20,000}; b, the least-squares slope of log E[O_n] on log n through the three
   points. Undefined (None, "not testable") when any per-n mean is ≤ 0, since its log has no value (line 145).
2. H2's share contrast (§6.1, line 709): the mean over the 120 luna loops at n = 200 of
   0.5·(V_0 − V_K) − (T_0 − T_K), each loop's value in SU, that is divided by σ0/√n (§4.1, line 207; §4.2, line 220).
3. Luna minus TPE (§3.1, lines 124 and 171; §8, line 1148): the mean over the 120 shared (instance, draw) cells at
   n = 200 of luna's E1 in SU minus C3-TPE's E1 in SU (K = 100).

Which loops (§8, line 1127; item 3 of section 13; docs/h1h2-interface.md): run ``m2-f1-grid``, namespace main, F1, D1, K
= 100, proposer label ``luna-flex`` of kind ``llm`` whose spec's requested model is exactly ``gpt-6-luna``, at n ∈ {200,
2,000, 20,000}: exactly 360 loops; run ``m2-controls``, namespace main, F1, D1, K = 100, proposer kind ``c3-tpe``, at n
= 200: exactly 120 loops. Selection reads each loop folder's spec.json only; the records of a loop not selected are
never read. Every selected loop must be done (§9.5, line 1207: the primary analysis uses done loops, truncated ones
included). Each n's luna loops and the TPE loops must cover one and the same set of (instance, draw) cells, once each,
and that set must be a full instance × draw product (so every mean is the same whether it is read over loops or over
instances, and every cell has its partner). Anything else raises, and the verdict is false.

How a loop is read (Claude's readings of PREREG and of the harness's record format, written without importing the
harness, so that this is a second path; each harness rule followed is named where it is used):
- the read at K follows the loop spec's own ``truncated_K_rule``, read only when it is ``carry_forward`` (§9.4, line
  1200): the incumbent after K units of the counting index, carry-forward above the K a truncated loop reached. A
  selected loop whose spec gives any other rule (or none) raises with the fixed code
  ``truncated_K_rule_not_carry_forward``, whether or not it was truncated, and the verdict is false. Every selected
  spec of both runs is checked first, before any loop's records are read and before a selection problem (a run with
  no loops folder, or one that cannot be listed; a folder whose spec.json cannot be read, whatever the exception; a
  selected folder that is not its spec's loop id) raises, so that this code is the reason whenever a selected spec
  gives another rule, whatever else would also fail;
- V_0 and T_0 are index 0's (the starter, §6.1 line 694); V_K is the incumbent's logged validation log-loss;
- T_K is on the full private set: "an accepted prefix-scored proposal's full-set T is its parent's minus its
  dT_full" (§6.1, line 715), chained from index 0's full-set T along the incumbents;
- each loop's own σ0 (loop.json ``sigma0_ll``) and its own T_0, as PREREG's per-loop E1 and SU read them (§6.1, line
  698: E1 per loop; §4.1, line 207 and §4.2, line 220: SU = the loop's optimism / (σ0/√n)). σ0 and T_0 come from one
  starter cache per draw (§4.2, line 219), but the loops of one cell differing there is no reason for false.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

LINE = "all three points agree to 1e-9: {}"
EXIT_TRUE, EXIT_FALSE = 0, 3
TOL = 1e-9
ERRORS = "errors.txt"
ERRORS_HEADER = "h1h2_check: errors.txt (gitignored; it may hold values or loop ids)"

# The fixed reason codes errors.txt may give beside a false line (nothing else is written there but exception texts).
# None carries a value, and none says which pair disagrees or whether a point is defined.
# docs/h1h2-interface.md's rule fails for at least one pair (never which, or how)
REASON_DISAGREE = "points_do_not_all_agree"
REASON_K_RULE = "truncated_K_rule_not_carry_forward"  # a selected loop's spec gives another truncated_K_rule
REASON_OUTPUT = "output_while_computing"  # something printed while computing (kept off the console, never written)
REASONS = (REASON_DISAGREE, REASON_K_RULE, REASON_OUTPUT)
TRUNCATED_K_RULE = "carry_forward"  # the only rule read (PREREG §9.4, line 1200)

LUNA_RUN, TPE_RUN = "m2-f1-grid", "m2-controls"
NAMESPACE, ARM, DISCLOSURE, K_READ = "main", "F1", "D1", 100
LUNA_LABEL, LUNA_KIND, LUNA_MODEL = "luna-flex", "llm", "gpt-6-luna"
TPE_KIND = "c3-tpe"
LUNA_NS = (200, 2000, 20000)
SHARE_N = 200  # H2's two tests are at n = 200 (PREREG §3.1, line 124)
N_LUNA, N_TPE = 360, 120

# The three runner fields (docs/h1h2-interface.md), in the order the verdict names them
FIELDS = {"h1_slope": ("tests", "h1_slope", "bootstrap", "point"),
          "h2_share": ("tests", "h2_share", "bootstrap", "point"),
          "tpe_contrast": ("tests", "tpe_contrast", "bootstrap", "point")}


class CheckError(Exception):
    """The records cannot be read as PREREG pins them, or the selection is not the designed one: the verdict is
    false. Its text goes to errors.txt only (it may name loop ids, counts or values); ``code``, when given, is one of
    ``REASONS`` and is written there as the reason."""

    def __init__(self, text: str, code: str | None = None):
        super().__init__(text)
        self.code = code


def default_raw_root() -> Path:
    """This checkout's ``results/raw/loops``, from this file's location (never the working directory)."""
    return Path(__file__).resolve().parent.parent / "results" / "raw" / "loops"


def out_root() -> Path:
    """This checkout's ``results/raw/`` (gitignored), from this file's location (never the working directory): the
    only place ``--out-dir`` may be."""
    return Path(__file__).resolve().parent.parent / "results" / "raw"


# ---------------------------------------------------------------------------------------------------- small readers
def _is_int(x) -> bool:
    return type(x) is int  # never a bool, never a float


def _num(x, what: str) -> float:
    """A finite number (int or float, never a bool)."""
    if type(x) not in (int, float) or not math.isfinite(x):
        raise CheckError(f"{what} is not a finite number: {x!r}")
    return float(x)


def _read_json(path: Path) -> dict:
    obj = json.loads(Path(path).read_bytes().decode("utf-8"))
    if not isinstance(obj, dict):
        raise CheckError(f"{path} is not a JSON object")
    return obj


def read_committed_jsonl(path: Path) -> list[dict]:
    """The committed records of a proposals.jsonl, in file order. Harness rule followed (``records.read_jsonl``): a
    line is committed only if it ends in a newline, so bytes after the last newline (a torn tail) are not records; a
    committed line that is not a JSON object is damage, and raises here."""
    data = Path(path).read_bytes()
    out = []
    for i, line in enumerate(data[:data.rfind(b"\n") + 1].split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise CheckError(f"{path}: committed line {i + 1} is damaged") from None
        if not isinstance(rec, dict):
            raise CheckError(f"{path}: committed line {i + 1} is not a JSON object")
        out.append(rec)
    return out


def loop_id(spec: dict) -> str:
    """The folder name of a loop. Harness rule followed (``config.LoopSpec.loop_id``):
    ``{namespace}-{instance_id}-d{draw}-n{n_val}-{arm}-{disclosure}-K{K}-{proposer label}``."""
    p = spec.get("proposer") or {}
    return (f"{spec.get('namespace')}-{spec.get('instance_id')}-d{spec.get('draw')}-n{spec.get('n_val')}"
            f"-{spec.get('arm')}-{spec.get('disclosure')}-K{spec.get('K')}-{p.get('label')}")


# ------------------------------------------------------------------------------------------------------ selection
def _common(spec: dict) -> bool:
    return (spec.get("namespace") == NAMESPACE and spec.get("arm") == ARM and spec.get("disclosure") == DISCLOSURE
            and _is_int(spec.get("K")) and spec.get("K") == K_READ)


def is_luna(spec: dict) -> bool:
    """docs/h1h2-interface.md's luna side: the requested model compared exactly (item 3: "named exactly")."""
    p = spec.get("proposer")
    if not isinstance(p, dict):
        return False
    n = spec.get("n_val")
    return (_common(spec) and p.get("label") == LUNA_LABEL and p.get("kind") == LUNA_KIND
            and p.get("model") == LUNA_MODEL and _is_int(n) and n in LUNA_NS)


def is_tpe(spec: dict) -> bool:
    """docs/h1h2-interface.md's TPE side: C3-TPE at n = 200."""
    p = spec.get("proposer")
    if not isinstance(p, dict):
        return False
    n = spec.get("n_val")
    return _common(spec) and p.get("kind") == TPE_KIND and _is_int(n) and n == SHARE_N


def scan(raw_root: Path, run_id: str, keep) -> tuple[list[tuple[Path, dict]], str | None]:
    """The loop folders of ``raw_root/run_id/loops`` whose spec.json ``keep`` selects, each with that spec, and the
    text of the first selection problem met (None if there is none): no loops folder, or one that cannot be listed; a
    loop folder whose spec.json cannot be read, whatever the exception (it cannot be classified); a selected folder
    that is not its spec's loop id, or whose loop id cannot be made (kept, so that its truncated_K_rule is checked
    too). Only spec.json is read here, every folder's, past a problem; no ``Exception`` leaves (``compute_points``
    checks the K rule on what is returned before any problem raises)."""
    loops = Path(raw_root) / run_id / "loops"
    try:
        listed = sorted(d for d in loops.iterdir() if d.is_dir()) if loops.is_dir() else None
    except Exception as e:  # any exception, a PermissionError listing the folder included
        return [], f"the loops folder of run {run_id} cannot be listed ({type(e).__name__})"
    if listed is None:
        return [], f"no loops folder for run {run_id}"
    out, problem = [], None
    for d in listed:
        try:
            spec = _read_json(d / "spec.json")
        except Exception as e:  # any exception, a RecursionError from a deeply nested spec.json included
            problem = problem or f"{run_id}/{d.name}: spec.json unreadable ({type(e).__name__})"
            continue
        if keep(spec):  # is_luna and is_tpe only compare fields, so neither can raise
            out.append((d, spec))
            try:
                named = d.name == loop_id(spec)
            except Exception:  # a field whose text cannot be made (a RecursionError) names no folder
                named = False
            if not named:
                problem = problem or f"{run_id}/{d.name}: the folder is not the spec's loop id"
    return out, problem


def select(raw_root: Path, run_id: str, keep) -> list[Path]:
    """``scan``'s selected loop folders; its first selection problem, if any, raises."""
    chosen, problem = scan(raw_root, run_id, keep)
    if problem is not None:
        raise CheckError(problem)
    return [d for d, _ in chosen]


# ---------------------------------------------------------------------------------------------------- one loop
@dataclass(frozen=True)
class LoopValues:
    loop: str
    instance: str
    draw: int
    n: int
    V0: float
    VK: float
    T0: float
    TK: float
    sigma0: float

    @property
    def cell(self) -> tuple[str, int]:
        return (self.instance, self.draw)

    @property
    def su(self) -> float:
        """One SU in metric units, by this loop's own σ0: σ0/√n (PREREG §4.1, line 207; §4.2, line 220)."""
        return self.sigma0 / math.sqrt(self.n)

    @property
    def optimism(self) -> float:
        """E1 in metric units: (V_0 − V_K) − (T_0 − T_K) (PREREG §6.1, line 698)."""
        return (self.V0 - self.VK) - (self.T0 - self.TK)

    @property
    def optimism_su(self) -> float:
        return self.optimism / self.su

    @property
    def share_contrast_su(self) -> float:
        """H2's per-loop share contrast, 0.5·(V_0 − V_K) − (T_0 − T_K), in SU (PREREG §6.1, line 709)."""
        return (0.5 * (self.V0 - self.VK) - (self.T0 - self.TK)) / self.su


def walk(recs: list[dict], where: str) -> None:
    """The record sequence as the harness writes it (``loop.Loop._finish`` and ``_commit_index0``; checked here, not
    imported): attempts 0, 1, 2, ... in order; index 0 the starting incumbent (the starter: valid, accepted, no
    parent, k = 0); after it, each attempt's parent is the incumbent at proposal time, an accepted attempt is valid
    and becomes the incumbent (``incumbent_after`` = its own index), any other keeps it; the counting index k never
    falls and grows by at most 1 per attempt (``rules.counting_index``: t or a)."""
    if not recs:
        raise CheckError(f"{where}: no committed records")
    for i, r in enumerate(recs):
        if not _is_int(r.get("a")) or r["a"] != i:
            raise CheckError(f"{where}: attempt indices are not 0, 1, 2, ...")
        if not _is_int(r.get("k")):
            raise CheckError(f"{where}: a{i} has no counting index")
    r0 = recs[0]
    if not (r0.get("proposer_kind") == "starter" and r0.get("status") == "valid" and r0.get("accepted") is True
            and r0.get("parent_attempt") is None and r0.get("incumbent_after") == 0 and r0["k"] == 0):
        raise CheckError(f"{where}: index 0 is not the starter as the starting incumbent")
    inc = 0
    for prev, r in zip(recs, recs[1:]):
        a = r["a"]
        if not 0 <= r["k"] - prev["k"] <= 1:
            raise CheckError(f"{where}: a{a}'s counting index does not follow a{a - 1}'s")
        if r.get("parent_attempt") != inc:
            raise CheckError(f"{where}: a{a}'s parent is not the incumbent at its proposal")
        acc = r.get("accepted")
        if acc is True:
            if r.get("status") != "valid" or r.get("incumbent_after") != a:
                raise CheckError(f"{where}: a{a} is accepted but not a valid new incumbent")
            inc = a
        elif acc is False:
            if r.get("incumbent_after") != inc:
                raise CheckError(f"{where}: a{a} is not accepted but moves the incumbent")
        else:
            raise CheckError(f"{where}: a{a}'s accepted flag is not a boolean")


def check_K_rule(rule, where: str) -> None:
    """A selected loop is read only under ``truncated_K_rule`` ``carry_forward`` (PREREG §9.4, line 1200); any other
    rule, or none, raises with the fixed code ``REASON_K_RULE``."""
    if type(rule) is not str or rule != TRUNCATED_K_RULE:
        raise CheckError(f"{where}: the spec's truncated_K_rule is not carry_forward", code=REASON_K_RULE)


def read_at_K(recs: list[dict], K: int, exit_reason, rule, where: str) -> int:
    """The incumbent's attempt index at the read K, by the loop spec's own ``truncated_K_rule`` (``rule``), which is
    read only when it is ``carry_forward`` (PREREG §9.4, line 1200): any other rule raises with the fixed code
    ``REASON_K_RULE``, whether or not this read would need it. Harness rule followed (``rules.read_at_K``): each
    record's k already follows the spec's counting, so the read is the ``incumbent_after`` of the last record with
    k ≤ K; above the k a loop reached, only a loop that loop.json says ended ``truncated`` is read, and carry-forward
    reads its final incumbent as K."""
    check_K_rule(rule, where)
    if K <= recs[-1]["k"]:
        return [r for r in recs if r["k"] <= K][-1]["incumbent_after"]
    if exit_reason != "truncated":
        raise CheckError(f"{where}: k reached is below K and the loop did not end truncated")
    return recs[-1]["incumbent_after"]


def full_set_T(recs: list[dict], inc: int, prefix_scored: bool, where: str) -> float:
    """The incumbent's T on the full private set. Index 0's T is on the full set (the starter is scored on the full
    stream). For a prefix-scored loop an accepted proposal's T_ll may be on the prefix rows only, so its full-set T is
    "its parent's minus its dT_full" (PREREG §6.1, line 715; design §2.6), chained from index 0 along the incumbents
    (dT = T(parent) − T(child), PREREG §4.2, line 231). Where a chained record's own T_ll is on as many rows as index
    0's (the full set), the two must agree to 1e-10, or the reading is wrong and this raises."""
    chain, a = [], inc
    while a != 0:
        r = recs[a]
        if r.get("accepted") is not True or not _is_int(r.get("parent_attempt")) or not 0 <= r["parent_attempt"] < a:
            raise CheckError(f"{where}: the incumbent chain breaks at a{a}")
        chain.append(r)
        a = r["parent_attempt"]
    r0 = recs[0]
    T = _num(r0.get("T_ll"), f"{where} a0 T_ll")
    full_rows = r0.get("T_rows")
    if not prefix_scored:  # full scoring: every scored T_ll is on the full set
        return T if inc == 0 else _num(recs[inc].get("T_ll"), f"{where} a{inc} T_ll")
    for r in reversed(chain):
        T = T - _num(r.get("dT_full"), f"{where} a{r['a']} dT_full")
        if full_rows is not None and r.get("T_rows") == full_rows and r.get("T_ll") is not None:
            if abs(_num(r["T_ll"], f"{where} a{r['a']} T_ll") - T) > 1e-10:
                raise CheckError(f"{where}: a{r['a']}'s full-set T_ll disagrees with its chained T")
    return T


def loop_values(loop_dir: Path, K: int = K_READ) -> LoopValues:
    """One done loop's V_0, V_K, T_0, T_K (full set) and σ0 at the read K."""
    loop_dir = Path(loop_dir)
    where = f"{loop_dir.parent.parent.name}/{loop_dir.name}"
    spec = _read_json(loop_dir / "spec.json")
    check_K_rule(spec.get("truncated_K_rule"), where)  # first here too (compute_points checks every spec before)
    info = _read_json(loop_dir / "loop.json")
    recs = read_committed_jsonl(loop_dir / "proposals.jsonl")
    if info.get("done") is not True:
        raise CheckError(f"{where}: not done")
    reason = info.get("exit_reason")
    if reason not in ("done", "truncated") or info.get("truncated") is not (reason == "truncated"):
        raise CheckError(f"{where}: loop.json's exit is not done or truncated")
    walk(recs, where)
    for r in recs:
        if r.get("loop_id") != loop_dir.name or r.get("n_val") != spec.get("n_val"):
            raise CheckError(f"{where}: a{r['a']} is not this loop's record")
    # loop.json is the loop's exit summary (``loop.Loop._exit``): its fields must be the records' own
    if info.get("K_reached") != recs[-1]["k"] or info.get("final_incumbent") != recs[-1]["incumbent_after"]:
        raise CheckError(f"{where}: loop.json does not match the records")
    if reason == "done" and recs[-1]["k"] < spec.get("K"):
        raise CheckError(f"{where}: loop.json says done below K")
    inc = read_at_K(recs, K, reason, spec.get("truncated_K_rule"), where)
    fs = spec.get("full_scoring")
    if fs not in ("all", "near_delta", "accepted_or_near_delta"):
        raise CheckError(f"{where}: unknown full_scoring")
    T0 = _num(recs[0].get("T_ll"), f"{where} a0 T_ll")
    if info.get("T_0") is not None and _num(info["T_0"], f"{where} loop.json T_0") != T0:
        raise CheckError(f"{where}: loop.json's T_0 is not index 0's T_ll")
    sigma0 = _num(info.get("sigma0_ll"), f"{where} sigma0_ll")
    if sigma0 <= 0:
        raise CheckError(f"{where}: sigma0_ll is not positive")
    iid, draw, n = spec.get("instance_id"), spec.get("draw"), spec.get("n_val")
    if not isinstance(iid, str) or not _is_int(draw) or not _is_int(n) or n <= 0:
        raise CheckError(f"{where}: the spec's instance, draw or n is malformed")
    return LoopValues(loop=loop_dir.name, instance=iid, draw=draw, n=n,
                      V0=_num(recs[0].get("V_ll"), f"{where} a0 V_ll"),
                      VK=_num(recs[inc].get("V_ll"), f"{where} a{inc} V_ll"),
                      T0=T0, TK=full_set_T(recs, inc, fs != "all", where), sigma0=sigma0)


# -------------------------------------------------------------------------------------------------- the design
def check_design(luna: list[LoopValues], tpe: list[LoopValues]) -> None:
    """Exactly 360 luna loops and 120 TPE loops; one loop per (instance, draw, n) on each side; each n's luna cells and
    the TPE cells the same set, a full instance × draw product. σ0 and T_0 are each loop's own (PREREG's per-loop E1
    and SU): loops of one cell may record different values, and that is not checked here."""
    if len(luna) != N_LUNA or len(tpe) != N_TPE:
        raise CheckError(f"selection: {len(luna)} luna loops (expected {N_LUNA}) and {len(tpe)} TPE loops "
                         f"(expected {N_TPE})")
    by_n: dict[int, set] = {}
    for lv in luna:
        cells = by_n.setdefault(lv.n, set())
        if lv.cell in cells:
            raise CheckError(f"selection: two luna loops in cell {lv.cell} at n = {lv.n}")
        cells.add(lv.cell)
    tpe_cells = set()
    for lv in tpe:
        if lv.cell in tpe_cells:
            raise CheckError(f"selection: two TPE loops in cell {lv.cell}")
        tpe_cells.add(lv.cell)
    if sorted(by_n) != sorted(LUNA_NS):
        raise CheckError("selection: the luna loops do not cover each n")
    cells = by_n[SHARE_N]
    if any(by_n[n] != cells for n in LUNA_NS) or tpe_cells != cells:
        raise CheckError("selection: a cell lacks its partner (the luna n's and the TPE side cover different cells)")
    instances, draws = {c[0] for c in cells}, {c[1] for c in cells}
    if len(instances) * len(draws) != len(cells):
        raise CheckError("selection: the cells are not a full instance x draw product")


# -------------------------------------------------------------------------------------------------- the points
def _mean(xs: list[float]) -> float:
    if not xs:
        raise CheckError("a mean over no loops")
    m = math.fsum(xs) / len(xs)
    if not math.isfinite(m):
        raise CheckError("a mean is not finite")
    return m


def h1_slope(luna: list[LoopValues]) -> float | None:
    """PREREG §8 (lines 1128-1129): b, the least-squares slope of log E[O_n] on log n over the three per-n means of
    optimism in metric units; None when a per-n mean is ≤ 0 (§3.1, line 145)."""
    means = [(n, _mean([lv.optimism for lv in luna if lv.n == n])) for n in LUNA_NS]
    if any(m <= 0 for _, m in means):
        return None
    xs, ys = [math.log(n) for n, _ in means], [math.log(m) for _, m in means]
    xb, yb = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
    b = math.fsum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / math.fsum((x - xb) ** 2 for x in xs)
    if not math.isfinite(b):
        raise CheckError("H1's slope is not finite")
    return b


def h2_share(luna: list[LoopValues]) -> float:
    """PREREG §6.1 (line 709): the mean over the 120 luna loops at n = 200 of 0.5·(V_0 − V_K) − (T_0 − T_K) in SU."""
    return _mean([lv.share_contrast_su for lv in luna if lv.n == SHARE_N])


def tpe_contrast(luna: list[LoopValues], tpe: list[LoopValues]) -> float:
    """PREREG §3.1 (lines 124, 171) and §8 (line 1148): the mean over the shared (instance, draw) cells at n = 200 of
    luna's E1 in SU minus C3-TPE's."""
    t = {lv.cell: lv for lv in tpe}
    pairs = [(lv, t.get(lv.cell)) for lv in luna if lv.n == SHARE_N]
    if any(p is None for _, p in pairs):
        raise CheckError("a luna cell at n = 200 has no TPE partner")
    return _mean([a.optimism_su - b.optimism_su for a, b in pairs])


def compute_points(raw_root: Path) -> dict[str, float | None]:
    """The three points. truncated_K_rule is checked on every selected spec of both runs first, before any loop's
    records are read and before any selection problem raises (``scan`` lets no ``Exception`` out), so that
    ``REASON_K_RULE`` is the reason whenever a selected spec gives another rule, whatever else would also fail (the
    verdict is false either way). A selection problem in either run then raises before any loop's records are read:
    where one and a record defect are both there, errors.txt's exception is the selection problem's text, even when
    the defect is in a loop of the run scanned first; the verdict (false) and the reason codes do not depend on it."""
    chosen = {run: scan(raw_root, run, keep) for run, keep in ((LUNA_RUN, is_luna), (TPE_RUN, is_tpe))}
    for run, (loops, _) in chosen.items():
        for d, spec in loops:
            check_K_rule(spec.get("truncated_K_rule"), f"{run}/{d.name}")
    for _, problem in chosen.values():
        if problem is not None:
            raise CheckError(problem)
    luna = [loop_values(d) for d, _ in chosen[LUNA_RUN][0]]
    tpe = [loop_values(d) for d, _ in chosen[TPE_RUN][0]]
    check_design(luna, tpe)
    return {"h1_slope": h1_slope(luna), "h2_share": h2_share(luna), "tpe_contrast": tpe_contrast(luna, tpe)}


# ---------------------------------------------------------------------------------------------- the verdict rule
MISSING = object()  # a runner field that is absent (never the same as JSON null)


def runner_fields(path: Path) -> dict:
    """The three runner fields of h1h2.json; ``MISSING`` where a field (or a level above it) is absent. No other field
    is read."""
    doc = json.loads(Path(path).read_bytes().decode("utf-8"))
    out = {}
    for name, keys in FIELDS.items():
        v = doc
        for key in keys:
            v = v.get(key, MISSING) if isinstance(v, dict) else MISSING
            if v is MISSING:
                break
        out[name] = v
    return out


def pair_agrees(runner, check) -> bool:
    """docs/h1h2-interface.md's rule for one pair: they agree when both are null / undefined, or both are finite and
    |runner − check| ≤ 1e-9. Anything else disagrees. Only this bit is returned: no per-pair status code exists, so
    none can reach errors.txt and show, for example, whether H1's slope is undefined. An int too large for a float (a
    JSON 10**400) disagrees without raising: against null it disagrees before any arithmetic, so an OverflowError's
    traceback, met only against a number, would show that the other side's point is defined."""
    if runner is MISSING:
        return False
    if runner is None or check is None:
        return runner is None and check is None
    if type(runner) not in (int, float) or type(check) not in (int, float):
        return False
    try:
        if not math.isfinite(runner) or not math.isfinite(check):
            return False
        return abs(runner - check) <= TOL
    except OverflowError:
        return False


def verdict(runner: dict, check: dict) -> bool:
    """True when all three pairs agree. Which pair disagrees, and how, is not kept."""
    return all(pair_agrees(runner.get(name, MISSING), check.get(name)) for name in FIELDS)


def run(args) -> bool:
    check = compute_points(Path(args.raw_root))
    return verdict(runner_fields(Path(args.runner_output)), check)


# ---------------------------------------------------------------------------------------------- the command line
class _ArgError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """An argument parser that never prints: usage errors raise (the verdict is then false)."""

    def error(self, message):
        raise _ArgError(message)

    def exit(self, status=0, message=None):
        raise _ArgError(message or f"exit {status}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = _Parser(prog="analysis.h1h2_check", add_help=False, allow_abbrev=False)
    p.add_argument("--runner-output", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--raw-root", default=str(default_raw_root()))
    return p.parse_args(argv)


def resolve_out_dir(out_dir) -> Path:
    """``--out-dir`` resolved (``..`` and links followed), when it lies strictly under this checkout's ``results/raw/``
    (``out_root()``, gitignored); anything else raises, and the line is false with nothing written. Whether it
    already exists is checked when it is made (``main``)."""
    target, root = Path(out_dir).resolve(), out_root().resolve()
    if target == root or not target.is_relative_to(root):
        raise _ArgError("--out-dir is not under this checkout's results/raw/")
    return target


def write_errors(path: Path, text: str) -> None:
    Path(path).write_bytes(text.encode("utf-8"))


def _emit(ok: bool, stream) -> None:
    try:
        stream.write(LINE.format("true" if ok else "false") + "\n")
        stream.flush()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    console = sys.stdout
    ok = False
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        out_dir = resolve_out_dir(args.out_dir)  # strictly under this checkout's results/raw/, or the false line
        out_dir.mkdir(parents=True, exist_ok=False)  # made new; an existing folder is refused (the false line)
    except BaseException:
        _emit(False, console)
        return EXIT_FALSE
    exc, reasons = None, []
    out_buf, err_buf = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf), \
                warnings.catch_warnings():
            warnings.simplefilter("error")  # a warning is an exception here: to errors.txt, and the line is false
            ok = run(args)
        if not ok:
            reasons.append(REASON_DISAGREE)
    except BaseException as e:
        ok, exc = False, traceback.format_exc()
        if isinstance(e, CheckError) and e.code in REASONS:
            reasons.append(e.code)
    if out_buf.getvalue() or err_buf.getvalue():  # nothing here prints: what did stays off the console and out of
        ok = False                                 # errors.txt, which gets only its code
        reasons.append(REASON_OUTPUT)
    text = [ERRORS_HEADER, f"verdict: {'true' if ok else 'false'}"]
    if not ok:  # beside a false line, only fixed reason codes and exception texts
        if reasons:
            text += ["reasons:", *reasons]
        if exc is not None:
            text += ["exception:", exc.rstrip()]
    try:
        write_errors(out_dir / ERRORS, "\n".join(text) + "\n")
    except BaseException:
        ok = False
    _emit(ok, console)
    return EXIT_TRUE if ok else EXIT_FALSE


if __name__ == "__main__":
    raise SystemExit(main())
