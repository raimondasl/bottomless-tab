"""The input side of ``analysis/figures/render.py``: finding, checking and parsing each headline figure's inputs.

Standard library only, so the main project's tests import it without matplotlib (``tests/test_m4_figures.py``), and
no project code is imported, since ``render.py`` runs in its own uv project (``analysis/figures/pyproject.toml``). It
reads JSON and CSV only. The formats are learnt from the modules that write them; the constants below are copies of
theirs, and the tests check each copy against its module.

- **fig1** (PLAN.md:475, R30): ``analysis/m4_fig1.py``'s ``fig1_data.csv`` and the ``summary.json`` beside it (format
  ``bottomless-m4-fig1-v1``; Claude's choice: the CSV carries no format string, so the summary's is checked, the CSV's
  header must be the module's columns, and the CSV's points must be the summary's, value for value; the summary also
  carries the synthetic flag and the missing points).
- **fig2** (PLAN.md:476, R37 and R31): ``analysis/m4_decomposition.py boot``'s ``summary.json``
  (``bottomless-m4-decomposition-v1``), and, when given, ``analysis/m4_selection.py``'s ``summary.json``
  (``bottomless-m4-selection-v1``).
- **fig3** (PLAN.md:477, Gap 20): ``analysis/gate_figures.py figure3``'s ``figure3.json``
  (``bottomless-gate-figure3-v1``) and, when given, the ``roc`` step's ``roc.json`` of either side
  (``bottomless-gate-roc-v1``), whose every vertex is then drawn (figure3.json keeps the thinned ones only).
- **fig4** (PLAN.md:478): ``analysis/gate_figures.py figure4``'s ``figure4.json`` (``bottomless-gate-figure4-v1``)
  and, when given, ``analysis/g3_runner.py``'s ``g3.json`` (``bottomless-g3-results-v1``), whose primary test row
  ``tau`` gives τ's Holm-level interval for the subtitle (approval page section 22, item 9), quoted, not computed. It
  must be the g3.json figure4.json was drawn from: its sha256 is the one figure4.json's ``g3`` record names, and the
  row's bootstrap point and 95% interval, and its B and per-stratum τ-b where both files carry them, are
  figure4.json's.

An input whose format string is not one its figure expects is refused, as is a folder holding none of the figure's
files, a file named twice, a missing or extra input, and any field that is not of its module's shape. A refusal's text
names files and fields, never a value read from an input. A point need not lie inside its own interval (a percentile
interval need not hold its full-sample point), so that is never refused.

fig3's optional ``roc.json`` is read in the form ``gate_figures.py roc`` writes it (per curve ``fpr`` and ``tpr``
lists); if roc.json's committed form changes (results/decisions.md leaves it open), this reading must follow.

``git_info`` (for render.py's ``meta.json``) restates ``harness/gitstate.py``'s dirty-tracked first rule and its
untracked-code rule, since render.py's environment imports no project code.

``PAPER_*`` are the paper's plain names for what ``render.py --paper`` draws (the preprint draft's Table 1 and §3.2,
and its Supplement S4 and S7.5): series, gates, the decomposition's two parts and the selection summary's arm labels.
``paper_arm`` refuses an arm label with no paper name, so a code never reaches a paper figure.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIGURES = ("fig1", "fig2", "fig3", "fig4")
FORMAT = "bottomless-figures-v1"  # render.py's own summary.json
TOL = 1e-12


class Refused(ValueError):
    """The inputs cannot be read as the figure's (the message holds no value read from an input)."""


# the input formats ----------------------------------------------------------------------------------------------------
FMT_FIG1 = "bottomless-m4-fig1-v1"  # analysis/m4_fig1.py FORMAT
FMT_DECOMP = "bottomless-m4-decomposition-v1"  # analysis/m4_decomposition.py FORMAT_BOOT
FMT_SELECTION = "bottomless-m4-selection-v1"  # analysis/m4_selection.py FORMAT
FMT_FIG3 = "bottomless-gate-figure3-v1"  # analysis/gate_figures.py cmd_figure3
FMT_ROC = "bottomless-gate-roc-v1"  # analysis/gate_figures.py cmd_roc
FMT_FIG4 = "bottomless-gate-figure4-v1"  # analysis/gate_figures.py cmd_figure4
FMT_G3 = "bottomless-g3-results-v1"  # analysis/g3_runner.py RESULTS_FORMAT
ACCEPTS = {"fig1": {FMT_FIG1: "fig1_summary"},
           "fig2": {FMT_DECOMP: "decomposition", FMT_SELECTION: "selection"},
           "fig3": {FMT_FIG3: "figure3", FMT_ROC: "roc"},
           "fig4": {FMT_FIG4: "figure4", FMT_G3: "g3"}}
FOLDER_FILES = {"fig1": ("fig1_data.csv", "summary.json"), "fig2": ("summary.json",),
                "fig3": ("figure3.json", "roc.json"), "fig4": ("figure4.json", "g3.json")}
HOLM_SOURCE = ("g3.json's primary test row 'tau': its bootstrap reading's interval at its interval_level (the row's "
               "Holm step, as analysis/inference.py's holm_decide writes it through analysis/g3_runner.py, re-derived "
               "by analysis/g3_rederive.py's holm), quoted, not computed")

# analysis/m4_fig1.py
FIG1_CSV = "fig1_data.csv"
FIG1_CSV_FIELDS = ("series", "label", "n_val", "K", "point", "ci95_lo", "ci95_hi", "se", "B", "interval", "source",
                   "source_key", "machines")
FIG1_SERIES = ("luna", "c2", "c3-tpe", "c3-random", "c1-acc")
FIG1_EXPECTED_N = (200, 2000, 20000)
FIG1_CAPTION = "Comparisons across machines are confounded by machine."
FIG1_NOTE = ("Points: means; bars: 95% intervals (two-stage cluster bootstrap over instances, then loops; C1-acc: "
             "inverse-variance pool over instances, mean ± 1.96 SE, G0 run k1-g0-20261002). Points are offset "
             "sideways within each n so the bars do not overlap.")  # m4_fig1.note_text's fixed part

# analysis/m4_decomposition.py (arm labels: <arm>/<disclosure or experiment>/K<loop K>/<proposer label>)
LUNA_ARM = "F1/m2-f1-grid/K100/luna-flex"  # harness/configs/m2-f1-grid.json: experiment, K, proposer label
LUNA_K300_ARM = "F1/m2-k300/K300/luna-flex"  # harness/configs/m2-k300.json
LUNA_KS = (10, 30, 100)
K300 = 300
FIG2_EXPECTED_N = (200, 2000, 20000)
DECOMP_QUANTITIES = ("S_K_SU", "A_K_SU")
DECOMP_SUBSET = "all"
PRIMARY_CANDIDATES = "valid"  # loop_replay.CANDIDATE_SETS[0], m4_decomposition's default

# analysis/gate_figures.py and analysis/post_freeze.py
REFERENCE_GATE = "effect_size_k1"  # post_freeze.REFERENCE
EVERY_EDIT_GATES = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar",
                    "llm_judge")  # post_freeze.EVERY_EDIT (= TAU_GATES)
SAMPLED_GATES = ("train_cv", "fresh_seed", "fresh_agent_recovery", "occam_B32")  # gate_figures.SAMPLED_GATES
FIGURE_GATES = ("greedy", "effect_size_k1", "split_validation", "train_cv", "fresh_seed", "thresholdout", "reuse_sign",
                "bonferroni_mcnemar", "llm_judge", "fresh_agent_recovery", "occam_B32")  # gate_figures.FIGURE_GATES
TAU_GATES = EVERY_EDIT_GATES
FIG3_PANELS = (("scm", "n=200"), ("scm", "n=2000"), ("scm", "n>=2000"), ("real", "n=200"), ("real", "n=2000"))
TWO_STRATA = ("n=200", "n=2000")  # post_freeze.TWO_STRATA
SIDES = ("scm", "real")
DESCRIPTIVE = "descriptive"
LABEL_SOURCE = {"exploratory; outside BH": "PREREG.md:680", "exploratory": "PREREG.md:1012"}  # gate_figures'

# the paper's names (render.py --paper): the preprint draft's Table 1 as of 2026-12-04 (gates: its wording without
# the gate number, citation and * and † marks; greedy's row is the raw validation gain, dV), §3.2 (arms and controls)
# and Supplement S4 and S7.5 (the selection summary's arms, in the order drawn)
PAPER_FIG1 = {"luna": "gpt-6-luna greedy loops", "c2": "seed-swap noise proposer", "c3-tpe": "TPE search",
              "c3-random": "random search", "c1-acc": "boosting attack"}
PAPER_GATES = {"greedy": "Greedy acceptance (dV)", "effect_size_k1": "Effect-size, the reference",
               "split_validation": "Split validation", "train_cv": "Training CV",
               "fresh_seed": "Fresh-seed replay", "thresholdout": "Thresholdout", "reuse_sign": "REUSE sign test",
               "bonferroni_mcnemar": "Bonferroni-McNemar", "llm_judge": "LLM judge",
               "fresh_agent_recovery": "Fresh-agent recovery", "occam_B32": "Compress-and-reproduce"}
PAPER_DECOMP = {"S_K_SU": "selection on noise", "A_K_SU": "loop adaptivity", "k300": "K = 300 subset"}
PAPER_ARMS = {  # analysis/inference.py arm_of labels: <arm>/<disclosure>/K<loop K>/<proposer label>
    "F1/D1/K100/luna-flex": "gpt-6-luna, full score",
    "F0/D1/K100/luna-flex": "gpt-6-luna, CV-only",
    "F3/D1/K100/luna-flex": "gpt-6-luna, one-bit",
    "F1/D2/K100/luna-flex": "gpt-6-luna, family-disclosing prompt",
    "F1/D1/K300/luna-flex": "gpt-6-luna, K = 300 subset",
    "F1-fresh-seed/D1/K100/luna-flex": "gpt-6-luna, gated: fresh-seed replay",
    "F1-train-cv/D1/K100/luna-flex": "gpt-6-luna, gated: training CV",
    "F1/D1/K100/glm-low": "GLM-5.3",
    "F1/D1/K100/c2": "seed-swap noise proposer",
    "F1/D1/K100/c3t": "TPE search",
    "F1/D1/K100/c3r": "random search",
    "F1/D1/K100/c5": "random-edit chain",
}


def paper_arm(arm: str) -> str:
    """The paper's name of a selection summary's arm label; refused when it has none (the label is not named)."""
    if arm not in PAPER_ARMS:
        raise Refused("the selection summary holds an arm label with no paper name (figdata.PAPER_ARMS)")
    return PAPER_ARMS[arm]


# harness/gitstate.py (git_info below restates its untracked-code rule)
GIT_CODE_DIRS = ("harness", "controls", "bottomless", "analysis", "tests", "instances", "real", "gates")
GIT_CODE_FILES = ("pyproject.toml", "uv.lock")
GIT_IMPORTABLE = (".py", ".pyd", ".so")


# small helpers ----------------------------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    return sha256_bytes(Path(p).read_bytes())


def rel(p) -> str:
    """A path relative to the repository root; outside it, ``outside-repo/`` and at most its last two parts, leaving
    out the home folder, every folder above it and any part holding the home folder's name (as
    ``analysis/m4_decomposition.py``'s ``rel``), so that no absolute or home path is written."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        home = Path.home().resolve()
        name = home.name.casefold()

        def keep(q: Path) -> bool:
            return bool(q.name) and q != home and q not in home.parents and not (name and name in q.name.casefold())

        return "/".join(["outside-repo", *(q.name for q in (p.parent, p) if keep(q))])


def _num(x, what: str, *, null: bool = False) -> float | None:
    """A finite number (``null``: or None)."""
    if x is None and null:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise Refused(f"{what} is not a finite number")
    return float(x)


def _int(x, what: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise Refused(f"{what} is not an integer")
    return x


def _str(x, what: str) -> str:
    if not isinstance(x, str) or not x:
        raise Refused(f"{what} is not a text")
    return x


def _pair(x, what: str) -> tuple[float | None, float | None]:
    """An interval ``[lo, hi]`` whose ends may be None; None itself is (None, None)."""
    if x is None:
        return None, None
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise Refused(f"{what} is not a [lo, hi] pair")
    lo, hi = (_num(v, what, null=True) for v in x)
    if lo is not None and hi is not None and lo > hi:
        raise Refused(f"{what}'s ends are in the wrong order")
    return lo, hi


def _list(x, what: str) -> list:
    if not isinstance(x, list):
        raise Refused(f"{what} is not a list")
    return x


def _dict(x, what: str) -> dict:
    if not isinstance(x, dict):
        raise Refused(f"{what} is not an object")
    return x


def same(a: float | None, b: float | None, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def trapezoid_auc(fpr, tpr) -> float | None:
    """The trapezoid area under ROC vertices (as ``gate_figures.trapezoid_auc``: ``math.fsum``)."""
    if fpr is None or tpr is None or len(fpr) != len(tpr) or len(fpr) < 2:
        return None
    return math.fsum((fpr[k] - fpr[k - 1]) * (tpr[k] + tpr[k - 1]) / 2.0 for k in range(1, len(fpr)))


# finding and reading the inputs ---------------------------------------------------------------------------------------
def resolve(figure: str, given) -> list[Path]:
    """Each ``--in``: a file as given, or a folder: the figure's files it holds (``FOLDER_FILES``). Refused: a path
    that does not exist, a folder holding none of them, and one file named twice."""
    if figure not in FIGURES:
        raise Refused(f"the figure is one of {', '.join(FIGURES)}")
    if not given:
        raise Refused("no --in given")
    out: list[Path] = []
    for g in given:
        p = Path(g)
        if p.is_dir():
            hits = [p / n for n in FOLDER_FILES[figure] if (p / n).is_file()]
            if not hits:
                raise Refused(f"{rel(p)} holds none of {figure}'s files ({', '.join(FOLDER_FILES[figure])})")
            out += hits
        elif p.is_file():
            out.append(p)
        else:
            raise Refused(f"{rel(p)} does not exist")
    seen: set[str] = set()
    for p in out:
        k = os.path.normcase(str(p.resolve()))
        if k in seen:
            raise Refused(f"{rel(p)} is named twice")
        seen.add(k)
    return out


def read_inputs(figure: str, paths: list[Path]) -> dict[str, list[dict]]:
    """Every input by its role: fig1's CSV by its name, each JSON file by its ``format`` string, which must be one
    the figure accepts (``ACCEPTS``). Each entry holds the file's repo-relative path, sha256 and parsed content."""
    roles: dict[str, list[dict]] = {}
    for p in paths:
        data = p.read_bytes()
        ent = {"path": rel(p), "sha256": sha256_bytes(data), "file": p}
        if p.suffix.lower() == ".csv":
            if figure != "fig1":
                raise Refused(f"{rel(p)}: {figure} reads no CSV file")
            try:
                ent["data"] = data.decode("utf-8")
            except UnicodeDecodeError:
                raise Refused(f"{rel(p)} is not UTF-8 text") from None
            ent["format"] = "csv"
            roles.setdefault("fig1_csv", []).append(ent)
            continue
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused(f"{rel(p)} is not a JSON file") from None
        fmt = obj.get("format") if isinstance(obj, dict) else None
        if fmt not in ACCEPTS[figure]:
            raise Refused(f"{rel(p)}: its format string is not one {figure} reads ({', '.join(ACCEPTS[figure])})")
        ent.update(data=obj, format=fmt)
        roles.setdefault(ACCEPTS[figure][fmt], []).append(ent)
    return roles


def _one(roles: dict, role: str, what: str, *, required: bool = True) -> dict | None:
    got = roles.get(role) or []
    if len(got) > 1:
        raise Refused(f"two {what} inputs given ({', '.join(e['path'] for e in got)})")
    if not got:
        if required:
            raise Refused(f"no {what} input given")
        return None
    return got[0]


def load(figure: str, given) -> dict:
    """The figure's parsed data (``fig1_data`` ... ``fig4_data``) and its inputs (path, sha256, format, role)."""
    roles = read_inputs(figure, resolve(figure, given))
    inputs = [{"role": r, "path": e["path"], "sha256": e["sha256"], "format": e["format"]}
              for r, es in roles.items() for e in es]
    if figure == "fig1":
        c = _one(roles, "fig1_csv", f"{FIG1_CSV}")
        s = _one(roles, "fig1_summary", f"m4_fig1 summary.json ({FMT_FIG1})")
        if Path(c["file"]).name != FIG1_CSV:
            raise Refused(f"{c['path']}: fig1's CSV is analysis/m4_fig1.py's {FIG1_CSV}")
        data = fig1_data(c["data"], s["data"])
    elif figure == "fig2":
        d = _one(roles, "decomposition", f"m4_decomposition boot summary ({FMT_DECOMP})")
        s = _one(roles, "selection", f"m4_selection summary ({FMT_SELECTION})", required=False)
        data = fig2_data(d["data"], None if s is None else s["data"])
    elif figure == "fig3":
        f = _one(roles, "figure3", f"figure3.json ({FMT_FIG3})")
        rocs = {}
        for e in roles.get("roc") or []:
            side = e["data"].get("side")
            if side not in SIDES:
                raise Refused(f"{e['path']}: its side is not scm or real")
            if side in rocs:
                raise Refused(f"two roc.json inputs of one side given ({rocs[side]['path']}, {e['path']})")
            rocs[side] = e
        data = fig3_data(f["data"], {side: (e["data"], e["sha256"], e["path"]) for side, e in rocs.items()})
    else:
        f = _one(roles, "figure4", f"figure4.json ({FMT_FIG4})")
        g = _one(roles, "g3", f"g3.json ({FMT_G3})", required=False)
        data = fig4_data(f["data"], None if g is None else (g["data"], g["sha256"], g["path"]))
    extra = sorted(set(roles) - {"fig1_csv", "fig1_summary", "decomposition", "selection", "figure3", "roc", "figure4",
                                 "g3"})
    if extra:  # pragma: no cover - ACCEPTS names every role
        raise Refused(f"unexpected inputs: {extra}")
    return {"figure": figure, "inputs": inputs, "data": data}


# fig1 -----------------------------------------------------------------------------------------------------------------
def _cell_num(v: str, what: str, *, null: bool = True) -> float | None:
    if v == "":
        if null:
            return None
        raise Refused(f"{what} is empty")
    try:
        x = float(v)
    except ValueError:
        raise Refused(f"{what} is not a number") from None
    if not math.isfinite(x):
        raise Refused(f"{what} is not a finite number")
    return x


def fig1_note(missing: list[dict]) -> str:
    """The figure's note, as ``analysis/m4_fig1.py``'s ``note_text`` writes it."""
    note = FIG1_NOTE
    if missing:
        note += " Not in the inputs: " + "; ".join(f"{m['series']} at n = {m['n_val']:,}" for m in missing) + "."
    return note


def fig1_data(csv_text: str, summary: dict) -> dict:
    """Figure 1's series from ``fig1_data.csv``, checked against its ``summary.json``: the header is the module's
    columns, the series its five, one row per (series, n), and the rows the summary's points value for value; the
    labels are the summary's ``series`` labels (a series with no point keeps its label), and each CSV row's label must
    be its series'; the missing points are the expected (series, n) the CSV lacks, which must be the summary's
    ``missing``."""
    rows = list(csv.reader(io.StringIO(csv_text, newline="")))
    if not rows or tuple(rows[0]) != FIG1_CSV_FIELDS:
        raise Refused(f"the CSV's header is not analysis/m4_fig1.py's columns ({FIG1_CSV})")
    if not isinstance(summary, dict) or summary.get("format") != FMT_FIG1:
        raise Refused(f"the fig1 summary is not a {FMT_FIG1} file")
    if summary.get("caption") != FIG1_CAPTION:
        raise Refused("the fig1 summary's caption is not analysis/m4_fig1.py's")
    pts, seen = [], set()
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(FIG1_CSV_FIELDS):
            raise Refused(f"CSV line {i} has not {len(FIG1_CSV_FIELDS)} fields")
        d = dict(zip(FIG1_CSV_FIELDS, r))
        if d["series"] not in FIG1_SERIES:
            raise Refused(f"CSV line {i}: its series is not one of figure 1's ({', '.join(FIG1_SERIES)})")
        try:
            n = int(d["n_val"])
        except ValueError:
            raise Refused(f"CSV line {i}: n_val is not an integer") from None
        if n <= 0:
            raise Refused(f"CSV line {i}: n_val is not positive")
        if (d["series"], n) in seen:
            raise Refused(f"CSV line {i}: a second row of one series at one n")
        seen.add((d["series"], n))
        lo, hi = _cell_num(d["ci95_lo"], f"CSV line {i} ci95_lo"), _cell_num(d["ci95_hi"], f"CSV line {i} ci95_hi")
        if (lo is None) != (hi is None) or (lo is not None and lo > hi):
            raise Refused(f"CSV line {i}: its interval is not a [lo, hi] pair")
        pts.append({"series": d["series"], "label": _str(d["label"], f"CSV line {i} label"), "n_val": n,
                    "point": _cell_num(d["point"], f"CSV line {i} point", null=False), "ci95_lo": lo, "ci95_hi": hi,
                    "source": d["source"], "interval": d["interval"]})
    sp = _list(summary.get("points"), "the fig1 summary's points")
    want = []
    for j, p in enumerate(sp):
        p = _dict(p, f"the fig1 summary's point {j}")
        want.append((p.get("series"), p.get("n_val"), _num(p.get("point"), f"the fig1 summary's point {j}"),
                     _num(p.get("ci95_lo"), f"the fig1 summary's point {j} ci95_lo", null=True),
                     _num(p.get("ci95_hi"), f"the fig1 summary's point {j} ci95_hi", null=True)))
    if want != [(p["series"], p["n_val"], p["point"], p["ci95_lo"], p["ci95_hi"]) for p in pts]:
        raise Refused(f"the CSV's points are not its summary.json's ({FIG1_CSV} and summary.json are not one run's)")
    ss = _list(summary.get("series"), "the fig1 summary's series")
    if [x.get("id") if isinstance(x, dict) else None for x in ss] != list(FIG1_SERIES):
        raise Refused(f"the fig1 summary's series are not figure 1's five in order ({', '.join(FIG1_SERIES)})")
    labels = {x["id"]: _str(x.get("label"), f"the fig1 summary's {x['id']} label") for x in ss}
    for p in pts:
        if p["label"] != labels[p["series"]]:
            raise Refused(f"a CSV row's label is not its series' label in the fig1 summary ({p['series']})")
    missing = [{"series": s, "n_val": n} for s in FIG1_SERIES for n in FIG1_EXPECTED_N if (s, n) not in seen]
    if missing != summary.get("missing"):
        raise Refused("the CSV's missing points are not its summary.json's")
    synthetic = summary.get("g3_synthetic")
    if not isinstance(synthetic, bool):
        raise Refused("the fig1 summary's g3_synthetic is not true or false")
    series = [{"id": s, "label": labels[s], "index": i,
               "points": sorted((p for p in pts if p["series"] == s), key=lambda p: p["n_val"])}
              for i, s in enumerate(FIG1_SERIES)]
    return {"series": series, "missing": missing, "synthetic": synthetic, "caption": FIG1_CAPTION,
            "note": fig1_note(missing), "role": summary.get("role"), "run_id": summary.get("run_id"),
            "statistics": summary.get("statistics"), "ns": list(FIG1_EXPECTED_N)}


# fig2 -----------------------------------------------------------------------------------------------------------------
def _reading(x, what: str) -> dict:
    """One of m4_decomposition's or m4_selection's readings: point (None when undefined) and its 95% interval."""
    x = _dict(x, what)
    lo, hi = _pair(x.get("ci95"), f"{what} ci95")
    return {"point": _num(x.get("point"), f"{what} point", null=True), "ci95_lo": lo, "ci95_hi": hi}


def fig2_data(decomp: dict, selection: dict | None) -> dict:
    """Figure 2: S_K and A_K (SU) of the luna grid's arm label at K = 10, 30 and 100, and of the K = 300 subset's arm
    label at K = 300 where present, per n, from the decomposition's ``all`` subset; and, when given, R31's SQ per
    (namespace, arm, n) from the selection summary's ``all`` subset. Refused: a decomposition with no row of the luna
    grid, a candidate set other than ``valid`` (R46's sensitivity), two rows of one (arm, n, K), and a selection
    summary that is a sensitivity reading (Claude's choices: a headline figure reads the primary readings).
    ``missing`` lists (n, K, quantity, loop set, ``what``): ``point``, a grid point the input lacks or a K = 300 row
    present with a null point; ``interval``, a point drawn with no interval."""
    if not isinstance(decomp, dict) or decomp.get("format") != FMT_DECOMP:
        raise Refused(f"the decomposition summary is not a {FMT_DECOMP} file")
    if decomp.get("candidates") != PRIMARY_CANDIDATES:
        raise Refused(f"the decomposition summary's candidate set is not {PRIMARY_CANDIDATES!r} (a sensitivity "
                      f"reading); figure 2 reads the primary one")
    rows = _list(decomp.get("rows"), "the decomposition summary's rows")
    got: dict[tuple, dict] = {}
    for j, r in enumerate(rows):
        r = _dict(r, f"decomposition row {j}")
        arm, n, K, sub = r.get("arm"), r.get("n_val"), r.get("K"), r.get("subset")
        if sub != DECOMP_SUBSET or n == "all" or arm not in (LUNA_ARM, LUNA_K300_ARM):
            continue
        n, K = _int(n, f"decomposition row {j} n_val"), _int(K, f"decomposition row {j} K")
        if not ((arm == LUNA_ARM and K in LUNA_KS) or (arm == LUNA_K300_ARM and K == K300)):
            continue
        if (arm, n, K) in got:
            raise Refused(f"the decomposition summary has two rows of one arm label at one n and K (row {j})")
        got[(arm, n, K)] = {"arm": arm, "n_val": n, "K": K, "loops": r.get("loops"),
                            "settings_pooled": bool(r.get("settings_pooled")),
                            **{q: _reading(r.get(q), f"decomposition row {j} {q}") for q in DECOMP_QUANTITIES}}
    if not any(a == LUNA_ARM for a, _, _ in got):
        raise Refused(f"the decomposition summary holds no row of the luna grid's arm label ({LUNA_ARM}, subset "
                      f"'all')")
    panels, missing, k300 = [], [], []
    for n in FIG2_EXPECTED_N:
        pts = []
        for arm, Ks, loop_set in ((LUNA_ARM, LUNA_KS, "grid"), (LUNA_K300_ARM, (K300,), "k300")):
            for K in Ks:
                r = got.get((arm, n, K))
                for q in DECOMP_QUANTITIES:
                    e = None if r is None else r[q]
                    where = {"n_val": n, "K": K, "quantity": q, "loop_set": loop_set}
                    if e is None or e["point"] is None:
                        if loop_set == "grid" or r is not None:  # the K = 300 point: missing where its row is present
                            missing.append({**where, "what": "point"})
                        continue
                    if e["ci95_lo"] is None or e["ci95_hi"] is None:
                        missing.append({**where, "what": "interval"})  # drawn without a bar
                    pts.append({"quantity": q, "K": K, "loop_set": loop_set, "arm": arm, "loops": r["loops"], **e})
                if loop_set == "k300" and r is not None:
                    k300.append(n)
        panels.append({"n_val": n, "points": pts})
    pooled = sorted({r["arm"] for r in got.values() if r["settings_pooled"]})
    sel = None if selection is None else selection_data(selection)
    return {"panels": panels, "missing": missing, "k300_present": sorted(set(k300)), "settings_pooled": pooled,
            "candidates": decomp.get("candidates"), "B": decomp.get("B"), "seed": decomp.get("seed"),
            "role": decomp.get("role"), "label": decomp.get("label"), "run_id": decomp.get("run_id"),
            "statistics": decomp.get("statistics"), "selection": sel, "ns": list(FIG2_EXPECTED_N)}


def selection_data(s: dict) -> dict:
    if not isinstance(s, dict) or s.get("format") != FMT_SELECTION:
        raise Refused(f"the selection summary is not a {FMT_SELECTION} file")
    if s.get("sensitivity"):
        raise Refused("the selection summary is a sensitivity reading (its edit flag or dT rows); figure 2 reads "
                      "the primary one")
    rows, seen = [], set()
    for j, r in enumerate(_list(s.get("rows"), "the selection summary's rows")):
        r = _dict(r, f"selection row {j}")
        if r.get("subset") != "all":
            continue
        key = (str(r.get("namespace")), _str(r.get("arm"), f"selection row {j} arm"),
               _int(r.get("n_val"), f"selection row {j} n_val"))
        if key in seen:
            raise Refused(f"the selection summary has two rows of one (namespace, arm, n) (row {j})")
        seen.add(key)
        sq = _reading((_dict(r.get("selection"), f"selection row {j} selection")).get("SQ"), f"selection row {j} SQ")
        rows.append({"namespace": key[0], "arm": key[1], "n_val": key[2], "gated": bool(r.get("gated")),
                     "gate": r.get("gate"), "machine_mix": bool(r.get("machine_mix")), "loops": r.get("loops"),
                     "SQ": sq})
    if not rows:
        raise Refused("the selection summary has no row of the subset 'all'")
    rows.sort(key=lambda r: (r["namespace"], r["arm"], r["n_val"]))
    return {"rows": rows, "namespaces": sorted({r["namespace"] for r in rows}), "K": s.get("K"), "B": s.get("B"),
            "exploratory": bool(s.get("exploratory")), "role": s.get("role"), "run_id": s.get("run_id"),
            "statistic": s.get("statistic"), "statistic_status": s.get("statistic_status"),
            "readings": s.get("readings"), "not_shown": s.get("not_shown"),
            "undefined": [{"namespace": r["namespace"], "arm": r["arm"], "n_val": r["n_val"]} for r in rows
                          if r["SQ"]["point"] is None]}


# fig3 -----------------------------------------------------------------------------------------------------------------
def _vertices(xy, what: str) -> list[tuple[float, float]]:
    out = []
    for v in _list(xy, what):
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise Refused(f"{what} holds a vertex that is not an (FPR, TPR) pair")
        a, b = _num(v[0], what), _num(v[1], what)
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
            raise Refused(f"{what} holds a vertex outside the unit square")
        out.append((a, b))
    return out


def fig3_data(fig: dict, rocs: dict[str, tuple[dict, str, str]] | None = None) -> dict:
    """Figure 3 from ``figure3.json``: five ROC panels (SCM n = 200, 2,000, >= 2,000; real n = 200, 2,000) of the
    eleven figure gates, and the dot plot of each gate's matched_dfpr with its 95% interval per panel. With a side's
    ``roc.json`` (its sha256 must be the one figure3.json records for that side), that side's curves are drawn from
    its every vertex, each checked against figure3.json's curve (edits, edit set, first and last vertex, and the
    trapezoid AUC to 1e-12)."""
    rocs = rocs or {}
    if not isinstance(fig, dict) or fig.get("format") != FMT_FIG3:
        raise Refused(f"the figure 3 input is not a {FMT_FIG3} file")
    if tuple(fig.get("gates") or ()) != FIGURE_GATES:
        raise Refused("figure3.json's gates are not the figure's eleven (gate_figures.FIGURE_GATES)")
    ci = _dict(fig.get("ci"), "figure3.json's ci")
    if not all(same(_num(ci.get(s), f"figure3.json's {s} interval level", null=True), 0.95) for s in SIDES):
        raise Refused("figure3.json's interval levels are not 0.95")
    panels_in = _list(fig.get("panels"), "figure3.json's panels")
    if any(not isinstance(p, dict) for p in panels_in) or \
            [(p.get("side"), p.get("stratum")) for p in panels_in] != list(FIG3_PANELS):
        raise Refused("figure3.json's panels are not SCM n=200, n=2000, n>=2000 and real n=200, n=2000")
    recorded = _dict(fig.get("roc"), "figure3.json's roc record")
    roc_curves = {}
    for side, (roc, sha, path) in rocs.items():
        if not isinstance(roc, dict) or roc.get("format") != FMT_ROC:
            raise Refused(f"{path} is not a {FMT_ROC} file")
        if (_dict(recorded.get(side), f"figure3.json's {side} roc record")).get("roc_sha256") != sha:
            raise Refused(f"{path} is not the {side} roc.json figure3.json was drawn from (its sha256 differs)")
        for j, c in enumerate(_list(roc.get("curves"), f"{path}'s curves")):
            c = _dict(c, f"{path} curve {j}")
            roc_curves[(side, c.get("stratum"), c.get("gate"))] = c
    panels = []
    for p in panels_in:
        side, st = p["side"], p["stratum"]
        curves_in = _list(p.get("curves"), f"figure3.json's {side} {st} curves")
        if tuple(c.get("gate") if isinstance(c, dict) else None for c in curves_in) != FIGURE_GATES:
            raise Refused(f"figure3.json's {side} {st} curves are not the eleven figure gates in order")
        curves = []
        for c in curves_in:
            g = c["gate"]
            what = f"figure3.json's {side} {st} {g} curve"
            drawn = _vertices(c.get("drawn"), what)
            auc = _num(c.get("auc"), f"{what} auc", null=True)
            edit_set = c.get("edit_set")
            if edit_set not in ("all", "subset"):
                raise Refused(f"{what}'s edit set is not 'all' or 'subset'")
            source = "figure3.json (thinned for drawing)"
            if side in rocs:
                rc = roc_curves.get((side, st, g))
                if rc is None:
                    raise Refused(f"the {side} roc.json has no {st} {g} curve")
                if rc.get("n_edits") != c.get("n_edits") or rc.get("edit_set") != edit_set:
                    raise Refused(f"the {side} roc.json's {st} {g} curve is not figure3.json's (edits or edit set)")
                fpr, tpr = rc.get("fpr"), rc.get("tpr")
                if fpr is None and tpr is None:
                    full = []
                else:
                    if not isinstance(fpr, list) or not isinstance(tpr, list) or len(fpr) != len(tpr):
                        raise Refused(f"the {side} roc.json's {st} {g} vertices are not paired")
                    full = _vertices([[a, b] for a, b in zip(fpr, tpr)], f"the {side} roc.json's {st} {g} curve")
                if bool(full) != bool(drawn) or (full and (full[0] != drawn[0] or full[-1] != drawn[-1])):
                    raise Refused(f"the {side} roc.json's {st} {g} curve does not start and end where figure3.json's "
                                  f"does")
                if not same(trapezoid_auc([a for a, _ in full], [b for _, b in full]) if full else None, auc):
                    raise Refused(f"the {side} roc.json's {st} {g} curve's area is not figure3.json's AUC to 1e-12")
                drawn, source = full, "roc.json (every vertex)"
            lo, hi = _pair(c.get("auc_ci"), f"{what} auc_ci")
            curves.append({"gate": g, "label": _str(c.get("label"), f"{what} label"), "edit_set": edit_set,
                           "n_edits": c.get("n_edits"), "auc": auc, "auc_ci": [lo, hi], "xy": drawn,
                           "source": source})
        panels.append({"side": side, "stratum": st, "title": _str(p.get("title"), f"figure3.json's {side} {st} title"),
                       "curves": curves})
    dots_in = _list(fig.get("dots"), "figure3.json's dots")
    dots, seen = [], set()
    for j, d in enumerate(dots_in):
        d = _dict(d, f"figure3.json dot {j}")
        key = (d.get("side"), d.get("stratum"), d.get("gate"))
        if key[:2] not in FIG3_PANELS or key[2] not in FIGURE_GATES or key in seen:
            raise Refused(f"figure3.json dot {j} is not one of the figure's (panel, gate) dots, or a second one")
        seen.add(key)
        lo, hi = _pair(d.get("matched_dfpr_ci"), f"figure3.json dot {j} matched_dfpr_ci")
        dots.append({"side": key[0], "stratum": key[1], "gate": key[2], "label": _str(d.get("label"), f"dot {j} label"),
                     "edit_set": d.get("edit_set"), "n_edits": d.get("n_edits"),
                     "matched_dfpr": _num(d.get("matched_dfpr"), f"figure3.json dot {j} matched_dfpr", null=True),
                     "ci95_lo": lo, "ci95_hi": hi})
    if len(seen) != len(FIG3_PANELS) * len(FIGURE_GATES):
        raise Refused("figure3.json does not hold one dot per panel and gate")
    order = {k: i for i, k in enumerate((s, st, g) for s, st in FIG3_PANELS for g in FIGURE_GATES)}
    dots.sort(key=lambda d: order[(d["side"], d["stratum"], d["gate"])])
    rng = _pair(fig.get("dfpr_range"), "figure3.json's dfpr_range")
    if rng[0] is None or rng[1] is None or not rng[0] < rng[1]:
        raise Refused("figure3.json's dfpr_range is not a finite [lo, hi] with lo < hi")
    expl = _dict(fig.get("exploratory_gates") or {}, "figure3.json's exploratory_gates")
    missing = [{"side": d["side"], "stratum": d["stratum"], "gate": d["gate"], "what": "matched_dfpr"}
               for d in dots if d["matched_dfpr"] is None]
    missing += [{"side": p["side"], "stratum": p["stratum"], "gate": c["gate"], "what": "ROC curve"}
                for p in panels for c in p["curves"] if not c["xy"]]
    return {"panels": panels, "dots": dots, "dfpr_range": list(rng),
            "exploratory_gates": {s: dict(_dict(expl.get(s) or {}, f"exploratory_gates {s}")) for s in SIDES},
            "labels": fig.get("labels"), "exploratory": bool(fig.get("exploratory")),
            "evaluations": fig.get("evaluations"), "B": fig.get("B"), "run_id": fig.get("run_id"),
            "statistic": fig.get("statistic"), "encoding": fig.get("encoding"), "thinning": fig.get("thinning"),
            "vertex_source": {s: ("roc.json (every vertex)" if s in rocs else "figure3.json (thinned for drawing)")
                              for s in SIDES},
            "missing": missing}


# fig4 -----------------------------------------------------------------------------------------------------------------
def fig4_data(fig: dict, g3: tuple[dict, str, str] | None = None) -> dict:
    """Figure 4 from ``figure4.json``: per stratum (n = 200, 2,000) τ's six gates' matched_dfpr, SCM against real,
    with each side's 95% interval and both ranks; τ-b per stratum and the mean with its interval, as recorded. With
    ``g3`` (g3.json's content, sha256 and path), also τ's Holm-level interval (``tau_holm``); ``holm`` is None
    without it."""
    if not isinstance(fig, dict) or fig.get("format") != FMT_FIG4:
        raise Refused(f"the figure 4 input is not a {FMT_FIG4} file")
    if tuple(fig.get("gates") or ()) != TAU_GATES:
        raise Refused("figure4.json's gates are not tau's six (post_freeze.TAU_GATES)")
    strata_in = _dict(fig.get("strata"), "figure4.json's strata")
    if sorted(strata_in) != sorted(TWO_STRATA):
        raise Refused("figure4.json's strata are not n=200 and n=2000")
    strata = {}
    for st in TWO_STRATA:
        s = _dict(strata_in[st], f"figure4.json's {st}")
        pts_in = _list(s.get("points"), f"figure4.json's {st} points")
        if tuple(p.get("gate") if isinstance(p, dict) else None for p in pts_in) != TAU_GATES:
            raise Refused(f"figure4.json's {st} points are not tau's six gates in order")
        pts = []
        for p in pts_in:
            w = f"figure4.json's {st} {p['gate']}"
            sides = {}
            for side in SIDES:
                e = _dict(p.get(side), f"{w} {side}")
                lo, hi = _pair(e.get("ci95"), f"{w} {side} ci95")
                sides[side] = {"point": _num(e.get("point"), f"{w} {side} point"), "ci95_lo": lo, "ci95_hi": hi}
            pts.append({"gate": p["gate"], **sides, "rank_scm": _num(p.get("rank_scm"), f"{w} rank_scm"),
                        "rank_real": _num(p.get("rank_real"), f"{w} rank_real")})
        strata[st] = {"tau_b": _num(s.get("tau_b"), f"figure4.json's {st} tau_b"), "points": pts}
    lo, hi = _pair(fig.get("tau_ci95"), "figure4.json's tau_ci95")
    out = {"gates": list(TAU_GATES), "strata": strata,
           "tau_mean": _num(fig.get("tau_mean"), "figure4.json's tau_mean"), "tau_ci95": [lo, hi],
           "B": fig.get("B"), "status": fig.get("status"), "rank_rule": fig.get("rank_rule"),
           "evaluations": fig.get("evaluations"), "run_id": fig.get("run_id"), "statistic": fig.get("statistic"),
           "missing": [], "holm": None}
    if g3 is not None:
        out["holm"] = tau_holm(*g3, fig, out)
    return out


def tau_holm(g3: dict, sha: str, path: str, fig: dict, d: dict) -> dict:
    """τ's Holm-level interval from g3.json's primary test row ``tau``: its bootstrap reading's ``interval`` at its
    ``interval_level`` (``HOLM_SOURCE``), quoted, never computed. Refused unless g3.json is the one figure4.json was
    drawn from: its sha256 is the one figure4.json's ``g3`` record names, and the row's bootstrap ``point`` and
    ``ci95`` are figure4.json's ``tau_mean`` and ``tau_ci95``, its ``extra.per_stratum`` τ-b figure4.json's per-stratum
    ``tau_b`` (each to 1e-12), and its B (``bootstrap.B`` and ``extra.B``, each where both files carry one)
    figure4.json's ``B``. ``d`` is figure4.json's parsed data (``fig4_data``)."""
    if not isinstance(g3, dict) or g3.get("format") != FMT_G3:
        raise Refused(f"{path} is not a {FMT_G3} file")
    rec = fig.get("g3")
    if not isinstance(rec, dict) or not isinstance(rec.get("sha256"), str):
        raise Refused("figure4.json records no g3.json sha256 (its g3 record), so a g3.json cannot be checked against it")
    if rec["sha256"] != sha:
        raise Refused(f"{path} is not the g3.json figure4.json was drawn from (its sha256 differs)")
    tests = _list(_dict(g3.get("primary"), "g3.json's primary").get("tests"), "g3.json's primary tests")
    rows = [r for r in tests if isinstance(r, dict) and r.get("name") == "tau"]
    if len(rows) != 1:
        raise Refused("g3.json holds no single primary test row 'tau'")
    row = rows[0]
    w = "g3.json's tau row's bootstrap"
    b = _dict(row.get("bootstrap"), f"{w} reading")
    point = _num(b.get("point"), f"{w} point")
    ci95 = _pair(b.get("ci95"), f"{w} ci95")
    lo, hi = _pair(b.get("interval"), f"{w} interval")
    if lo is None or hi is None:
        raise Refused(f"{w} interval has not two ends")
    level = _num(b.get("interval_level"), f"{w} interval_level")
    if not 0.0 < level < 1.0:
        raise Refused(f"{w} interval_level is not between 0 and 1")
    synthetic = g3.get("synthetic")
    if not isinstance(synthetic, bool):
        raise Refused("g3.json's synthetic is not true or false")
    extra = _dict(row.get("extra") or {}, "g3.json's tau row's extra")
    if not same(point, d["tau_mean"]):
        raise Refused("g3.json's tau bootstrap point is not figure4.json's tau_mean to 1e-12")
    if not all(same(a, c) for a, c in zip(ci95, d["tau_ci95"])):
        raise Refused("g3.json's tau bootstrap ci95 is not figure4.json's tau_ci95 to 1e-12")
    for what, x in (("bootstrap B", b.get("B")), ("extra B", extra.get("B"))):
        if x is not None and d["B"] is not None and _int(x, f"g3.json's tau row's {what}") != d["B"]:
            raise Refused(f"g3.json's tau row's {what} is not figure4.json's B")
    per = extra.get("per_stratum")
    if per is not None:
        per = _dict(per, "g3.json's tau row's per_stratum")
        for st in TWO_STRATA:
            if not same(_num(per.get(st), f"g3.json's tau row's {st} tau-b"), d["strata"][st]["tau_b"]):
                raise Refused(f"g3.json's tau row's {st} tau-b is not figure4.json's to 1e-12")
    return {"interval": [lo, hi], "level": level, "status": row.get("status"), "run_id": g3.get("run_id"),
            "synthetic": synthetic, "source": HOLM_SOURCE}


# the git state (render.py's meta.json) --------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=120, check=True).stdout


def _split_z(out: bytes) -> list[str]:
    return [p for p in out.decode("utf-8", errors="replace").split("\0") if p]


def untracked_code(repo: Path = REPO) -> list[str]:
    """``harness/gitstate.py``'s ``_untracked_code``, restated: untracked, non-ignored files under the code folders,
    an untracked pyproject.toml or uv.lock, or an untracked importable file anywhere; and importable files under the
    code folders or at the root even when .gitignore hides them (so ``analysis/figures/.venv`` counts); never
    ``__pycache__``."""
    repo = Path(repo)
    others = _split_z(_git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *GIT_CODE_DIRS,
                           *GIT_CODE_FILES, *(f":(glob)**/*{s}" for s in GIT_IMPORTABLE)))
    root = sorted(e.name for e in os.scandir(repo) if e.name.endswith(GIT_IMPORTABLE))
    ignored = _split_z(_git(repo, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--",
                            *GIT_CODE_DIRS, *(f":(literal){n}" for n in root)))
    ignored = [p for p in ignored if p.endswith(GIT_IMPORTABLE) and "__pycache__" not in p.split("/")
               and ("/" not in p or p.startswith(tuple(f"{d}/" for d in GIT_CODE_DIRS)))]
    return sorted(set(others) | set(ignored))


def git_info(repo: Path = REPO) -> dict:
    """The commit; ``dirty_tracked``: ``git status`` lists a tracked change outside ``results/`` (gitstate's first
    rule; its run-input and costs.csv rules are a paid run's, not restated); ``untracked_code``: gitstate's
    untracked-code rule (``untracked_code``), with the count of files behind it."""
    repo = Path(repo)
    try:
        commit = _git(repo, "rev-parse", "HEAD").decode().strip()
        fields = _split_z(_git(repo, "status", "--porcelain", "-z", "--untracked-files=no"))
        changed, i = [], 0
        while i < len(fields):  # both sides of a rename or copy (as gitstate._status_paths)
            xy = fields[i][:2]
            changed.append(fields[i][3:])
            i += 1
            if ("R" in xy or "C" in xy) and i < len(fields):
                changed.append(fields[i])
                i += 1
        untracked = untracked_code(repo)
    except (OSError, subprocess.SubprocessError) as e:
        return {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": type(e).__name__}
    return {"commit": commit, "dirty_tracked": any(not p.startswith("results/") for p in changed),
            "untracked_code": bool(untracked), "untracked_code_files": len(untracked),
            "rule": "harness/gitstate.py's rules, restated: dirty_tracked, git status --porcelain --untracked-files=no "
                    "lists a path outside results/; untracked_code, its git_untracked_code"}
