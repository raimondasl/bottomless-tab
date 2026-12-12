"""The paper's headline figures 1-4 (PLAN.md:474-478), drawn with matplotlib from the committed files the M4 modules
write. Run from the repository root, in the figures' own uv project (``analysis/figures/pyproject.toml``: matplotlib
3.11.2, the researcher's approval of 2026-11-29, approval page section 21 item 4)::

    uv run --project analysis/figures python analysis/figures/render.py <fig1|fig2|fig3|fig4>
        --in <file or folder> [--in <file or folder> ...] --out <dir>

It imports no project code and reads JSON and CSV only; ``figdata.py`` (standard library only) finds, checks and
parses the inputs: which each figure takes, and what is refused.

- ``fig1``: optimism in SU against n for luna, C2, C3-TPE, C3-random and C1-acc, from ``analysis/m4_fig1.py``'s
  ``fig1_data.csv`` and the ``summary.json`` beside it (give the folder, or both files): points with their 95%
  intervals, n on a log axis, the module's note and caption. Descriptive.
- ``fig2``: S_K and A_K (SU) against K = 10, 30, 100 for the luna grid at each n, with the K = 300 subset's point at
  K = 300 where present (hollow: another set of loops), from ``analysis/m4_decomposition.py boot``'s ``summary.json``;
  with ``analysis/m4_selection.py``'s ``summary.json`` also given, a panel of R31's SQ by arm and n. Exploratory.
- ``fig3``: gate ROC curves (SCM n = 200, 2,000, >= 2,000; real n = 200, 2,000) and each gate's matched_dfpr with its
  95% interval, from ``analysis/gate_figures.py figure3``'s ``figure3.json``; a side's ``roc.json`` (the ``roc``
  step's) may be given too, and that side's curves are then drawn from every vertex. Descriptive, exploratory where
  labelled.
- ``fig4``: transfer, τ's six gates' matched_dfpr on the SCM against real, per stratum, from ``analysis/gate_figures.py
  figure4``'s ``figure4.json``. Descriptive. With the ``g3.json`` figure4.json was drawn from also given
  (``analysis/g3_runner.py``'s, e.g. ``--in results/g3/g3-confirmatory``), the subtitle also quotes τ's Holm-level
  interval from its tau row (approval page section 22, item 9); without it, the figure is drawn as before.

**Writes** to ``--out``: ``<fig>.pdf`` (TrueType fonts embedded, ``pdf.fonttype`` and ``ps.fonttype`` 42, and no
creation date, so the same inputs give the same bytes), ``<fig>.png`` (200 dpi), ``summary.json`` (what was drawn and
from what), ``summary.md`` and ``meta.json`` (the inputs' repo-relative paths and sha256s, matplotlib's and the other
packages' versions, this script's sha256, the command, UTC times, the run id (the ``--out`` folder's name), the git
commit with ``harness/gitstate.py``'s dirty-tracked and untracked-code flags as ``figdata.git_info`` restates them, and
the PREREG sha256). Each figure needs its own ``--out`` folder. Colours come from one fixed palette (the reference
palette's categorical slots), and every series also has its own marker shape or line style, so each figure reads in
black and white. An interval is drawn from its ends, so a point outside its own interval is drawn as it is.

**--paper** (results/decisions.md, 2026-12-04) draws each figure in the paper's form, at its printed width (6.5 in,
so a point here is a printed point; the PNG at 300 dpi): no figure title, subtitle, note, footer, run id, PREREG
reference or role label inside the image; series, gates and arms under the paper's names (``figdata.PAPER_*``); every
text at least 9 pt, and a render whose texts overlap one another or reach past the page is refused. ``summary.json``
records the part, the page, every text drawn, the names used and the default render's notes (``caption_notes``, for
the caption). ``--part`` (with --paper only): fig2 ``decomposition`` (the default; one row of the S_K and A_K panels,
even when a selection summary is given) or ``sq`` (the selection-quality panel alone, which needs the selection
summary); fig3 ``dfpr`` (the matched-FPR-difference panels, one per stratum, without greedy's row) or ``full`` (the
ROC panels and the matched-FPR-difference panels with greedy's row), one of which fig3 --paper needs. A dry run's
g3.json (fig1's ``g3_synthetic``, fig4's ``synthetic``) is refused under --paper. Without --paper, every figure is
drawn byte for byte as before.

**Prints** fixed lines only: ``inputs: <count> files``, then ``wrote <path> sha256 <hex>`` per file; never a value
read from an input. A refusal prints ``refused: <reason>`` on stderr, exits 2 and writes nothing; an ``--out`` that
already holds one of the outputs is refused (never overwritten). Any other failure prints ``refused: internal error
(<exception type>)``, exits 2 and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import sys
import textwrap
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullFormatter, NullLocator  # noqa: E402

import figdata as fd  # noqa: E402

HERE = Path(__file__).resolve().parent
SCRIPT = "analysis/figures/render.py"
LF = "\n"
DPI = 200
PDF_METADATA = {"CreationDate": None}  # no creation date: the same inputs give the same bytes
PACKAGES = ("matplotlib", "numpy", "contourpy", "cycler", "fonttools", "kiwisolver", "pillow", "pyparsing",
            "python-dateutil", "packaging", "tzdata")

# the palette: the reference palette's categorical slots (light), in their fixed order, and its chrome on white
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
FIG1_MARKERS = ("o", "s", "D", "^", "v")  # analysis/m4_fig1.py's shapes, in its series order
EVERY_MARKERS = ("o", "s", "D", "^", "v", "P")  # tau's six gates (figures 3 and 4 alike)
SAMPLED_MARKERS = ("X", "h", "<", ">")
DASH = (0, (4.0, 2.0))
RC = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
      "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.labelsize": 8,
      "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
      "axes.spines.right": False, "axes.axisbelow": True, "axes.unicode_minus": True, "xtick.labelsize": 7,
      "ytick.labelsize": 7, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
      "ytick.labelcolor": INK2, "grid.color": GRID, "grid.linewidth": 0.6, "legend.fontsize": 7,
      "legend.frameon": False, "text.color": INK, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
      "axes.facecolor": SURFACE, "lines.solid_capstyle": "round", "svg.fonttype": "path"}
ENCODING = {
    "palette": list(SLOTS), "chrome": {"ink": INK, "ink2": INK2, "muted": MUTED, "grid": GRID, "axis": AXIS,
                                       "surface": SURFACE},
    "fig1": "series in categorical slots 1-5 with marker shapes circle, square, diamond, triangle up, triangle down "
            "(analysis/m4_fig1.py's order and shapes); points offset sideways within each n",
    "fig2": "S_K slot 1, circles; A_K slot 2, squares; the grid's points joined across K (curves, PREREG.md:199); the "
            "K = 300 subset's point hollow; SQ dots in the secondary ink",
    "fig3": "greedy (dV) in the secondary ink, solid, no marker; tau's six gates (scored on every edit) in slots 1-6, "
            "solid, markers circle, square, diamond, triangle up, triangle down, plus; the four gates of the shared "
            "loop sample in slots 1-4, dashed, markers x, hexagon, triangle left, triangle right; the dot plot one "
            "series (slot 1), hollow for a gate scored on part of the stratum's edits (as analysis/gate_figures.py)",
    "fig4": "tau's six gates in slots 1-6 with figure 3's markers; each panel's ranks (rank on SCM, rank on real) "
            "listed under it",
}
TITLES = {"fig1": "Figure 1. Optimism (E1, SU) against validation size n, K = 100",
          "fig2": "Figure 2. The decomposition of optimism for luna (F1 greedy), and selection quality",
          "fig3": "Figure 3. Gate ROC and FPR at matched acceptance",
          "fig4": "Figure 4. Transfer of the gate ranking: matched ΔFPR, SCM against real"}
NOT_SHOWN = {
    "fig1": ["No test: the primary contrasts (H1, H2) are G3's; this figure only draws E1 per arm and n.",
             "The arms' points come from different bootstraps (g3.json's seed strings, the estimands summary's and the "
             "G0 record's normal interval), so their intervals are not joint.",
             "Comparisons across machines are confounded by machine. C1-acc is the G0 record of 2026-10-02 "
             "(k1-g0-20261002), cited, not re-run."],
    "fig2": ["Whether H5 holds: the decomposition is descriptive with intervals, outside the Holm family, and no test "
             "is made (PREREG.md:108, :199).",
             "A_K is loop adaptivity, not the proposer's own tailoring (the tailoring reading, against C5, is "
             "separate, PREREG.md:636).",
             "The K = 300 point is another set of loops (m2-k300's), not the grid's loops read further.",
             "SQ is offline and per edit, against each proposal's logged parent: a different selector would have "
             "changed later incumbents and proposals (PREREG section 6.3)."],
    "fig3": ["The curves have no interval, and the dot plot's intervals are the evaluator's 95% percentile intervals, "
             "which enter no test. Subset gates are on their own edits. It does not show what a gated loop would "
             "have done."],
    "fig4": ["Descriptive: the scatter shows the full-sample points behind H4's tau, decided at G3 (g3.json); the "
             "ranks are display only and the per-gate intervals are each side's evaluator intervals, not a joint "
             "interval for tau."],
}


# helpers --------------------------------------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def wrap(text: str, width_in: float, size: float = 7.0, *, hyphens: bool = True) -> list[str]:
    """Lines of about ``width_in`` inches at ``size`` points (DejaVu Sans' mean glyph width is about 0.55 em);
    ``hyphens`` False breaks lines at spaces only, so a run id or "Holm-level" is never split."""
    return textwrap.wrap(text, width=max(20, int(width_in * 72 / (size * 0.56))), break_on_hyphens=hyphens)


def text_width(s: str, size: float) -> float:
    """``s``'s width in inches at ``size`` points in the figures' font, measured from its glyphs."""
    w, _, _ = TextToPath().get_text_width_height_descent(s, FontProperties(family=RC["font.family"], size=size),
                                                         ismath=False)
    return w / 72.0


class Page:
    """A figure laid out in inches from the top left."""

    def __init__(self, width: float, height: float):
        self.W, self.H = width, height
        self.fig = Figure(figsize=(width, height))

    def axes(self, x: float, y: float, w: float, h: float):
        return self.fig.add_axes((x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H))

    def text(self, x: float, y: float, s: str, size: float = 7.0, color: str = INK2, weight: str = "normal",
             ha: str = "left", va: str = "top") -> None:
        self.fig.text(x / self.W, 1 - y / self.H, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va)

    def lines(self, x: float, y: float, lines: list[str], size: float = 7.0, color: str = INK2, step: float = 0.15,
              weight: str = "normal") -> float:
        for ln in lines:
            self.text(x, y, ln, size, color, weight)
            y += step
        return y


def _fmt(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{d}f}".replace("-", "−")


def _count(x) -> str:
    """A count as text (thousands separated), or as given when it is not an integer."""
    return f"{x:,}" if isinstance(x, int) and not isinstance(x, bool) else str(x)


def heading(page: "Page", x: float, title: str, sub: list[str] | None = None) -> float:
    """The figure's title (bold, wrapped) and its subtitle lines; returns the depth (inches) below them."""
    lines = wrap(title, page.W - x - 0.3, 10 * 1.12)
    y = page.lines(x, 0.12, lines, 10, INK, 0.2, "bold")
    if sub:
        y = page.lines(x, y + 0.06, sub, 7.5, INK2, 0.15)
    return y


def heading_depth(page_w: float, x: float, title: str, sub: list[str] | None = None) -> float:
    return 0.12 + 0.2 * len(wrap(title, page_w - x - 0.3, 10 * 1.12)) + (0.06 + 0.15 * len(sub) if sub else 0.0)


def _errbar(ax, x, y, lo, hi, color, *, horizontal=False, zorder=3, lw=1.2, cap=2.2) -> None:
    """A 95% interval as a line from ``lo`` to ``hi`` with end caps (errorbar's look), at ``y`` when ``horizontal``,
    else at ``x``. Drawn from its ends, not as offsets from the point: a percentile interval need not hold its
    full-sample point, and matplotlib's ``errorbar`` refuses a negative offset."""
    if lo is None or hi is None:
        return
    caps = {"linestyle": "none", "markersize": 2 * cap, "markeredgewidth": lw, "color": color, "zorder": zorder}
    if horizontal:
        ax.hlines([y], [lo], [hi], colors=color, linewidths=lw, zorder=zorder)
        ax.plot([lo, hi], [y, y], marker="|", **caps)
    else:
        ax.vlines([x], [lo], [hi], colors=color, linewidths=lw, zorder=zorder)
        ax.plot([x, x], [lo, hi], marker="_", **caps)


def _dot(ax, x, y, color, marker="o", hollow=False, size=5.5, zorder=4) -> None:
    ax.plot([x], [y], linestyle="none", marker=marker, markersize=size, markerfacecolor=SURFACE if hollow else color,
            markeredgecolor=color if hollow else SURFACE, markeredgewidth=1.1 if hollow else 0.8, zorder=zorder)


def _range(vals: list[float], *, include=(0.0,), pad: float = 0.06) -> tuple[float, float]:
    v = [x for x in vals if x is not None] + list(include)
    lo, hi = min(v), max(v)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    p = pad * (hi - lo)
    return lo - p, hi + p


def _log_n_axis(ax, ns: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xlim(min(ns) / 1.9, max(ns) * 1.9)
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{n:,}" for n in ns]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


# figure 1 -------------------------------------------------------------------------------------------------------------
def draw_fig1(d: dict) -> Page:
    W, L, PW, PH = 7.0, 0.75, 4.3, 2.8
    note = wrap(d["note"], W - L - 0.3)
    title = TITLES["fig1"] + (" [SYNTHETIC g3.json]" if d["synthetic"] else "")
    TOP = heading_depth(W, L, title) + 0.25
    page = Page(W, TOP + PH + 0.55 + 0.15 * len(note) + 0.35)
    heading(page, L, title)
    ax = page.axes(L, TOP, PW, PH)
    vals = [v for s in d["series"] for p in s["points"] for v in (p["point"], p["ci95_lo"], p["ci95_hi"])]
    ax.set_ylim(*_range(vals))
    ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.grid(axis="y")
    ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
    ns = d["ns"]
    handles = []
    for s in d["series"]:
        i, color, marker = s["index"], SLOTS[s["index"]], FIG1_MARKERS[s["index"]]
        off = 10 ** ((i - 2) * 0.03)
        xs = [p["n_val"] * off for p in s["points"]]
        ys = [p["point"] for p in s["points"]]
        if len(xs) > 1:
            ax.plot(xs, ys, color=color, linewidth=1.3, zorder=2)
        for x, p in zip(xs, s["points"]):
            _errbar(ax, x, p["point"], p["ci95_lo"], p["ci95_hi"], color)
            _dot(ax, x, p["point"], color, marker, size=6)
        handles.append(Line2D([], [], color=color, linewidth=1.3, marker=marker, markersize=6,
                              markerfacecolor=color, markeredgecolor=SURFACE,
                              label=s["label"] if s["points"] else f"{s['label']} (not in the inputs)"))
    _log_n_axis(ax, ns)
    ax.set_xlabel("validation size n (log scale)")
    ax.set_ylabel("optimism E1 (SU)")
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((L + PW + 0.25) / W, 1 - TOP / page.H),
                    handlelength=2.2, labelspacing=1.0, borderaxespad=0.0)
    y = page.lines(L, TOP + PH + 0.55, note)
    page.text(L, y + 0.04, d["caption"], 7.5, INK, "bold")
    return page


# figure 2 -------------------------------------------------------------------------------------------------------------
Q_STYLE = {"S_K_SU": (SLOTS[0], "o", "S_K: selection on noise"), "A_K_SU": (SLOTS[1], "s", "A_K: adaptivity")}


def fig2_notes(d: dict) -> tuple[list[str], list[str]]:
    a, b = fig2_note_texts(d)
    return wrap(a, 6.5), wrap(b, 6.5) if b else []


def fig2_note_texts(d: dict) -> tuple[str, str]:
    """Figure 2's two notes as text: the decomposition's, and the selection panel's ("" without a selection input)."""
    a = ("S_K: selection on noise; A_K: adaptivity; their sum is O_K on the common rows (O_K_common = S_K + A_K), "
         "all in SU, from the frozen replay (analysis/loop_replay.py). Points: means over loops; bars: 95% "
         f"percentile intervals of the two-stage cluster bootstrap (instances, then loops; B = {_count(d['B'])}, seed "
         f"{d['seed']}; analysis/m4_decomposition.py). Candidate set '{d['candidates']}'; all loops (subset 'all'). "
         "Points are offset sideways within each K.")
    if d["k300_present"]:
        a += (" Hollow: the K = 300 subset's loops (m2-k300) read at K = 300, a different set of loops from the "
              "grid's.")
    if d["settings_pooled"]:
        a += " Pooled under one arm label (more than one setting or variant): " + ", ".join(d["settings_pooled"]) + "."
    if d["missing"]:
        a += " " + missing_text(d["missing"])
    s = d["selection"]
    b = ""
    if s is not None:
        b = ("SQ = (ΣG_rule − ΣG_random) / (ΣG_oracle − ΣG_random), a ratio of sums over loops at the read K "
             f"= {s['K']}: 0 is a random selector at the rule's own acceptance rate, 1 the oracle (accept iff ΔT > δ); "
             "offline and per edit, each proposal against its logged parent (analysis/m4_selection.py; the statistic "
             f"is Claude's proposal, recorded in summary.json). Bars: 95% percentile intervals (two-stage bootstrap, "
             f"B = {_count(s['B'])}). All loops.")
        if s["undefined"]:
            b += " Undefined (Σ(G_oracle − G_random) ≤ 0): " + "; ".join(
                f"{u['arm']} at n = {u['n_val']:,}" for u in s["undefined"]) + "."
        if any(r["machine_mix"] for r in s["rows"]):
            b += " †: pools loops of more than one machine or time factor (confounded by machine)."
    return a, b


def missing_text(missing: list[dict]) -> str:
    """Figure 2's missing points, then its points drawn without an interval, each grouped by n: "Not in the input:
    S_K and A_K at n = 20,000, K = 10, 30, 100." """
    parts = []
    for what, head in (("point", "Not in the input"), ("interval", "Drawn without an interval")):
        ms = [m for m in missing if m["what"] == what]
        out = []
        for n in sorted({m["n_val"] for m in ms}):
            by = {q: [m["K"] for m in ms if m["n_val"] == n and m["quantity"] == q] for q in fd.DECOMP_QUANTITIES}
            groups: dict[tuple, list[str]] = {}
            for q, ks in by.items():
                if ks:
                    groups.setdefault(tuple(ks), []).append(q[:3])
            out += [f"{' and '.join(qs)} at n = {n:,}, K = {', '.join(map(str, ks))}" for ks, qs in groups.items()]
        if out:
            parts.append(f"{head}: {'; '.join(out)}.")
    return " ".join(parts)


def _sq_label(r: dict, many_ns: bool) -> str:
    lab = f"{r['arm']}, n = {r['n_val']:,}"
    if many_ns:
        lab = f"[{r['namespace']}] " + lab
    if r["gated"]:
        lab += f" (gated: {r['gate']})"
    if r["machine_mix"]:
        lab += " †"
    return lab


def draw_fig2(d: dict) -> Page:
    W, L, GAP, PH = 7.0, 0.7, 0.28, 2.0
    PW = (W - L - 0.25 - 2 * GAP) / 3
    label = d["label"] or "exploratory"
    sub = wrap(label[0].upper() + label[1:] + ".", W - L - 0.3, 7.5)
    LEG = heading_depth(W, L, TITLES["fig2"], sub) + 0.12  # the legend row's top
    TOP = LEG + 0.45
    note_a, note_b = fig2_notes(d)
    s = d["selection"]
    rows = [] if s is None else s["rows"]
    gaps = sum(1 for i in range(1, len(rows)) if rows[i]["arm"] != rows[i - 1]["arm"])
    SQH = 0.17 * (len(rows) + 0.5 * gaps) + 0.3
    sq_title = [] if s is None else wrap(
        f"R31: selection quality SQ by arm and n, at K = {s['K']}, all loops. Role: "
        f"{'exploratory' if s['exploratory'] else (s['role'] or 'descriptive')}.", W - L - 0.3, 8.5 * 1.12)
    H = TOP + PH + 0.5 + 0.15 * len(note_a) + 0.2
    if s is not None:
        H += 0.2 + 0.17 * len(sq_title) + 0.25 + SQH + 0.45 + 0.15 * len(note_b)
    page = Page(W, H)
    heading(page, L, TITLES["fig2"], sub)
    vals = [v for p in d["panels"] for q in p["points"] for v in (q["point"], q["ci95_lo"], q["ci95_hi"])]
    ylo, yhi = _range(vals)
    Ks = list(fd.LUNA_KS) + ([fd.K300] if d["k300_present"] else [])
    for col, p in enumerate(d["panels"]):
        ax = page.axes(L + col * (PW + GAP), TOP, PW, PH)
        ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="y")
        ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(Ks[0] / 1.5, Ks[-1] * 1.5)
        ax.xaxis.set_major_locator(FixedLocator(Ks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(k) for k in Ks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"n = {p['n_val']:,}", loc="left")
        ax.set_xlabel("K (log scale)")
        if col == 0:
            ax.set_ylabel("SU")
        else:
            ax.tick_params(labelleft=False)
        for q, (color, marker, _) in Q_STYLE.items():
            off = 10 ** (-0.03 if q == "S_K_SU" else 0.03)
            grid = sorted((x for x in p["points"] if x["quantity"] == q and x["loop_set"] == "grid"),
                          key=lambda x: x["K"])
            if len(grid) > 1:
                ax.plot([x["K"] * off for x in grid], [x["point"] for x in grid], color=color, linewidth=1.3, zorder=2)
            for x in p["points"]:
                if x["quantity"] != q:
                    continue
                _errbar(ax, x["K"] * off, x["point"], x["ci95_lo"], x["ci95_hi"], color)
                _dot(ax, x["K"] * off, x["point"], color, marker, hollow=x["loop_set"] == "k300")
        if not p["points"]:
            ax.text(0.5, 0.5, "no points in the input", transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, color=MUTED)
    handles = [Line2D([], [], color=c, linewidth=1.3, marker=m, markersize=5.5, markerfacecolor=c,
                      markeredgecolor=SURFACE, label=lab) for c, m, lab in Q_STYLE.values()]
    if d["k300_present"]:
        handles.append(Line2D([], [], color=INK2, linestyle="none", marker="o", markersize=5.5,
                              markerfacecolor=SURFACE, markeredgecolor=INK2, markeredgewidth=1.1,
                              label="K = 300: m2-k300's loops (another set of loops)"))
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L / W, 1 - LEG / H), ncol=3,
                    handlelength=2.2, columnspacing=1.6, borderaxespad=0.0)
    y = page.lines(L, TOP + PH + 0.5, note_a)
    if s is not None:
        y = page.lines(L, y + 0.2, sq_title, 8.5, INK, 0.17, "bold") + 0.25
        many = len(s["namespaces"]) > 1
        ys, labels, yy = [], [], 0.0
        for i, r in enumerate(rows):
            if i and r["arm"] != rows[i - 1]["arm"]:
                yy += 0.5
            ys.append(yy)
            labels.append(_sq_label(r, many))
            yy += 1.0
        # the panel starts right of its longest row label (measured), so no label runs off the page's left edge
        SL = max(1.2, 0.25 + max((text_width(lab, 6.5) for lab in labels), default=0.0))
        ax = page.axes(SL, y, W - SL - 0.4, SQH)
        vals = [v for r in rows for v in (r["SQ"]["point"], r["SQ"]["ci95_lo"], r["SQ"]["ci95_hi"])]
        xlo, xhi = _range(vals, include=(0.0, 1.0))
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(yy - 0.4, -0.6)
        ax.yaxis.set_major_locator(FixedLocator(ys))
        ax.yaxis.set_major_formatter(FixedFormatter(labels))
        ax.tick_params(axis="y", length=0, labelsize=6.5)
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        for x0, lab in ((0.0, "random selector"), (1.0, "oracle")):
            ax.axvline(x0, color=AXIS if x0 == 0 else MUTED, linewidth=0.9, linestyle="-" if x0 == 0 else ":",
                       zorder=1)
            ax.text(x0, -0.75, lab, fontsize=6.5, color=MUTED, ha="center", va="bottom")
        for yv, r in zip(ys, rows):
            e = r["SQ"]
            if e["point"] is None:
                ax.text(0.0, yv, "  undefined", fontsize=6.5, color=MUTED, va="center", ha="left")
                continue
            _errbar(ax, e["point"], yv, e["ci95_lo"], e["ci95_hi"], INK2, horizontal=True)
            _dot(ax, e["point"], yv, INK2, "o", size=5)
        ax.set_xlabel("SQ")
        page.lines(L, y + SQH + 0.45, note_b)
    return page


# figure 3 -------------------------------------------------------------------------------------------------------------
def gate_style(g: str) -> dict:
    """A gate's curve style (``ENCODING['fig3']``)."""
    if g == "greedy":
        return {"color": INK2, "linestyle": "-", "marker": None, "label": "greedy (dV)"}
    if g in fd.EVERY_EDIT_GATES:
        i = fd.EVERY_EDIT_GATES.index(g)
        return {"color": SLOTS[i], "linestyle": "-", "marker": EVERY_MARKERS[i], "label": g}
    if g in fd.SAMPLED_GATES:
        i = fd.SAMPLED_GATES.index(g)
        return {"color": SLOTS[i], "linestyle": DASH, "marker": SAMPLED_MARKERS[i], "label": f"{g} (sample)"}
    raise fd.Refused(f"gate {g!r} has no figure encoding")


def _handle(st: dict) -> Line2D:
    return Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=1.3, marker=st["marker"],
                  markersize=3.6, markerfacecolor=st["color"], markeredgecolor=SURFACE, markeredgewidth=0.5,
                  label=st["label"])


def fig3_sentences(d: dict) -> list[str]:
    """The labels of the curves and dots that are not descriptive, per side (as gate_figures.exploratory_sentence)."""
    out = []
    for side in fd.SIDES:
        by = d["exploratory_gates"].get(side) or {}
        for lb in sorted(set(by.values())):
            gates = [g for g in fd.FIGURE_GATES if by.get(g) == lb]
            dashed = " (dashed: the shared loop sample)" if all(g in fd.SAMPLED_GATES for g in gates) else ""
            src = f" ({fd.LABEL_SOURCE[lb]})" if lb in fd.LABEL_SOURCE else ""
            out.append(f"{'SCM' if side == 'scm' else 'Real'} side, {', '.join(gates)}{dashed}: {lb}{src}.")
    return out


def fig3_subtitle(d: dict) -> str:
    """Figure 3's subtitle as text."""
    role = "Descriptive; exploratory where labelled" if fig3_sentences(d) else "Descriptive"
    ev, Bs = d["evaluations"] or {}, d["B"] or {}
    return (f"{role}. Evaluator runs: SCM {ev.get('scm')} (B = {_count(Bs.get('scm'))}), real {ev.get('real')} "
            f"(B = {_count(Bs.get('real'))}). Each gate on its own edits.")


def fig3_note(d: dict) -> str:
    """Figure 3's note under the dot plot as text."""
    return ("Dot plot: filled, scored on every edit of the stratum; hollow, on part of them (its own edits). "
            "Curves: " + "; ".join(f"{'SCM' if s == 'scm' else 'real'} vertices from {v}"
                                    for s, v in d["vertex_source"].items()) + ". " + " ".join(fig3_sentences(d))
            + ("" if not d["missing"] else " Not in the input: " + "; ".join(
                f"{m['what']} of {m['gate']} ({m['side']} {m['stratum']})" for m in d["missing"]) + "."))


def draw_fig3(d: dict) -> Page:
    W, L, PW, GAPX = 7.2, 0.6, 1.75, 0.5
    ROW = 0.25 + PW + 0.45
    DL, DGAP = 1.45, 0.12
    DW = (W - DL - 0.15 - 4 * DGAP) / 5
    DH = 0.14 * len(fd.FIGURE_GATES) + 0.12
    sub = wrap(fig3_subtitle(d), W - L - 0.3, 7.5)
    TOP = heading_depth(W, L, TITLES["fig3"], sub) + 0.1
    notes = wrap(fig3_note(d), W - L - 0.3)
    top_dots = TOP + 2 * ROW + 0.35
    H = top_dots + 0.25 + DH + 0.45 + 0.15 * len(notes) + 0.15
    page = Page(W, H)
    heading(page, L, TITLES["fig3"], sub)
    for k, p in enumerate(d["panels"]):
        row, col = (0, k) if p["side"] == "scm" else (1, k - 3)
        ax = page.axes(L + col * (PW + GAPX), TOP + 0.25 + row * ROW, PW, PW)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
        ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
        ax.grid(True)
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.9, linestyle=(0, (1.5, 2.0)), zorder=1)
        ax.set_title(p["title"], loc="left")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        for c in p["curves"]:
            if not c["xy"]:
                continue
            st = gate_style(c["gate"])
            ax.plot([a for a, _ in c["xy"]], [b for _, b in c["xy"]], color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.1, marker=st["marker"], markevery=0.11, markersize=3.4, markerfacecolor=st["color"],
                    markeredgecolor=SURFACE, markeredgewidth=0.4, zorder=2)
    lax = page.axes(L + 2 * (PW + GAPX), TOP + 0.25 + ROW, PW, PW)
    lax.axis("off")
    handles = [_handle(gate_style(g)) for g in fd.FIGURE_GATES]
    handles.append(Line2D([], [], color=AXIS, linewidth=0.9, linestyle=(0, (1.5, 2.0)), label="chance"))
    lax.legend(handles=handles, loc="upper left", fontsize=6.5, handlelength=2.6, labelspacing=0.55,
               borderaxespad=0.0, title="Gates (dashed: shared loop sample)",
               title_fontproperties={"size": 6.8, "weight": "bold"}, alignment="left")
    page.text(L, top_dots - 0.08, "FPR at matched acceptance minus effect-size k = 1's (matched_dfpr), with its 95% "
                                  "interval", 8.5, INK, "bold")
    lo, hi = d["dfpr_range"]
    for k, (side, stratum) in enumerate(fd.FIG3_PANELS):
        p = d["panels"][k]
        ax = page.axes(DL + k * (DW + DGAP), top_dots + 0.25, DW, DH)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(fd.FIGURE_GATES) - 0.4, -0.6)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        if lo <= 0 <= hi:
            ax.axvline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.set_title(p["title"], loc="left", fontsize=7)
        ax.yaxis.set_major_locator(FixedLocator(range(len(fd.FIGURE_GATES))))
        if k == 0:
            ax.yaxis.set_major_formatter(FixedFormatter(
                [g + (" (reference)" if g == fd.REFERENCE_GATE else "") for g in fd.FIGURE_GATES]))
        else:
            ax.yaxis.set_major_formatter(NullFormatter())
        ax.tick_params(axis="y", length=0, labelsize=6.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("matched_dfpr", fontsize=7)
        dots = [x for x in d["dots"] if (x["side"], x["stratum"]) == (side, stratum)]
        for i, x in enumerate(dots):
            if x["matched_dfpr"] is None:
                ax.text(lo + 0.03 * (hi - lo), i, "n/a", fontsize=6, color=MUTED, va="center")
                continue
            _errbar(ax, x["matched_dfpr"], i, x["ci95_lo"], x["ci95_hi"], SLOTS[0], horizontal=True, lw=1.0)
            _dot(ax, x["matched_dfpr"], i, SLOTS[0], "o", hollow=x["edit_set"] == "subset", size=4.2)
    page.lines(L, top_dots + 0.25 + DH + 0.45, notes)
    return page


# figure 4 -------------------------------------------------------------------------------------------------------------
def _pct(level: float) -> str:
    """A level as a percentage to one decimal, a trailing ".0" left out (0.9666... is "96.7%", 0.9 is "90%")."""
    return f"{100 * level:.1f}".rstrip("0").rstrip(".") + "%"


def holm_text(h: dict) -> str:
    """τ's Holm-level interval as the subtitle quotes it, from g3.json's tau row (``figdata.tau_holm``)."""
    lo, hi = h["interval"]
    return f"Holm-level ({_pct(h['level'])}) interval [{_fmt(lo)}, {_fmt(hi)}]"


def fig4_subtitle(d: dict) -> str:
    """Figure 4's subtitle; with g3.json given, τ's Holm-level interval beside its 95% bootstrap interval (without
    it, the text is as before)."""
    lo95, hi95 = d["tau_ci95"]
    ivs = f"95% bootstrap interval [{_fmt(lo95)}, {_fmt(hi95)}]"
    ivs += "," if d["holm"] is None else f"; {holm_text(d['holm'])};"
    return (f"Descriptive. Mean τ-b over n = 200 and 2,000: {_fmt(d['tau_mean'])} ({ivs} B = {_count(d['B'])}, from "
            f"g3.json). Evaluator runs: SCM {(d['evaluations'] or {}).get('scm')}, real "
            f"{(d['evaluations'] or {}).get('real')}.")


FIG4_NOTE = ("Each point a gate: its FPR at matched acceptance minus effect-size k = 1's (matched_dfpr) on Bottomless "
             "(x) and Bottomless-real (y), with each side's 95% interval. Under each panel, each gate's (rank on SCM, "
             "rank on real): 1 = the lowest matched_dfpr, tied values sharing their average rank (display only). "
             "Dotted: y = x.")


def draw_fig4(d: dict) -> Page:
    W, L, PW, GAP = 7.0, 0.75, 2.6, 0.95
    # with g3.json, the longer subtitle breaks at spaces only (a run id is never split); without it, as before
    sub = wrap(fig4_subtitle(d), W - L - 0.3, 7.5, hyphens=d["holm"] is None)
    TOP = heading_depth(W, L, TITLES["fig4"], sub)
    notes = wrap(FIG4_NOTE, W - L - 0.3)
    RK = TOP + 0.25 + PW + 0.5  # the rank lists' top, under the panels' x labels
    LEGY = RK + 0.15 * (1 + len(fd.TAU_GATES)) + 0.15
    H = LEGY + 0.55 + 0.15 * len(notes) + 0.15
    page = Page(W, H)
    heading(page, L, TITLES["fig4"], sub)
    vals =[v for s in d["strata"].values() for p in s["points"] for side in fd.SIDES
            for v in (p[side]["point"], p[side]["ci95_lo"], p[side]["ci95_hi"])]
    lo, hi = _range(vals)
    for col, st in enumerate(fd.TWO_STRATA):
        s = d["strata"][st]
        ax = page.axes(L + col * (PW + GAP), TOP + 0.25, PW, PW)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(True)
        if lo <= 0 <= hi:
            ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
            ax.axvline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.9, linestyle=(0, (1.5, 2.0)), zorder=1)
        ax.set_title(f"n = {int(st[2:]):,}: τ-b = {_fmt(s['tau_b'])}", loc="left")
        ax.set_xlabel("SCM matched_dfpr")
        ax.set_ylabel("Real matched_dfpr")
        for p in s["points"]:
            i = fd.TAU_GATES.index(p["gate"])
            color, marker = SLOTS[i], EVERY_MARKERS[i]
            x, y = p["scm"]["point"], p["real"]["point"]
            if p["scm"]["ci95_lo"] is not None and p["scm"]["ci95_hi"] is not None:
                _errbar(ax, x, y, p["scm"]["ci95_lo"], p["scm"]["ci95_hi"], color, horizontal=True, lw=1.0)
            _errbar(ax, x, y, p["real"]["ci95_lo"], p["real"]["ci95_hi"], color, lw=1.0)
            _dot(ax, x, y, color, marker, size=6)
        # the ranks as a list under the panel, not as labels by the points, which overlap where gates sit close
        x0 = L + col * (PW + GAP)
        page.text(x0, RK, "Ranks (SCM, real)", 7, INK, "bold")
        for j, p in enumerate(sorted(s["points"], key=lambda p: fd.TAU_GATES.index(p["gate"]))):
            page.text(x0, RK + 0.15 * (j + 1), f"{p['gate']}: {p['rank_scm']:g}, {p['rank_real']:g}", 7, INK2)
    handles = [Line2D([], [], color=SLOTS[i], linestyle="none", marker=EVERY_MARKERS[i], markersize=6,
                      markerfacecolor=SLOTS[i], markeredgecolor=SURFACE, label=g) for i, g in enumerate(fd.TAU_GATES)]
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L / W, 1 - LEGY / H),
                    ncol=3, columnspacing=1.6, borderaxespad=0.0)
    page.lines(L, LEGY + 0.55, notes)
    return page


DRAW = {"fig1": draw_fig1, "fig2": draw_fig2, "fig3": draw_fig3, "fig4": draw_fig4}


# paper mode (--paper) -------------------------------------------------------------------------------------------------
# The paper's form of each figure: drawn at its printed width (6.5 in), so a point here is a printed point; no figure
# title, subtitle, note, run id, PREREG reference or role label inside the image (summary.json keeps the default
# render's notes as caption_notes, for the caption); series, gates and arms under the paper's names (figdata.PAPER_*).
# Every text is at least PAPER_MIN_PT, and a render whose texts overlap or leave the page is refused.
PAPER_W = 6.5
PAPER_DPI = 300
PAPER_MIN_PT = 9.0
PAPER_RC = {**RC, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9,
            "ytick.labelsize": 9, "legend.fontsize": 9}
PARTS = {"fig2": ("decomposition", "sq"), "fig3": ("dfpr", "full")}
PART_DEFAULT = {"fig2": "decomposition"}
PAPER_ROC_LABELS = ("false-positive rate", "true-positive rate")
PAPER_DFPR_LABEL = "FPR difference from effect-size gating (proportion)"


def _em(n: float, size: float) -> float:
    """``n`` em at ``size`` points, in inches."""
    return n * size / 72.0


def _legend_width(labels: list[str], size: float, handle: float = 2.2) -> float:
    """A one-column legend's width in inches: border pads, handle, the pad after it and the longest label."""
    return _em(0.4 + handle + 0.8 + 0.4, size) + max(text_width(x, size) for x in labels)


TICK_STEPS = ("0.01", "0.02", "0.025", "0.05", "0.1", "0.2", "0.25", "0.5", "1", "2", "2.5", "5", "10")


def _symmetric_axis(m: float, width_in: float, overhang: float, size: float) -> tuple[float, list[float], list[str]]:
    """A symmetric axis for values within ±``m`` on a panel ``width_in`` wide: (limit, ticks, labels). The ticks are
    the multiples within ±m of the smallest step (``TICK_STEPS``) whose labels, at ``size`` points, leave at least
    0.08 in between neighbours, the limit (at least m) is wide enough that the outermost labels reach at most
    ``overhang`` inches past the panel's edges (so neighbouring panels' labels never meet), and each label has the
    step's decimals and a true minus (0 is "0")."""
    for s in TICK_STEPS:
        step, dec = float(s), len(s.partition(".")[2])
        k = math.floor(m / step + 1e-9)
        if k < 1:
            continue
        ticks = [j * step for j in range(-k, k + 1)]
        labels = ["0" if abs(t) < 1e-12 else f"{t:.{dec}f}".replace("-", "−") for t in ticks]
        wid = [text_width(x, size) for x in labels]
        out = max(0.0, max(wid[0], wid[-1]) / 2 - overhang)
        if 2 * out >= 0.6 * width_in:
            continue
        lim = max(m, ticks[-1] / (1 - 2 * out / width_in))
        pos = [(t + lim) / (2 * lim) * width_in for t in ticks]
        if all(pos[i + 1] - pos[i] - (wid[i] + wid[i + 1]) / 2 >= 0.08 for i in range(len(ticks) - 1)):
            return lim, ticks, labels
    raise fd.Refused("no tick step fits the matched-FPR-difference panels' width")


def paper_fig1(d: dict, part: str | None) -> Page:
    if d["synthetic"]:
        raise fd.Refused("the fig1 summary comes from a dry run's g3.json (g3_synthetic); --paper draws no dry run")
    fs = PAPER_RC["legend.fontsize"]
    labels = [fd.PAPER_FIG1[s["id"]] + ("" if s["points"] else " (no data)") for s in d["series"]]
    W, L, T, PH, GAP = PAPER_W, 0.62, 0.1, 2.9, 0.25
    PW = W - L - GAP - _legend_width(labels, fs) - 0.05
    page = Page(W, T + PH + 0.52)
    ax = page.axes(L, T, PW, PH)
    vals = [v for s in d["series"] for p in s["points"] for v in (p["point"], p["ci95_lo"], p["ci95_hi"])]
    ax.set_ylim(*_range(vals))
    ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.grid(axis="y")
    ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
    handles = []
    for s, lab in zip(d["series"], labels):
        i, color, marker = s["index"], SLOTS[s["index"]], FIG1_MARKERS[s["index"]]
        off = 10 ** ((i - 2) * 0.03)
        xs = [p["n_val"] * off for p in s["points"]]
        if len(xs) > 1:
            ax.plot(xs, [p["point"] for p in s["points"]], color=color, linewidth=1.4, zorder=2)
        for x, p in zip(xs, s["points"]):
            _errbar(ax, x, p["point"], p["ci95_lo"], p["ci95_hi"], color, lw=1.3, cap=2.6)
            _dot(ax, x, p["point"], color, marker, size=6.5)
        handles.append(Line2D([], [], color=color, linewidth=1.4, marker=marker, markersize=6.5,
                              markerfacecolor=color, markeredgecolor=SURFACE, label=lab))
    _log_n_axis(ax, d["ns"])
    ax.set_xlabel("validation size n")
    ax.set_ylabel("optimism (SU)")
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((L + PW + GAP) / W, 1 - T / page.H),
                    handlelength=2.2, labelspacing=1.0, borderaxespad=0.0)
    return page


def paper_fig2(d: dict, part: str | None) -> Page:
    if part == "sq":
        return paper_sq(d)
    W, L, GAP, R, PH = PAPER_W, 0.72, 0.16, 0.08, 2.15
    PW = (W - L - R - 2 * GAP) / 3
    LEG, TOP = 0.06, 0.66  # the legend row's top, then the panels' (under their titles)
    page = Page(W, TOP + PH + 0.55)
    vals = [v for p in d["panels"] for q in p["points"] for v in (q["point"], q["ci95_lo"], q["ci95_hi"])]
    ylo, yhi = _range(vals)
    Ks = list(fd.LUNA_KS) + ([fd.K300] if d["k300_present"] else [])
    for col, p in enumerate(d["panels"]):
        ax = page.axes(L + col * (PW + GAP), TOP, PW, PH)
        ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="y")
        ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(Ks[0] / 1.5, Ks[-1] * 1.5)
        ax.xaxis.set_major_locator(FixedLocator(Ks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(k) for k in Ks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"n = {p['n_val']:,}", loc="left")
        ax.set_xlabel("K")
        if col == 0:
            ax.set_ylabel("optimism (SU)")
        else:
            ax.tick_params(labelleft=False)
        for q, (color, marker, _) in Q_STYLE.items():
            off = 10 ** (-0.03 if q == "S_K_SU" else 0.03)
            grid = sorted((x for x in p["points"] if x["quantity"] == q and x["loop_set"] == "grid"),
                          key=lambda x: x["K"])
            if len(grid) > 1:
                ax.plot([x["K"] * off for x in grid], [x["point"] for x in grid], color=color, linewidth=1.4, zorder=2)
            for x in p["points"]:
                if x["quantity"] != q:
                    continue
                _errbar(ax, x["K"] * off, x["point"], x["ci95_lo"], x["ci95_hi"], color, lw=1.3, cap=2.6)
                _dot(ax, x["K"] * off, x["point"], color, marker, hollow=x["loop_set"] == "k300", size=6)
        if not p["points"]:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", fontsize=9, color=MUTED)
    handles = [Line2D([], [], color=c, linewidth=1.4, marker=m, markersize=6, markerfacecolor=c,
                      markeredgecolor=SURFACE, label=fd.PAPER_DECOMP[q]) for q, (c, m, _) in Q_STYLE.items()]
    if d["k300_present"]:
        handles.append(Line2D([], [], color=INK2, linestyle="none", marker="o", markersize=6, markerfacecolor=SURFACE,
                              markeredgecolor=INK2, markeredgewidth=1.1, label=fd.PAPER_DECOMP["k300"]))
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L / W, 1 - LEG / page.H), ncol=3,
                    handlelength=2.2, columnspacing=2.0, borderaxespad=0.0)
    return page


def paper_sq_rows(d: dict) -> list[tuple[dict, str]]:
    """The selection panel's rows in the paper's order (figdata.PAPER_ARMS, then n), each with its plain label."""
    s = d["selection"]
    if s is None:
        raise fd.Refused("--part sq draws the selection-quality panel: give analysis/m4_selection.py's summary.json "
                         "too")
    if len(s["namespaces"]) != 1:
        raise fd.Refused("the selection summary holds more than one namespace; --part sq draws one")
    order = list(fd.PAPER_ARMS)
    rows = sorted(s["rows"], key=lambda r: (order.index(r["arm"]) if r["arm"] in order else -1, r["n_val"]))
    return [(r, f"{fd.paper_arm(r['arm'])}, n = {r['n_val']:,}" + (" †" if r["machine_mix"] else "")) for r in rows]


def paper_sq(d: dict) -> Page:
    rows = paper_sq_rows(d)
    W, TOPL, STEP, fs = PAPER_W, 0.3, 0.2, PAPER_RC["ytick.labelsize"]
    ys, labels, yy = [], [], 0.0
    for i, (r, lab) in enumerate(rows):
        if i and r["arm"] != rows[i - 1][0]["arm"]:
            yy += 0.5
        ys.append(yy)
        labels.append(lab)
        yy += 1.0
    SQH = STEP * (yy + 0.2)
    SL = 0.1 + max(text_width(lab, fs) for lab in labels) + 0.12
    page = Page(W, TOPL + SQH + 0.55)
    ax = page.axes(SL, TOPL, W - SL - 0.2, SQH)
    vals = [v for r, _ in rows for v in (r["SQ"]["point"], r["SQ"]["ci95_lo"], r["SQ"]["ci95_hi"])]
    ax.set_xlim(*_range(vals, include=(0.0, 1.0)))
    ax.set_ylim(yy - 0.4, -0.6)
    ax.yaxis.set_major_locator(FixedLocator(ys))
    ax.yaxis.set_major_formatter(FixedFormatter(labels))
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(8))
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    for x0, lab in ((0.0, "random selector"), (1.0, "oracle")):
        ax.axvline(x0, color=AXIS if x0 == 0 else MUTED, linewidth=0.9, linestyle="-" if x0 == 0 else ":", zorder=1)
        ax.text(x0, -0.75, lab, fontsize=9, color=INK2, ha="center", va="bottom")
    for yv, (r, _) in zip(ys, rows):
        e = r["SQ"]
        if e["point"] is None:
            ax.text(0.0, yv, "  undefined", fontsize=9, color=INK2, va="center", ha="left")
            continue
        _errbar(ax, e["point"], yv, e["ci95_lo"], e["ci95_hi"], INK2, horizontal=True, lw=1.3, cap=2.6)
        _dot(ax, e["point"], yv, INK2, "o", size=5.5)
    ax.set_xlabel("selection quality")
    return page


def _paper_dfpr_row(page: Page, d: dict, gates: list[str], top: float, *, lines: bool) -> None:
    """The matched-FPR-difference panels, one per stratum in a row from ``top`` (their titles' top): gate names on
    the first, one shared axis label under them, and a key to filled and hollow dots (``lines``: with figure 3's
    solid and dashed curve styles) under the names."""
    fs, DGAP, R = PAPER_RC["ytick.labelsize"], 0.16, 0.1
    names = [fd.PAPER_GATES[g] for g in gates]
    DL = 0.08 + max(text_width(x, fs) for x in names) + 0.1
    DW = (page.W - DL - R - 4 * DGAP) / 5
    UNIT = 0.18
    DH = UNIT * (len(gates) + 0.2)
    y0 = top + 0.44  # two title lines
    m, ticks, tick_labels = _symmetric_axis(max(abs(x) for x in d["dfpr_range"]), DW, DGAP / 2 - 0.04,
                                            PAPER_RC["xtick.labelsize"])
    lo, hi = -m, m
    for k, (side, stratum) in enumerate(fd.FIG3_PANELS):
        p = d["panels"][k]
        ax = page.axes(DL + k * (DW + DGAP), y0, DW, DH)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(gates) - 0.4, -0.6)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter(tick_labels))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.axvline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.set_title(p["title"].replace(", ", "\n", 1), loc="center", fontsize=PAPER_RC["axes.titlesize"])
        ax.yaxis.set_major_locator(FixedLocator(range(len(gates))))
        ax.yaxis.set_major_formatter(FixedFormatter(names) if k == 0 else NullFormatter())
        ax.tick_params(axis="y", length=0)
        dots = {x["gate"]: x for x in d["dots"] if (x["side"], x["stratum"]) == (side, stratum)}
        for i, g in enumerate(gates):
            x = dots[g]
            if x["matched_dfpr"] is None:
                ax.text(lo + 0.04 * (hi - lo), i, "n/a", fontsize=9, color=MUTED, va="center")
                continue
            _errbar(ax, x["matched_dfpr"], i, x["ci95_lo"], x["ci95_hi"], SLOTS[0], horizontal=True, lw=1.2, cap=2.4)
            _dot(ax, x["matched_dfpr"], i, SLOTS[0], "o", hollow=x["edit_set"] == "subset", size=5)
    bottom = y0 + DH
    page.text(DL + (page.W - R - DL) / 2, bottom + 0.27, PAPER_DFPR_LABEL, PAPER_RC["axes.labelsize"], INK2,
              ha="center")
    style = {"linewidth": 1.2 if lines else 0.0}
    handles = [Line2D([], [], color=SLOTS[0], linestyle="-" if lines else "none", marker="o", markersize=5,
                      markerfacecolor=SLOTS[0], markeredgecolor=SURFACE, label="every-edit gate", **style),
               Line2D([], [], color=SLOTS[0], linestyle=DASH if lines else "none", marker="o", markersize=5,
                      markerfacecolor=SURFACE, markeredgecolor=SLOTS[0], markeredgewidth=1.1,
                      label="loop-sample gate", **style)]
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04 / page.W, 1 - (bottom + 0.08) / page.H),
                    handlelength=2.2 if lines else 1.0, labelspacing=0.4, borderaxespad=0.0)


def _dfpr_row_depth(d: dict, gates: list[str]) -> float:
    return 0.44 + 0.18 * (len(gates) + 0.2) + 0.52


def paper_fig3(d: dict, part: str | None) -> Page:
    if part not in PARTS["fig3"]:
        raise fd.Refused("fig3 --paper takes --part dfpr (the main text's panels) or --part full (the Supplement's)")
    for x in d["dots"]:  # a drawn dot's fill says its gate's kind, so the two must agree (n/a dots are not drawn)
        if x["matched_dfpr"] is not None and x["gate"] != "greedy" and \
                (x["edit_set"] == "subset") != (x["gate"] in fd.SAMPLED_GATES):
            raise fd.Refused("figure3.json has a dot whose edit set is not its gate's (every edit or the loop sample), "
                             "so its hollow or filled dot would mislabel it")
    gates = [g for g in fd.FIGURE_GATES if part == "full" or g != "greedy"]
    if part == "dfpr":
        page = Page(PAPER_W, 0.05 + _dfpr_row_depth(d, gates))
        _paper_dfpr_row(page, d, gates, 0.05, lines=False)
        return page
    fs = PAPER_RC["legend.fontsize"]
    RL, PW, GX, T, XL = 0.62, 1.55, 0.2, 0.3, 0.5  # left, panel, gap, title, x label depths (inches)
    ROW = T + PW + XL
    page = Page(PAPER_W, 2 * ROW + 0.1 + _dfpr_row_depth(d, gates))
    for k, p in enumerate(d["panels"]):
        row, col = (0, k) if p["side"] == "scm" else (1, k - 3)
        ax = page.axes(RL + col * (PW + GX), row * ROW + T, PW, PW)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal", adjustable="box")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
            axis.set_major_formatter(FixedFormatter(["0", "", "0.5", "", "1"]))
        ax.grid(True)
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.9, linestyle=(0, (1.5, 2.0)), zorder=1)
        ax.set_title(p["title"], loc="left")
        ax.set_xlabel(PAPER_ROC_LABELS[0])
        if col == 0:
            ax.set_ylabel(PAPER_ROC_LABELS[1])
        else:
            ax.tick_params(labelleft=False)
        for c in p["curves"]:
            if not c["xy"]:
                continue
            st = gate_style(c["gate"])
            ax.plot([a for a, _ in c["xy"]], [b for _, b in c["xy"]], color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.1, marker=st["marker"], markevery=0.11, markersize=3.6, markerfacecolor=st["color"],
                    markeredgecolor=SURFACE, markeredgewidth=0.4, zorder=2)
    handles = []
    for g in fd.FIGURE_GATES:
        st = gate_style(g)
        handles.append(Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=1.3, marker=st["marker"],
                              markersize=4.5, markerfacecolor=st["color"], markeredgecolor=SURFACE,
                              markeredgewidth=0.5, label=fd.PAPER_GATES[g]))
    handles.append(Line2D([], [], color=AXIS, linewidth=0.9, linestyle=(0, (1.5, 2.0)), label="chance"))
    lw = _legend_width([h.get_label() for h in handles], fs)
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((PAPER_W - lw - 0.02) / PAPER_W,
                                                                       1 - (ROW + 0.02) / page.H),
                    handlelength=2.2, labelspacing=0.42, borderaxespad=0.0)
    _paper_dfpr_row(page, d, gates, 2 * ROW + 0.1, lines=True)
    return page


def paper_fig4(d: dict, part: str | None) -> Page:
    if d["holm"] is not None and d["holm"]["synthetic"]:
        raise fd.Refused("the g3.json given is a dry run's (synthetic); --paper draws no dry run")
    fs, STEP = 9.0, 0.17
    W, L, PW, GAP, T = PAPER_W, 0.78, 2.3, 0.95, 0.3
    RK = T + PW + 0.6  # the rank lists' top, under the panels' x labels
    LEGY = RK + STEP * (1 + len(fd.TAU_GATES)) + 0.15
    page = Page(W, LEGY + 0.45)
    vals = [v for s in d["strata"].values() for p in s["points"] for side in fd.SIDES
            for v in (p[side]["point"], p[side]["ci95_lo"], p[side]["ci95_hi"])]
    lo, hi = _range(vals)
    for col, st in enumerate(fd.TWO_STRATA):
        s = d["strata"][st]
        ax = page.axes(L + col * (PW + GAP), T, PW, PW)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(True)
        if lo <= 0 <= hi:
            ax.axhline(0.0, color=AXIS, linewidth=0.9, zorder=1)
            ax.axvline(0.0, color=AXIS, linewidth=0.9, zorder=1)
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.9, linestyle=(0, (1.5, 2.0)), zorder=1)
        ax.set_title(f"n = {int(st[2:]):,}: τ-b = {_fmt(s['tau_b'])}", loc="left")
        ax.set_xlabel("FPR difference, SCM tasks")
        ax.set_ylabel("FPR difference, real datasets")
        for p in s["points"]:
            i = fd.TAU_GATES.index(p["gate"])
            color, marker = SLOTS[i], EVERY_MARKERS[i]
            x, y = p["scm"]["point"], p["real"]["point"]
            if p["scm"]["ci95_lo"] is not None and p["scm"]["ci95_hi"] is not None:
                _errbar(ax, x, y, p["scm"]["ci95_lo"], p["scm"]["ci95_hi"], color, horizontal=True, lw=1.1)
            _errbar(ax, x, y, p["real"]["ci95_lo"], p["real"]["ci95_hi"], color, lw=1.1)
            _dot(ax, x, y, color, marker, size=6.5)
        x0 = L + col * (PW + GAP)
        page.text(x0, RK, "Ranks (SCM, real)", fs, INK, "bold")
        for j, p in enumerate(sorted(s["points"], key=lambda p: fd.TAU_GATES.index(p["gate"]))):
            page.text(x0, RK + STEP * (j + 1), f"{fd.PAPER_GATES[p['gate']]}: {p['rank_scm']:g}, {p['rank_real']:g}",
                      fs, INK2)
    handles = [Line2D([], [], color=SLOTS[i], linestyle="none", marker=EVERY_MARKERS[i], markersize=6.5,
                      markerfacecolor=SLOTS[i], markeredgecolor=SURFACE, label=fd.PAPER_GATES[g])
               for i, g in enumerate(fd.TAU_GATES)]
    page.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L / W, 1 - LEGY / page.H), ncol=3,
                    columnspacing=1.4, borderaxespad=0.0)
    return page


PAPER_DRAW = {"fig1": paper_fig1, "fig2": paper_fig2, "fig3": paper_fig3, "fig4": paper_fig4}


def paper_texts(fig: Figure) -> list:
    """Every text the figure draws: tick labels inside their axis' view only, and every other visible, non-empty
    text (titles, axis labels, legend entries, figure and axes texts)."""
    out, ticks = [], set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tick.label1, tick.label2):
                    ticks.add(id(lab))
                    if lab.get_visible() and lab.get_text().strip() and lo - tol <= tick.get_loc() <= hi + tol:
                        out.append(lab)
    out += [t for t in fig.findobj(Text) if id(t) not in ticks and t.get_visible() and t.get_text().strip()]
    return out


def paper_layout(page: Page) -> dict:
    """The drawn texts, their smallest size and the layout faults: texts that overlap one another, or reach past the
    page's edge."""
    canvas = FigureCanvasAgg(page.fig)
    canvas.draw()
    r = canvas.get_renderer()
    texts = paper_texts(page.fig)
    boxes = [t.get_window_extent(r) for t in texts]
    w, h = page.fig.bbox.width, page.fig.bbox.height
    clipped = sum(1 for b in boxes if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > w + 0.5 or b.y1 > h + 0.5)
    overlaps = sum(1 for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                   if min(boxes[i].x1, boxes[j].x1) - max(boxes[i].x0, boxes[j].x0) > 0.5
                   and min(boxes[i].y1, boxes[j].y1) - max(boxes[i].y0, boxes[j].y0) > 0.5)
    return {"texts": sorted({t.get_text() for t in texts}), "min_text_pt": min(t.get_fontsize() for t in texts),
            "page_in": [round(page.W, 4), round(page.H, 4)], "overlaps": overlaps, "clipped": clipped}


def caption_notes(figure: str, d: dict, part: str | None) -> list[str]:
    """The default render's in-image title, subtitle and notes, which --paper leaves out (the caption carries what it
    needs of them)."""
    if figure == "fig1":
        return [TITLES["fig1"], d["note"], d["caption"]]
    if figure == "fig2":
        a, b = fig2_note_texts(d)
        if part == "sq":
            s = d["selection"]
            return [f"R31: selection quality SQ by arm and n, at K = {s['K']}, all loops. Role: "
                    f"{'exploratory' if s['exploratory'] else (s['role'] or 'descriptive')}.", b]
        label = d["label"] or "exploratory"
        return [TITLES["fig2"], label[0].upper() + label[1:] + ".", a]
    if figure == "fig3":
        return [TITLES["fig3"], fig3_subtitle(d), fig3_note(d)]
    return [TITLES["fig4"], fig4_subtitle(d), FIG4_NOTE]


def paper_labels(figure: str, d: dict, part: str | None) -> dict:
    """The paper's names used, by the inputs' codes."""
    if figure == "fig1":
        return {s["id"]: fd.PAPER_FIG1[s["id"]] for s in d["series"]}
    if figure == "fig2" and part == "sq":
        return {r["arm"]: fd.PAPER_ARMS[r["arm"]] for r, _ in paper_sq_rows(d)}
    if figure == "fig2":
        return {k: v for k, v in fd.PAPER_DECOMP.items() if k != "k300" or d["k300_present"]}
    if figure == "fig3":
        return {g: fd.PAPER_GATES[g] for g in fd.FIGURE_GATES if part == "full" or g != "greedy"}
    return {g: fd.PAPER_GATES[g] for g in fd.TAU_GATES}


# summary, meta --------------------------------------------------------------------------------------------------------
def drawn(figure: str, d: dict, part: str | None = None) -> dict:
    """The values drawn (summary.json): every point and interval; for figure 3, each curve's vertex count and AUC.
    A --paper part draws only its own: fig2's ``decomposition`` the panels, ``sq`` the selection rows (in the order
    drawn); fig3's ``dfpr`` the dots without greedy's."""
    if figure == "fig1":
        return {"series": [{"id": s["id"], "label": s["label"], "present": bool(s["points"]), "points": [
            {k: p[k] for k in ("n_val", "point", "ci95_lo", "ci95_hi", "source")} for p in s["points"]]}
            for s in d["series"]]}
    if figure == "fig2":
        out = {"panels": [{"n_val": p["n_val"], "points": [
            {k: q[k] for k in ("quantity", "K", "loop_set", "arm", "loops", "point", "ci95_lo", "ci95_hi")}
            for q in p["points"]]} for p in d["panels"]]}
        if d["selection"] is not None and part != "decomposition":
            rows = d["selection"]["rows"] if part is None else [r for r, _ in paper_sq_rows(d)]
            out["selection_quality"] = [{k: r[k] for k in ("namespace", "arm", "n_val", "gated", "gate", "machine_mix",
                                                           "loops")} | {"SQ": r["SQ"]} for r in rows]
        if part == "sq":
            del out["panels"]
        return out
    if figure == "fig3":
        out = {"curves": [{"side": p["side"], "stratum": p["stratum"], "gate": c["gate"], "label": c["label"],
                           "edit_set": c["edit_set"], "n_edits": c["n_edits"], "auc": c["auc"],
                           "vertices_drawn": len(c["xy"]), "vertices_from": c["source"]}
                          for p in d["panels"] for c in p["curves"]],
               "dots": [{k: x[k] for k in ("side", "stratum", "gate", "label", "edit_set", "n_edits", "matched_dfpr",
                                           "ci95_lo", "ci95_hi")} for x in d["dots"]]}
        if part == "dfpr":
            out = {"dots": [x for x in out["dots"] if x["gate"] != "greedy"]}
        return out
    holm = {} if d["holm"] is None else {"tau_holm": {k: d["holm"][k] for k in ("interval", "level")}}
    return {"tau_mean": d["tau_mean"], "tau_ci95": d["tau_ci95"], **holm,
            "strata": {st: {"tau_b": s["tau_b"], "points": s["points"]} for st, s in d["strata"].items()}}


def role_of(figure: str, d: dict) -> tuple[str, bool, list[str]]:
    """(role, exploratory, labels) of a figure."""
    if figure == "fig1":
        return d["role"] or fd.DESCRIPTIVE, False, [d["role"] or fd.DESCRIPTIVE]
    if figure == "fig2":
        labels = ["exploratory"]
        if d["selection"] is not None:
            labels.append("exploratory" if d["selection"]["exploratory"] else (d["selection"]["role"] or "descriptive"))
        return "exploratory", True, sorted(set(labels))
    if figure == "fig3":
        return ("descriptive; exploratory where labelled" if d["exploratory"] else fd.DESCRIPTIVE), d["exploratory"], \
            list(d["labels"] or [fd.DESCRIPTIVE])
    return fd.DESCRIPTIVE, False, [fd.DESCRIPTIVE]


def statistics(figure: str, d: dict) -> dict:
    """The statistics behind what is drawn, copied from the inputs (no statistic is computed here)."""
    if figure == "fig1":
        return {"drawn": "no new statistic: the points and 95% intervals of fig1_data.csv as analysis/m4_fig1.py wrote "
                         "them", "sources": d["statistics"]}
    if figure == "fig2":
        out = {"drawn": "no new statistic: the decomposition rows' points and 95% intervals (subset 'all'; luna's grid "
                        "at K = 10, 30, 100 and the K = 300 subset at K = 300) and, when given, the selection rows' SQ",
               "decomposition": d["statistics"]}
        if d["selection"] is not None:
            out.update(selection_statistic=d["selection"]["statistic"],
                       selection_statistic_status=d["selection"]["statistic_status"],
                       selection_readings=d["selection"]["readings"])
        return out
    if figure == "fig3":
        return {"drawn": "no new statistic: figure3.json's ROC vertices (or roc.json's every vertex) and the "
                         "evaluator's matched_dfpr with its 95% interval", "source": d["statistic"],
                "encoding_source": d["encoding"], "thinning": d["thinning"]}
    if d["holm"] is not None:
        return {"drawn": "no new statistic: figure4.json's points, intervals, ranks and tau-b, and tau's Holm-level "
                         "interval quoted from g3.json's tau row", "source": d["statistic"],
                "rank_rule": d["rank_rule"], "holm_source": d["holm"]["source"]}
    return {"drawn": "no new statistic: figure4.json's points, intervals, ranks and tau-b", "source": d["statistic"],
            "rank_rule": d["rank_rule"]}


def summary_json(figure: str, loaded: dict, run_id: str, paper: dict | None = None) -> dict:
    """What was drawn and from what. With ``paper`` (--paper: its part, layout and PNG size), ``drawn`` is the part's
    and ``paper`` records the part, the page, every text drawn, the paper's names used and the default render's notes
    left out of the image (``caption_notes``); without it, as before --paper existed."""
    s = _summary_json(figure, loaded, run_id)
    if paper is not None:
        d, part = loaded["data"], paper["part"]
        s["drawn"] = drawn(figure, d, part)
        lay = paper["layout"]
        s["paper"] = {"part": part, "page_in": lay["page_in"], "png_dpi": PAPER_DPI, "png_px": paper["png_px"],
                      "min_text_pt": lay["min_text_pt"], "layout": {"overlaps": lay["overlaps"],
                                                                    "clipped": lay["clipped"]},
                      "labels": paper_labels(figure, d, part), "texts": lay["texts"],
                      "caption_notes": caption_notes(figure, d, part)}
    return s


def _summary_json(figure: str, loaded: dict, run_id: str) -> dict:
    d = loaded["data"]
    role, expl, labels = role_of(figure, d)
    s = {"format": fd.FORMAT, "figure": figure, "run_id": run_id, "title": TITLES[figure], "role": role,
         "exploratory": expl,
         "labels": labels, "inputs": loaded["inputs"], "files": [f"{figure}.pdf", f"{figure}.png"],
         "statistics": statistics(figure, d), "encoding": {"palette": ENCODING["palette"],
                                                            "chrome": ENCODING["chrome"], figure: ENCODING[figure]},
         "missing": d["missing"], "drawn": drawn(figure, d), "not_shown": NOT_SHOWN[figure]}
    if figure == "fig1":
        s.update(caption=d["caption"], note=d["note"], g3_synthetic=d["synthetic"])
    if figure == "fig2":
        s.update(label=d["label"], candidates=d["candidates"], B=d["B"], seed=d["seed"],
                 k300_present=d["k300_present"], settings_pooled=d["settings_pooled"],
                 arm_labels={"grid": fd.LUNA_ARM, "k300": fd.LUNA_K300_ARM},
                 selection=None if d["selection"] is None else {
                     k: d["selection"][k] for k in ("run_id", "K", "B", "exploratory", "role", "undefined")})
    if figure == "fig3":
        s.update(vertex_source=d["vertex_source"], exploratory_gates=d["exploratory_gates"],
                 evaluations=d["evaluations"], B=d["B"])
    if figure == "fig4":
        s.update(evaluations=d["evaluations"], B=d["B"])
        if d["holm"] is not None:
            s.update(tau_holm={**d["holm"], "quoted_as": holm_text(d["holm"])})
    return s


def summary_md(s: dict, command: str) -> str:
    n = s["figure"][-1]
    L = [f"# {s['title']}", "", "Generated by `analysis/figures/render.py`; do not edit by hand.", ""]
    if s["exploratory"]:
        L += [f"**EXPLORATORY.** Role: {s['role']}; labels: {', '.join(s['labels'])}.", ""]
    else:
        L += [f"**{s['role'][0].upper()}{s['role'][1:]}.**", ""]
    if s.get("paper"):
        p = s["paper"]
        L += [f"**Paper mode** (`--paper`{'' if p['part'] is None else ', part `' + p['part'] + '`'}): no title, "
              f"subtitle, note or run id inside the image; the paper's names; {p['page_in'][0]} × {p['page_in'][1]} "
              f"in, {p['png_dpi']} dpi ({p['png_px'][0]} × {p['png_px'][1]} px); smallest text {p['min_text_pt']:g} "
              "pt. The default render's notes, left out of the image, are under \"Caption notes\".", ""]
    if s.get("g3_synthetic"):
        L += ["**SYNTHETIC:** the g3.json behind figure 1's inputs is a dry run's.", ""]
    if (s.get("tau_holm") or {}).get("synthetic"):
        L += ["**SYNTHETIC:** the g3.json behind figure 4's Holm-level interval is a dry run's.", ""]
    if s.get("caption"):
        L += [f"**Caption.** {s['caption']}", ""]
    if s.get("tau_holm"):
        L += [f"**Quoted from `g3.json`'s primary test row `tau`** (not computed): {s['tau_holm']['quoted_as']}.", ""]
    L += [f"![Figure {n}]({s['figure']}.png)", "",
          f"- Files: `{s['figure']}.pdf` (TrueType fonts embedded), `{s['figure']}.png` (200 dpi).", "- Inputs:"]
    L += [f"  - `{i['path']}` ({i['format']}; sha256 `{i['sha256']}`)" for i in s["inputs"]]
    L += ["", "## Not in the inputs", ""]
    L += [f"- {json.dumps(m, ensure_ascii=False)}" for m in s["missing"]] or ["- none"]
    L += ["", "## What this does not show", ""] + [f"- {t}" for t in s["not_shown"]]
    if s.get("paper"):
        L += ["", "## Caption notes", ""] + [f"- {t}" for t in s["paper"]["caption_notes"]]
        L += ["", "## The paper's names", ""] + [f"- `{k}`: {v}" for k, v in s["paper"]["labels"].items()]
    L += ["", f"Encoding: {s['encoding'][s['figure']]}.", "", f"Command: `{command}`", ""]
    return LF.join(L)


def packages() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _sha_or_none(p: Path) -> str | None:
    return fd.sha256_file(p) if p.is_file() else None


# the command line -----------------------------------------------------------------------------------------------------
def outputs_of(figure: str) -> tuple[str, ...]:
    return (f"{figure}.pdf", f"{figure}.png", "summary.json", "summary.md", "meta.json")


def render(figure: str, d: dict, paper: bool = False, part: str | None = None) -> tuple[dict[str, bytes], dict | None]:
    """The PDF and PNG bytes of one figure, and with ``paper`` its layout (``paper_layout``; refused when texts
    overlap, leave the page or are smaller than ``PAPER_MIN_PT``)."""
    with matplotlib.rc_context(PAPER_RC if paper else RC):
        page = PAPER_DRAW[figure](d, part) if paper else DRAW[figure](d)
        out = {}
        for ext, kw in (("pdf", {"metadata": PDF_METADATA}), ("png", {"dpi": PAPER_DPI if paper else DPI})):
            buf = io.BytesIO()
            page.fig.savefig(buf, format=ext, **kw)
            out[f"{figure}.{ext}"] = buf.getvalue()
        if not paper:
            return out, None
        layout = paper_layout(page)
    if layout["overlaps"] or layout["clipped"]:
        raise fd.Refused(f"paper layout: {layout['overlaps']} pairs of texts overlap and {layout['clipped']} texts "
                         "reach past the page")
    if layout["min_text_pt"] < PAPER_MIN_PT - 1e-9:
        raise fd.Refused(f"paper layout: a text is smaller than {PAPER_MIN_PT:g} pt")
    return out, layout


def png_size(png: bytes) -> list[int]:
    """A PNG's width and height in pixels (its IHDR chunk)."""
    return [int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")]


def parts_of(figure: str, paper: bool, part: str | None) -> str | None:
    """The part drawn: refused for --part without --paper, a part the figure does not have, and fig3 --paper without
    one; fig2 --paper draws its decomposition unless told otherwise."""
    if part is not None and not paper:
        raise fd.Refused("--part is read with --paper only")
    if part is not None and part not in PARTS.get(figure, ()):
        raise fd.Refused(f"{figure} has no part {part!r} (" + (", ".join(PARTS[figure]) if figure in PARTS else "none")
                         + ")")
    if paper and figure == "fig3" and part is None:
        raise fd.Refused("fig3 --paper takes --part dfpr (the main text's panels) or --part full (the Supplement's)")
    return part if part is not None else (PART_DEFAULT.get(figure) if paper else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=SCRIPT, description=__doc__.split(LF)[0])
    ap.add_argument("figure", choices=fd.FIGURES)
    ap.add_argument("--in", dest="inputs", action="append", required=True, help="an input file or folder (repeatable)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--paper", action="store_true", help="the paper's form: no in-image title, notes or run ids; the "
                                                         "paper's names; 6.5 in wide; 300 dpi")
    ap.add_argument("--part", choices=("decomposition", "sq", "dfpr", "full"), default=None,
                    help="with --paper: fig2's decomposition (the default) or sq; fig3's dfpr or full")
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = " ".join(["uv run --project analysis/figures python", SCRIPT, a.figure,
                        *(["--paper"] if a.paper else []), *(["--part", a.part] if a.part else []),
                        *[x for p in a.inputs for x in ("--in", fd.rel(p))], "--out", fd.rel(a.out)])
    names = outputs_of(a.figure)
    run_id = a.out.resolve().name  # the --out folder's name (results/<experiment>/<run_id>/)
    try:
        there = [n for n in names if (a.out / n).exists()]
        if there:
            raise fd.Refused(f"{fd.rel(a.out)} already holds {', '.join(there)}; outputs are never overwritten")
        part = parts_of(a.figure, a.paper, a.part)
        loaded = fd.load(a.figure, a.inputs)
        images, layout = render(a.figure, loaded["data"], a.paper, part)
        paper = None if layout is None else {"part": part, "layout": layout,
                                             "png_px": png_size(images[f"{a.figure}.png"])}
        s = summary_json(a.figure, loaded, run_id, paper)
        files = {**images, "summary.json": (json.dumps(s, indent=1, ensure_ascii=False) + LF).encode("utf-8"),
                 "summary.md": summary_md(s, command).encode("utf-8")}
        shas = {k: sha256_bytes(v) for k, v in files.items()}
        meta = {"experiment": "m4-figures", "figure": a.figure, "run_id": run_id,
                "run_id_rule": "the --out folder's name", "generated_by": SCRIPT, "role": s["role"],
                "exploratory": s["exploratory"], "script_sha256": fd.sha256_file(HERE / "render.py"),
                "figdata_sha256": fd.sha256_file(HERE / "figdata.py"),
                "environment": {"pyproject_sha256": _sha_or_none(HERE / "pyproject.toml"),
                                "uv_lock_sha256": _sha_or_none(HERE / "uv.lock")},
                "inputs": loaded["inputs"], "outputs": shas, "matplotlib": matplotlib.__version__,
                "packages": packages(), "settings": {"pdf.fonttype": 42, "ps.fonttype": 42, "png_dpi": DPI,
                                                     "pdf_metadata": PDF_METADATA, "backend": "Agg"},
                "git": fd.git_info(), "prereg_sha256": _sha_or_none(fd.REPO / "PREREG.md"), "command": command,
                "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                "exit_reason": "done", "paid_calls": 0, "cost_usd": 0.0, "containers": 0}
        if paper is not None:
            meta["paper"] = {"part": part, "png_dpi": PAPER_DPI, "png_px": paper["png_px"],
                             "page_in": layout["page_in"], "min_text_pt": layout["min_text_pt"]}
            meta["settings"]["png_dpi"] = PAPER_DPI
        files["meta.json"] = (json.dumps(meta, indent=1, ensure_ascii=False) + LF).encode("utf-8")
        shas["meta.json"] = sha256_bytes(files["meta.json"])
        a.out.mkdir(parents=True, exist_ok=True)
    except fd.Refused as e:
        sys.stderr.write(f"refused: {e}{LF}")
        return 2
    except Exception as e:  # noqa: BLE001 - any other failure: one fixed line, no traceback, nothing written
        sys.stderr.write(f"refused: internal error ({type(e).__name__}){LF}")
        return 2
    print(f"inputs: {len(loaded['inputs'])} files")
    for name in names:
        (a.out / name).write_bytes(files[name])
        print(f"wrote {fd.rel(a.out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
