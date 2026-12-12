"""The paper's Figure 1: a two-panel schematic. It draws no data.

(a) One loop step and the trust boundary: the hidden SCM gives training rows to the train sandbox and unlabeled
inputs to the predict sandbox; the proposer and both sandboxes sit inside the dashed trust boundary; the scorer,
outside it, computes V on the validation labels (feedback, and the acceptance rule, which updates the incumbent) and
T from the exact P(y|x) on 10^6 private inputs (logged only, never shown). A dotted side note names what stays
outside the loop's decisions: gates scored offline, and the shadow validation sets scored with each proposal.

(b) The accounting of the gain: one bar for the validation gain, split into true gain and optimism, and optimism
split again into selection on noise and loop adaptivity. The segment sizes are arbitrary.

Copied from the preprint draft's ``drafts/preprint/tools/schematic.py`` (gitignored) on 2026-12-04, with three
changes (results/decisions.md, 2026-12-04): the text "Schematic; no data" and panel (b)'s dashed "exploratory" bracket
and its label are gone (the caption says both), and it writes to an ``--out`` folder with a ``meta.json``. The
drawing is otherwise the draft's. Run from the repository root, in the figures' own environment only::

    UV_PROJECT_ENVIRONMENT="$HOME/bll-figures-venv" uv run --project analysis/figures --locked \
        python analysis/figures/schematic.py --out results/m4-figures/<run id>

**Writes** to ``--out``, which must not exist yet (refused otherwise, exit 2, nothing written): ``schematic.png`` (300
dpi), ``schematic.svg`` (no date, fixed hash salt, so the same script gives the same bytes) and ``meta.json`` (the
run id, the ``--out`` folder's name; this script's and figdata.py's sha256, the git commit with
``figdata.git_info``'s dirty-tracked and untracked-code flags, matplotlib's and the other packages' versions, the
command, UTC times, every text drawn and the outputs' sha256s). The figure is laid out in inches from the top left.
Before writing, the script checks that every text lies inside the figure, that no two texts overlap, that a box's own
text lies inside it, and that no other text touches a box, an arrow or a bracket; a failed check prints ``layout:
...`` lines and exits 1 without writing. **Prints** ``wrote <path> sha256 <hex>`` per file.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import figdata as fd  # noqa: E402

HERE = Path(__file__).resolve().parent
SCRIPT = "analysis/figures/schematic.py"
LF = "\n"
PACKAGES = ("matplotlib", "numpy", "contourpy", "cycler", "fonttools", "kiwisolver", "pillow", "pyparsing",
            "python-dateutil", "packaging", "tzdata")
OUTPUTS = ("schematic.png", "schematic.svg", "meta.json")

W, H = 6.5, 3.15  # inches
DPI = 300

# greyscale only: shapes, line styles, hatching and direct labels carry every distinction
INK, INK2, MUTED = "#0b0b0b", "#3d3d3a", "#6b6a66"
FILL_IN = "#ffffff"      # inside the trust boundary
FILL_OUT = "#e4e4e2"     # the scorer side
FILL_SCM = "#c4c4c0"     # the hidden SCM
FILL_TRUE = "#d6d6d3"    # (b) true gain
FILL_ADAPT = "#8f8e89"   # (b) loop adaptivity

T_TITLE, T_BOX, T_BODY = 8.0, 7.5, 7.0  # point sizes; nothing smaller than 7 pt
LH = 0.122        # body line height, inches (7 pt at about 1.25 spacing)
LH_TITLE = 0.135  # box-title line height

RC = {"font.family": "DejaVu Sans", "font.size": T_BODY, "svg.fonttype": "path", "svg.hashsalt": "bottomless-fig1",
      "text.color": INK, "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff", "hatch.linewidth": 0.8}
PNG_METADATA = {"Software": None}
SVG_METADATA = {"Date": None, "Creator": None}


class Canvas:
    """The figure, laid out in inches from the top left, and what the layout check reads: each text with its owning
    box (or None) and whether it may sit on a line, the solid boxes no foreign text may touch, and the arrows,
    brackets and frame edges no text may touch."""

    def __init__(self):
        self.fig = Figure(figsize=(W, H))
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)  # inches, y down
        self.ax.set_axis_off()
        self.texts: list = []  # (artist, owning box or None, exempt from the line check)
        self.rects: list = []  # (x0, y0, x1, y1)
        self.segs: list = []  # ((x0, y0), (x1, y1))

    def text(self, x, y, s, size=T_BODY, weight="normal", style="normal", ha="left", va="top", color=INK, rotation=0,
             bg=False, owner=None, on_line=False):
        t = self.ax.text(x, y, s, fontsize=size, fontweight=weight, fontstyle=style, ha=ha, va=va, color=color,
                         rotation=rotation, rotation_mode="anchor" if rotation else "default", zorder=6,
                         linespacing=1.25)
        if bg:
            t.set_bbox({"facecolor": "#ffffff", "edgecolor": "none", "pad": 2.0})
        self.texts.append((t, owner, on_line))
        return t

    def box(self, x0, y0, x1, y1, title, lines=(), *, fill=FILL_IN, ls="-", lw=0.9, italic=(), colors=None, zorder=2):
        """A box from (x0, y0) to (x1, y1), its bold title and body lines centred in it."""
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.035",
                                         facecolor=fill, edgecolor=INK, linewidth=lw, linestyle=ls, zorder=zorder))
        rect = (x0, y0, x1, y1)
        self.rects.append(rect)
        total = (LH_TITLE if title else 0) + LH * len(lines)
        y = y0 + (y1 - y0 - total) / 2
        cx = (x0 + x1) / 2
        if title:
            self.text(cx, y, title, size=T_BOX, weight="bold", ha="center", owner=rect)
            y += LH_TITLE
        for i, s in enumerate(lines):
            self.text(cx, y, s, ha="center", style="italic" if i in italic else "normal",
                      color=(colors or {}).get(i, INK2), owner=rect)
            y += LH
        return rect

    def arrow(self, points, *, lw=0.9, color=INK2):
        """A polyline through ``points`` with an arrowhead at the last point."""
        for a, b in zip(points[:-1], points[1:]):
            self.segs.append((a, b))
        if len(points) > 2:
            xs, ys = zip(*points[:-1])
            self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
        self.ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=6 + 2 * lw, lw=lw,
                                          color=color, shrinkA=0, shrinkB=0, zorder=3, joinstyle="miter",
                                          capstyle="butt"))

    def bracket(self, x, y0, y1, *, tick, ls="-"):
        """A vertical bracket at ``x`` from ``y0`` to ``y1``, its ticks ``tick`` long (negative: pointing left)."""
        pts = [(x + tick, y0), (x, y0), (x, y1), (x + tick, y1)]
        for a, b in zip(pts[:-1], pts[1:]):
            self.segs.append((a, b))
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=INK, lw=0.9, ls=ls, zorder=3)


def draw() -> Canvas:
    c = Canvas()
    ax, text, box, arrow = c.ax, c.text, c.box, c.arrow
    # (a) one loop step and the trust boundary ------------------------------------------------------------------------
    text(0.02, 0.03, "(a) One loop step and the trust boundary", size=T_TITLE, weight="bold")

    BX0, BY0, BX1, BY1 = 0.03, 0.32, 2.66, 1.99  # the trust boundary: a dashed frame
    ax.add_patch(Rectangle((BX0, BY0), BX1 - BX0, BY1 - BY0, facecolor="none", edgecolor=INK, linewidth=1.1,
                           linestyle=(0, (4.5, 2.5)), zorder=1))
    c.segs += [((BX0, BY0), (BX1, BY0)), ((BX1, BY0), (BX1, BY1)), ((BX1, BY1), (BX0, BY1)), ((BX0, BY1), (BX0, BY0))]
    text(BX0 + 0.09, BY0, "trust boundary", style="italic", va="center", bg=True, on_line=True)

    # inside: the proposer, the train sandbox, the predict sandbox
    P = box(0.14, 0.48, 1.52, 1.14, "proposer", ["prompt: incumbent script,", "last 10 proposals with",
                                                 "decisions and feedback"])
    T = box(0.14, 1.42, 1.17, 1.88, "train sandbox", ["training rows only"])
    Q = box(1.45, 1.42, 2.52, 1.88, "predict sandbox", ["unlabeled", "mixed stream"])
    X_TR, X_PR = 0.52, 1.70  # the two columns of vertical arrows

    arrow([(X_TR, P[3]), (X_TR, T[1])])
    text(X_TR + 0.07, (P[3] + T[1]) / 2, "proposal", va="center", color=INK2)
    Y_MID = (T[1] + T[3]) / 2
    arrow([(T[2], Y_MID), (Q[0], Y_MID)])

    # outside: the acceptance rule and the scorer
    A = box(2.95, 0.30, 4.22, 0.74, "acceptance rule", ["greedy or a gate"], fill=FILL_OUT)
    S = (2.95, 0.98, 4.22, 2.06)
    ax.add_patch(FancyBboxPatch(S[:2], S[2] - S[0], S[3] - S[1], boxstyle="round,pad=0,rounding_size=0.035",
                                facecolor=FILL_OUT, edgecolor=INK, linewidth=0.9, zorder=2))
    c.rects.append(S)
    CX = (S[0] + S[2]) / 2
    text(CX, S[1] + 0.06, "scorer", size=T_BOX, weight="bold", ha="center", owner=S)
    text(CX, S[1] + 0.06 + LH_TITLE + 0.01, "V on validation labels", ha="center", owner=S)
    # T's part of the scorer: a dotted inset, so "logged only" reads as a store apart from the loop
    I = (S[0] + 0.06, S[1] + 0.40, S[2] - 0.06, S[3] - 0.06)  # noqa: E741
    ax.add_patch(FancyBboxPatch(I[:2], I[2] - I[0], I[3] - I[1], boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor="#ffffff", edgecolor=INK, linewidth=0.7, linestyle=(0, (1.2, 1.2)),
                                zorder=2.5))
    for i, s in enumerate(["T from exact P(y|x)", "on 10⁶ private inputs", "logged only,", "never shown"]):
        text(CX, I[1] + 0.05 + i * LH, s, ha="center", color=INK if i < 2 else INK2,
             style="italic" if i >= 2 else "normal", owner=I)

    # predict sandbox -> scorer
    arrow([(Q[2], Y_MID), (S[0], Y_MID)])
    # scorer (V) -> acceptance rule
    X_V = 3.95
    arrow([(X_V, S[1]), (X_V, A[3])], color=INK)
    text(X_V + 0.06, (S[1] + A[3]) / 2, "V", va="center")
    # acceptance rule -> proposer (the incumbent); scorer -> proposer (feedback)
    X_LAB = (P[2] + BX1) / 2
    Y_INC = (A[1] + A[3]) / 2 + 0.04
    arrow([(A[0], Y_INC), (P[2], Y_INC)], color=INK)
    text(X_LAB, Y_INC - 0.035, "updates incumbent", ha="center", va="bottom")
    Y_FB = S[1] + 0.11
    arrow([(S[0], Y_FB), (P[2], Y_FB)], color=INK)
    text(X_LAB, Y_FB - 0.035, "feedback", ha="center", va="bottom")

    # the hidden SCM, outside everything, at the bottom
    G = box(0.14, 2.44, 4.22, 2.72, "hidden SCM", [], fill=FILL_SCM, lw=1.1)
    Y_LAB = (BY1 + G[1]) / 2
    arrow([(X_TR, G[1]), (X_TR, T[3])])
    text(X_TR + 0.07, Y_LAB, "training rows", va="center", color=INK2)
    arrow([(X_PR, G[1]), (X_PR, Q[3])])
    text(X_PR + 0.07, Y_LAB, "validation rows and\nprivate inputs, no labels", va="center", color=INK2)
    # the truth goes to the scorer only, never inside the boundary
    X_TRUTH = 3.18
    arrow([(X_TRUTH, G[1]), (X_TRUTH, S[3])], lw=1.9, color=INK)
    text(X_TRUTH + 0.09, (S[3] + G[1]) / 2, "validation labels,\nexact P(y|x)", va="center")

    # side note: what stays outside the loop's decisions (the shadow sets are scored with each proposal, not offline)
    box(1.62, 2.80, 4.22, 3.12, "", ["outside the loop: gates scored offline;",
                                     "30 shadow validation sets per proposal"], ls=(0, (1.0, 1.4)))

    # (b) the accounting of the gain ----------------------------------------------------------------------------------
    text(4.50, 0.03, "(b) The accounting of the gain", size=T_TITLE, weight="bold")

    BAR0, BAR1 = 4.70, 5.00                               # the bar's x extent
    Y_TOP, Y_SN, Y_TG, Y_BOT = 0.66, 1.11, 1.56, 2.86     # loop adaptivity | selection on noise | true gain
    XC = (BAR0 + BAR1) / 2
    text(XC, Y_TOP - 0.19, "validation gain", ha="center", va="bottom", weight="bold")
    text(XC, Y_TOP - 0.06, "drop in V", ha="center", va="bottom", color=INK2)
    for y0, y1, fill, hatch in ((Y_TOP, Y_SN, FILL_ADAPT, None), (Y_SN, Y_TG, "#ffffff", "////"),
                                (Y_TG, Y_BOT, FILL_TRUE, None)):
        ax.add_patch(Rectangle((BAR0, y0), BAR1 - BAR0, y1 - y0, facecolor=fill, edgecolor=INK, lw=0.9, hatch=hatch,
                               zorder=2))
    c.rects.append((BAR0, Y_TOP, BAR1, Y_BOT))
    ax.plot([BAR0 - 0.10, BAR1 + 0.10], [Y_BOT, Y_BOT], color=INK, lw=0.9, zorder=3)  # zero
    c.segs.append(((BAR0 - 0.10, Y_BOT), (BAR1 + 0.10, Y_BOT)))

    # optimism: a bracket on the left over the top two segments
    XB = BAR0 - 0.07
    c.bracket(XB, Y_TOP, Y_TG, tick=0.04)
    text(XB - 0.05, (Y_TOP + Y_TG) / 2, "optimism", ha="center", va="bottom", rotation=90, weight="bold")

    # the segments' labels, on the right
    XL = BAR1 + 0.09
    for yc, name, note in (((Y_TOP + Y_SN) / 2, "loop adaptivity", ["the rest"]),
                           ((Y_SN + Y_TG) / 2, "selection on noise", ["rule replayed on", "shadow validation sets"]),
                           ((Y_TG + Y_BOT) / 2, "true gain", ["drop in T"])):
        y = yc - (LH_TITLE + LH * len(note)) / 2
        text(XL, y, name, weight="bold")
        for k, s in enumerate(note):
            text(XL, y + LH_TITLE + k * LH, s, color=INK2)
    return c


# the layout check -----------------------------------------------------------------------------------------------------
def extent(c: Canvas, t, r):
    """``t``'s box in inches: (x0, y0, x1, y1), y down."""
    bb = t.get_window_extent(r)
    inv = c.ax.transData.inverted()
    (x0, y1), (x1, y0) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x0, y0, x1, y1


def hits(rect, seg, steps=400) -> bool:
    (ax0, ay0), (ax1, ay1) = seg
    x0, y0, x1, y1 = rect
    return any(x0 < ax0 + (ax1 - ax0) * k / steps < x1 and y0 < ay0 + (ay1 - ay0) * k / steps < y1
               for k in range(steps + 1))


def overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def check(c: Canvas) -> list[str]:
    c.fig.canvas.draw()
    r = c.fig.canvas.get_renderer()
    items = [(t.get_text().replace("\n", " / "), extent(c, t, r), owner, on_line) for t, owner, on_line in c.texts]
    errs = []
    for s, e, owner, on_line in items:
        if e[0] < 0 or e[1] < 0 or e[2] > W or e[3] > H:
            errs.append(f"clipped: {s!r}")
        if owner is not None and (e[0] < owner[0] + 0.03 or e[2] > owner[2] - 0.03 or e[1] < owner[1] + 0.01
                                  or e[3] > owner[3] - 0.01):
            errs.append(f"outside its box: {s!r}")
        for rect in c.rects:
            if rect != owner and not (owner is not None and overlap(owner, rect) and rect[0] <= owner[0]
                                      and owner[2] <= rect[2] and rect[1] <= owner[1] and owner[3] <= rect[3]):
                if overlap(e, rect):
                    errs.append(f"touches a box: {s!r}")
        if not on_line:
            for seg in c.segs:
                if hits((e[0] - 0.01, e[1] - 0.01, e[2] + 0.01, e[3] + 0.01), seg):
                    errs.append(f"touches a line: {s!r} at {seg}")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if overlap(items[i][1], items[j][1]):
                errs.append(f"overlap: {items[i][0]!r} and {items[j][0]!r}")
    return errs


# the command line -----------------------------------------------------------------------------------------------------
def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_or_none(p: Path) -> str | None:
    return fd.sha256_file(p) if p.is_file() else None


def packages() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=SCRIPT, description=__doc__.split(LF)[0])
    ap.add_argument("--out", required=True, type=Path, help="a new folder (refused if it exists)")
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = " ".join(["uv run --project analysis/figures python", SCRIPT, "--out", fd.rel(a.out)])
    if a.out.exists():
        sys.stderr.write(f"refused: {fd.rel(a.out)} already exists; outputs are never overwritten{LF}")
        return 2
    with matplotlib.rc_context(RC):
        c = draw()
        errs = check(c)
        if errs:
            for e in errs:
                print("layout:", e)
            return 1
        files = {}
        for name, kw in (("schematic.png", {"format": "png", "dpi": DPI, "metadata": PNG_METADATA}),
                         ("schematic.svg", {"format": "svg", "metadata": SVG_METADATA})):
            buf = io.BytesIO()
            c.fig.savefig(buf, **kw)
            files[name] = buf.getvalue()
    shas = {k: _sha(v) for k, v in files.items()}
    meta = {"experiment": "m4-figures", "figure": "schematic", "run_id": a.out.resolve().name,
            "run_id_rule": "the --out folder's name", "generated_by": SCRIPT, "draws_data": False,
            "script_sha256": fd.sha256_file(HERE / "schematic.py"),
            "figdata_sha256": fd.sha256_file(HERE / "figdata.py"),
            "environment": {"pyproject_sha256": _sha_or_none(HERE / "pyproject.toml"),
                            "uv_lock_sha256": _sha_or_none(HERE / "uv.lock")},
            "outputs": shas, "matplotlib": matplotlib.__version__, "packages": packages(),
            "settings": {"size_in": [W, H], "png_dpi": DPI, "png_metadata": PNG_METADATA,
                         "svg_metadata": SVG_METADATA, "svg.fonttype": RC["svg.fonttype"],
                         "svg.hashsalt": RC["svg.hashsalt"], "backend": "Agg"},
            "layout_check": "passed: every text inside the figure and its own box, no two texts overlapping, no text "
                            "touching another box, an arrow or a bracket",
            "texts": [t.get_text() for t, _, _ in c.texts], "git": fd.git_info(), "command": command,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0}
    files["meta.json"] = (json.dumps(meta, indent=1, ensure_ascii=False) + LF).encode("utf-8")
    shas["meta.json"] = _sha(files["meta.json"])
    a.out.mkdir(parents=True, exist_ok=False)
    for name in OUTPUTS:
        (a.out / name).write_bytes(files[name])
        print(f"wrote {fd.rel(a.out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
