"""Headline figure 1 (PLAN.md:474-475; M4 reading R30): optimism in SU against the validation size n, at K = 100, for
the LLM (luna, F1 greedy), the noise proposer (C2 seed swap), HPO (C3 TPE and C3 random) and the attack (C1-acc).

    uv run python -m analysis.m4_fig1 --run-id <id> --g3 results/g3/g3-confirmatory/g3.json
        --k1 results/k1/k1-g0-20261002/summary.json --boot <m4_estimands summary.json> [--out DIR]

Descriptive (PREREG section 6.1). A hand-written SVG with no plotting dependency (matplotlib is not one of the
project's dependencies, and pyproject.toml and uv.lock stay as they are); the researcher may choose another route.

**Where each point comes from** (nothing is re-estimated here; the CSV holds exactly the input values):
- luna (``F1/D1/K100/luna-flex``), C2 (``F1/D1/K100/c2``) and C3 TPE (``F1/D1/K100/c3t``): ``g3.json``'s
  ``descriptive.e1.arms[<arm>][<n>]`` (``analysis/g3_runner.py``'s ``descriptive_readings``: ``inference.mean_boot`` of
  O_SU at K = 100 per arm and n, by loop, 2,000 replicates), point and 95% interval;
- C3 random (``F1/D1/K100/c3r``): from ``g3.json`` at every n it holds there (n = 200: its run list is m2-f1-grid and
  m2-controls only, ``H1H2_RUNS``), and at the other n (2,000 and 20,000, run m2-controls-c3r-2k-20k) from the
  estimands summary ``--boot`` (``analysis/m4_estimands.py``, format ``bottomless-m4-estimands-v1``): its row of that
  arm at K = 100, subset "all", value ``E1_SU``. The two bootstraps use different seed strings;
- C1-acc: the G0 record ``k1-g0-20261002``'s per-cell summary.json (a list of cells with ``n``, ``acc_mean`` and
  ``acc_se``), pooled over instances per n by inverse variance as ``analysis/k1_g0_summary.py:37-44`` does: mean
  Σ w m / Σ w with w = 1 / se², SE 1 / √Σ w. Its bar is the normal interval mean ± 1.96 SE (Claude's choice: the G0
  record gives an SE, not a percentile interval).

A point an input does not hold is listed as missing (summary.json, summary.md and the figure's note), never imputed.
An exploratory or sensitivity estimands summary is refused (a headline figure reads descriptive inputs). A
``g3.json`` marked synthetic (a dry run) is labelled synthetic everywhere.

**Outputs** (``--out``, default ``results/m4-figures/<run_id>``; refused if it already holds one): ``fig1.svg``,
``fig1_data.csv`` (the plotted values), ``summary.json``, ``summary.md`` and ``meta.json``, with the caption
"Comparisons across machines are confounded by machine." (docs/g3-runbook.md:1006). The console gets fixed lines only
(each file written and its sha256).

``.svg`` is not one of ``analysis/g3_screen.py``'s TEXT_SUFFIXES, so ``g3_screen.py --tree`` has no route for
fig1.svg: how the figure folder is screened (the other files with ``--file``, or ``.svg`` added to the screen in a
change of its own) is the main session's decision, and fig1.svg stays uncommitted until it is made.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from analysis import loop_summary as ls
from analysis import m4_estimands as est
from bottomless.seeds import REPO_ROOT

FORMAT = "bottomless-m4-fig1-v1"
OUT_ROOT = REPO_ROOT / "results" / "m4-figures"
READ_K = 100
Z95 = ls.Z95
CAPTION = "Comparisons across machines are confounded by machine."
G3_FORMAT = "bottomless-g3-results-v1"
OUTPUTS = ("fig1.svg", "fig1_data.csv", "summary.json", "summary.md", "meta.json")
LF = "\n"
Refused = est.Refused

# (id, legend label, arm in g3.json / the estimands summary, or None for C1), in the categorical palette's fixed order
SERIES = (("luna", "LLM: luna, F1 greedy", "F1/D1/K100/luna-flex"),
          ("c2", "Noise: C2 seed swap", "F1/D1/K100/c2"),
          ("c3-tpe", "HPO: C3 TPE", "F1/D1/K100/c3t"),
          ("c3-random", "HPO: C3 random", "F1/D1/K100/c3r"),
          ("c1-acc", "Attack: C1-acc (G0)", None))
G3_SERIES = ("luna", "c2", "c3-tpe", "c3-random")
BOOT_SERIES = ("c3-random",)  # the n g3.json does not hold
EXPECTED_N = (200, 2000, 20000)
# the reference palette's first five categorical slots (light surface), and a marker shape per series (identity is
# never colour alone)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
MARKERS = ("circle", "square", "diamond", "triangle", "triangle-down")
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
CSV_FIELDS = ("series", "label", "n_val", "K", "point", "ci95_lo", "ci95_hi", "se", "B", "interval", "source",
              "source_key", "machines")
STATISTICS = {
    "g3": "g3.json descriptive.e1.arms[arm][n]: inference.mean_boot of O_SU (optimism in SU) at K = 100, by loop, "
          "percentile 95% interval (analysis/g3_runner.py descriptive_readings)",
    "m4-estimands": "analysis/m4_estimands.py summary.json row (arm, subset 'all', K = 100): E1_SU, inference.mean_boot "
                    "by loop, percentile 95% interval",
    "k1": "k1-g0-20261002 summary.json cells pooled per n by inverse variance (analysis/k1_g0_summary.py:37-44): "
          "sum(w m) / sum(w), w = 1 / acc_se^2, SE = 1 / sqrt(sum w); interval mean +/- 1.959964 SE (normal; "
          "Claude's choice for the bar)",
}


def _read_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused(f"{est._rel(p)} is not a readable JSON file") from None


def _num(x, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise Refused(f"{what} is not a finite number")
    return float(x)


def _ci(x, what: str) -> tuple[float | None, float | None]:
    if x is None:
        return None, None
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise Refused(f"{what} is not a [lo, hi] pair")
    return tuple(None if v is None else _num(v, what) for v in x)


# the inputs -----------------------------------------------------------------------------------------------------------
def g3_points(g3: dict) -> tuple[list[dict], bool]:
    """The luna, C2, C3-TPE and C3-random points g3.json's descriptive E1 holds, and whether it is synthetic."""
    if not isinstance(g3, dict) or g3.get("format") != G3_FORMAT:
        raise Refused(f"the g3 file is not a {G3_FORMAT} record")
    e1 = (g3.get("descriptive") or {}).get("e1")
    if not isinstance(e1, dict) or e1.get("computed") is False or not isinstance(e1.get("arms"), dict):
        raise Refused("the g3 file's descriptive.e1 was not computed")
    out = []
    for sid, label, arm in SERIES:
        if sid not in G3_SERIES:
            continue
        for n_str, v in sorted((e1["arms"].get(arm) or {}).items(), key=lambda kv: int(kv[0])):
            if not isinstance(v, dict) or v.get("point") is None:
                continue
            lo, hi = _ci(v.get("ci95"), f"g3 {arm} n={n_str} ci95")
            out.append({"series": sid, "label": label, "n_val": int(n_str), "K": READ_K,
                        "point": _num(v["point"], f"g3 {arm} n={n_str}"), "ci95_lo": lo, "ci95_hi": hi, "se": None,
                        "B": v.get("B"), "interval": "percentile 95% (two-stage cluster bootstrap)", "source": "g3",
                        "source_key": f"descriptive.e1.arms[{arm}][{n_str}]", "machines": None})
    return out, bool(g3.get("synthetic"))


def boot_points(boot: dict, have: set[tuple[str, int]]) -> list[dict]:
    """C3 random at the n g3.json does not hold, from the estimands summary (one row per n, else refused)."""
    if not isinstance(boot, dict) or boot.get("format") != est.FORMAT:
        raise Refused(f"the --boot file is not a {est.FORMAT} summary")
    if boot.get("exploratory"):
        raise Refused("the --boot summary is exploratory; figure 1 reads a descriptive one")
    if boot.get("sensitivity"):
        raise Refused("the --boot summary is a sensitivity reading (loops left out); figure 1 reads a descriptive one")
    out = []
    for sid, label, arm in SERIES:
        if sid not in BOOT_SERIES:
            continue
        rows = [r for r in boot.get("rows") or [] if r.get("arm") == arm and r.get("subset") == "all"
                and r.get("K") == READ_K]
        ns = [int(r["n_val"]) for r in rows]
        if len(ns) != len(set(ns)):
            raise Refused(f"the --boot summary has several rows of {arm} at one n (namespaces?)")
        for r in sorted(rows, key=lambda r: int(r["n_val"])):
            n = int(r["n_val"])
            e = r.get("E1_SU") or {}
            if (sid, n) in have or e.get("point") is None:
                continue
            lo, hi = _ci(e.get("ci95"), f"--boot {arm} n={n} ci95")
            out.append({"series": sid, "label": label, "n_val": n, "K": READ_K,
                        "point": _num(e["point"], f"--boot {arm} n={n}"), "ci95_lo": lo, "ci95_hi": hi,
                        "se": e.get("se"), "B": e.get("B"), "interval": "percentile 95% (two-stage cluster bootstrap)",
                        "source": "m4-estimands",
                        "source_key": f"rows[arm={arm}, namespace={r.get('namespace')}, n={n}, K={READ_K}, "
                                      f"subset=all].E1_SU",
                        "machines": "+".join(r.get("machines") or []) or None})
    return out


def k1_points(cells) -> list[dict]:
    """C1-acc pooled per n by inverse variance (analysis/k1_g0_summary.py:37-44)."""
    if not isinstance(cells, list) or not cells:
        raise Refused("the k1 file is not a list of cells")
    out = []
    for c in cells:
        if not isinstance(c, dict) or not all(k in c for k in ("n", "acc_mean", "acc_se")):
            raise Refused("a k1 cell lacks n, acc_mean or acc_se")
        if _num(c["acc_se"], "a k1 cell's acc_se") <= 0:
            raise Refused("a k1 cell's acc_se is not positive")
    sid, label, _ = SERIES[-1]
    for n in sorted({int(c["n"]) for c in cells}):
        rs = [c for c in cells if int(c["n"]) == n]
        w = 1 / np.square([_num(c["acc_se"], "acc_se") for c in rs])
        pooled = float(np.dot(w, [_num(c["acc_mean"], "acc_mean") for c in rs]) / w.sum())
        pse = float(1 / np.sqrt(w.sum()))
        out.append({"series": sid, "label": label, "n_val": n, "K": None, "point": pooled,
                    "ci95_lo": pooled - Z95 * pse, "ci95_hi": pooled + Z95 * pse, "se": pse, "B": None,
                    "interval": "normal 95%: pooled mean +/- 1.96 SE", "source": "k1",
                    "source_key": f"inverse-variance pool of {len(rs)} cells at n={n}", "machines": None})
    return out


def figure_points(g3: dict, k1, boot: dict) -> dict:
    pts, synthetic = g3_points(g3)
    pts += boot_points(boot, {(p["series"], p["n_val"]) for p in pts})
    pts += k1_points(k1)
    order = {s[0]: i for i, s in enumerate(SERIES)}
    pts.sort(key=lambda p: (order[p["series"]], p["n_val"]))
    have = {(p["series"], p["n_val"]) for p in pts}
    missing = [{"series": s[0], "n_val": n} for s in SERIES for n in EXPECTED_N if (s[0], n) not in have]
    return {"points": pts, "missing": missing, "g3_synthetic": synthetic}


# the figure -----------------------------------------------------------------------------------------------------------
def nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    if hi <= lo:
        lo, hi = lo - 1.0, hi + 1.0
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if (hi - lo) / (m * mag) <= target)
    start, end = math.floor(lo / step), math.ceil(hi / step)
    return [round(i * step, 10) for i in range(start, end + 1)]


def _marker(shape: str, x: float, y: float, color: str, r: float = 4.5) -> str:
    ring = f'stroke="{SURFACE}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" {ring}/>'
    if shape == "square":
        return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{color}" {ring}/>'
    if shape == "diamond":
        d = r * 1.3
        pts = f"{x:.1f},{y - d:.1f} {x + d:.1f},{y:.1f} {x:.1f},{y + d:.1f} {x - d:.1f},{y:.1f}"
    elif shape == "triangle":
        d = r * 1.3
        pts = f"{x:.1f},{y - d:.1f} {x + d:.1f},{y + d * 0.8:.1f} {x - d:.1f},{y + d * 0.8:.1f}"
    else:
        d = r * 1.3
        pts = f"{x:.1f},{y + d:.1f} {x + d:.1f},{y - d * 0.8:.1f} {x - d:.1f},{y - d * 0.8:.1f}"
    return f'<polygon points="{pts}" fill="{color}" {ring}/>'


def _wrap(text: str, width: int) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


NOTE_WIDTH = 104  # characters per note line at 11 px (about 6 px each, inside the 760 px width)


def note_text(fig: dict) -> str:
    note = ("Points: means; bars: 95% intervals (two-stage cluster bootstrap over instances, then loops; C1-acc: "
            "inverse-variance pool over instances, mean ± 1.96 SE, G0 run k1-g0-20261002). Points are offset "
            "sideways within each n so the bars do not overlap.")
    if fig["missing"]:
        note += " Not in the inputs: " + "; ".join(f"{m['series']} at n = {m['n_val']:,}" for m in fig["missing"]) + "."
    return note


def svg(fig: dict, *, run_id: str) -> str:
    pts = fig["points"]
    note = _wrap(note_text(fig), NOTE_WIDTH)
    W, left, right, top, pw, ph = 760, 72, 214, 56, 474, 300
    H = top + ph + 62 + 15 * len(note) + 4 + 30  # the plot, the axis title, the note, the caption, the footer
    ns = sorted({p["n_val"] for p in pts}) or list(EXPECTED_N)
    lx0, lx1 = math.log10(min(ns)) - 0.3, math.log10(max(ns)) + 0.3
    vals = [v for p in pts for v in (p["point"], p["ci95_lo"], p["ci95_hi"]) if v is not None] + [0.0]
    ticks = nice_ticks(min(vals), max(vals))
    y0, y1 = ticks[0], ticks[-1]

    def X(n: float, i: int) -> float:
        return left + (math.log10(n) - lx0) / (lx1 - lx0) * pw + (i - 2) * 7.0

    def Y(v: float) -> float:
        return top + (y1 - v) / (y1 - y0) * ph

    title = "Figure 1. Optimism (E1, SU) against validation size n, K = 100" + \
        (" [SYNTHETIC g3.json]" if fig["g3_synthetic"] else "")
    L = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-labelledby="t d" font-family="system-ui, -apple-system, &quot;Segoe UI&quot;, sans-serif">',
         f'<title id="t">{escape(title)}</title>',
         f'<desc id="d">{escape("Mean optimism in standard-error units at n = 200, 2,000 and 20,000 for the LLM, the "
                                "noise proposer, two HPO controls and the C1-acc attack; the values are in "
                                "fig1_data.csv. " + CAPTION)}</desc>',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="{left}" y="28" font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>']
    for t in ticks:  # recessive hairline grid, a darker baseline at 0
        y = Y(t)
        L.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{AXIS if t == 0 else GRID}" '
                 f'stroke-width="1"/>')
        tick = f"{t:g}".replace("-", "−")
        L.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">'
                 f'{tick}</text>')
    for n in ns:
        x = X(n, 2)
        L.append(f'<text x="{x:.1f}" y="{top + ph + 18}" font-size="11" text-anchor="middle" fill="{MUTED}">'
                 f'{n:,}</text>')
    L.append(f'<text x="{left + pw / 2:.1f}" y="{top + ph + 38}" font-size="12" text-anchor="middle" '
             f'fill="{INK2}">validation size n (log scale)</text>')
    L.append(f'<text transform="translate(18,{top + ph / 2:.1f}) rotate(-90)" font-size="12" text-anchor="middle" '
             f'fill="{INK2}">optimism E1 (SU)</text>')
    for i, (sid, label, _) in enumerate(SERIES):
        sp = [p for p in pts if p["series"] == sid]
        color, shape = COLORS[i], MARKERS[i]
        L.append(f'<g aria-label="{escape(label)}">')
        if len(sp) > 1:
            path = " ".join(f"{'M' if j == 0 else 'L'}{X(p['n_val'], i):.1f},{Y(p['point']):.1f}"
                            for j, p in enumerate(sp))
            L.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                     f'stroke-linecap="round"/>')
        for p in sp:
            x = X(p["n_val"], i)
            if p["ci95_lo"] is not None and p["ci95_hi"] is not None:
                ya, yb = Y(p["ci95_lo"]), Y(p["ci95_hi"])
                L.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{ya:.1f}" y2="{yb:.1f}" stroke="{color}" '
                         f'stroke-width="1.5"/>')
                for yy in (ya, yb):
                    L.append(f'<line x1="{x - 3:.1f}" x2="{x + 3:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" '
                             f'stroke="{color}" stroke-width="1.5"/>')
            tip = f"{label}, n = {p['n_val']:,}: {p['point']:+.2f} SU" + (
                f" [{p['ci95_lo']:+.2f}, {p['ci95_hi']:+.2f}]" if p["ci95_lo"] is not None else "")
            L.append(f'<g><title>{escape(tip)}</title>{_marker(shape, x, Y(p["point"]), color)}</g>')
        L.append("</g>")
    lgx, lgy = left + pw + 24, top + 6
    for i, (sid, label, _) in enumerate(SERIES):  # the legend: a line key and the marker beside ink text
        y = lgy + i * 24
        L.append(f'<line x1="{lgx}" x2="{lgx + 22}" y1="{y}" y2="{y}" stroke="{COLORS[i]}" stroke-width="2"/>')
        L.append(_marker(MARKERS[i], lgx + 11, y, COLORS[i]))
        L.append(f'<text x="{lgx + 30}" y="{y + 4}" font-size="12" fill="{INK}">{escape(label)}</text>')
    cy = top + ph + 62
    for j, line in enumerate(note):
        L.append(f'<text x="{left}" y="{cy + j * 15}" font-size="11" fill="{INK2}">{escape(line)}</text>')
    cy += 15 * len(note) + 4
    L.append(f'<text x="{left}" y="{cy}" font-size="11" font-weight="600" fill="{INK}">{escape(CAPTION)}</text>')
    L.append(f'<text x="{W - 12}" y="{H - 10}" font-size="9" text-anchor="end" fill="{MUTED}">'
             f'{escape(run_id)} · analysis/m4_fig1.py</text>')
    L.append("</svg>")
    return LF.join(L) + LF


# outputs --------------------------------------------------------------------------------------------------------------
def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def to_csv(points: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=LF)
    w.writerow(CSV_FIELDS)
    for p in points:
        w.writerow([_cell(p.get(k)) for k in CSV_FIELDS])
    return buf.getvalue()


def render(s: dict, command: str) -> str:
    L = [f"# Figure 1: optimism against n ({s['run_id']})", "",
         "Generated by `analysis/m4_fig1.py`; do not edit by hand. **Descriptive** (PREREG section 6.1): no test.", ""]
    if s["g3_synthetic"]:
        L += ["**SYNTHETIC:** the g3.json read is a dry run's.", ""]
    L += [f"**Caption.** {s['caption']}", "", "![Figure 1](fig1.svg)", "", "## The points", "",
          "| series | n | point (SU) | 95% interval | source |", "|---|---:|---|---|---|"]
    for p in s["points"]:
        iv = "—" if p["ci95_lo"] is None else f"[{p['ci95_lo']:+.2f}, {p['ci95_hi']:+.2f}]"
        L.append(f"| {p['label']} | {p['n_val']:,} | {p['point']:+.2f} | {iv} | {p['source']}: `{p['source_key']}` |")
    L += ["", "## Missing points", ""]
    L += [f"- {m['series']} at n = {m['n_val']:,}" for m in s["missing"]] or ["- none"]
    L += ["", "## Sources", ""] + [f"- **{k}**: {v}." for k, v in s["statistics"].items()]
    L += ["", "## What this does not show", "",
          "- No test: the primary contrasts (H1, H2) are G3's; this figure only draws E1 per arm and n.",
          "- The arms' points come from different bootstraps (g3.json's seed strings, the estimands summary's and the "
          "G0 record's normal interval), so their intervals are not joint.",
          f"- {CAPTION} C1-acc is the G0 record of 2026-10-02 (k1-g0-20261002), cited, not re-run.", "",
          f"Command: `{command}`", ""]
    return LF.join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--g3", type=Path, required=True, help="the committed g3.json (G3's confirmatory run)")
    ap.add_argument("--k1", type=Path, required=True, help="the G0 record's summary.json (k1-g0-20261002)")
    ap.add_argument("--boot", type=Path, required=True, help="analysis/m4_estimands.py's summary.json")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/m4-figures/<run_id>)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = est._command(argv, "analysis.m4_fig1")
    out = a.out or OUT_ROOT / a.run_id
    try:
        there = [n for n in OUTPUTS if (out / n).exists()]
        if there:
            raise Refused(f"{est._rel(out)} already holds {there}; a run never overwrites one")
        fig = figure_points(_read_json(a.g3), _read_json(a.k1), _read_json(a.boot))
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    inputs = [{"role": k, "path": est._rel(p), "sha256": est._sha_file(p)} for k, p in
              (("g3", a.g3), ("k1", a.k1), ("boot", a.boot))]
    s = ls.committed({"format": FORMAT, "run_id": a.run_id, "role": "descriptive", "caption": CAPTION,
                      "read_K": READ_K, "g3_synthetic": fig["g3_synthetic"],
                      "series": [{"id": sid, "label": label, "arm": arm, "color": COLORS[i], "marker": MARKERS[i]}
                                 for i, (sid, label, arm) in enumerate(SERIES)],
                      "statistics": STATISTICS, "inputs": inputs, "points": fig["points"], "missing": fig["missing"]})
    out.mkdir(parents=True, exist_ok=True)
    shas = {"fig1.svg": est._write(out / "fig1.svg", svg(fig, run_id=a.run_id)),
            "fig1_data.csv": est._write(out / "fig1_data.csv", to_csv(fig["points"])),
            "summary.json": est._write(out / "summary.json", json.dumps(s, indent=1) + LF),
            "summary.md": est._write(out / "summary.md", ls.committed(render(s, command)))}
    prereg = REPO_ROOT / "PREREG.md"
    meta = {"experiment": "m4-figures", "figure": 1, "run_id": a.run_id, "generated_by": "analysis/m4_fig1.py",
            "reading": "R30 (figure 1, PLAN.md:474-475)", "role": "descriptive", "caption": CAPTION,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "git": ls.git_info(), "prereg_sha256": est._sha_file(prereg) if prereg.is_file() else None,
            "inputs": inputs, "outputs": {k: v for k, v in shas.items()},
            "plotting": "hand-written SVG (no plotting dependency)",
            "packages": {"python": platform.python_version(), "numpy": np.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}
    shas["meta.json"] = est._write(out / "meta.json", json.dumps(ls.committed(meta), indent=1) + LF)
    print(f"inputs: {len(inputs)} files")
    for name in OUTPUTS:
        print(f"wrote {est._rel(out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
