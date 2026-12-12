"""The headline figures' renderer (analysis/figures/: figdata.py's parsing, render.py's drawing) on synthetic inputs
only, each built by the M4 module that writes it from that module's own synthetic-test helpers:

- figure 1: ``analysis/m4_fig1.py`` on ``tests/test_m4_fig1.py``'s hand-made g3.json, k1 cells and estimands summary;
- figure 2: ``analysis/m4_decomposition.py boot`` on ``analysis/loop_replay.py``'s replay of ``tests/synthetic_logs.py``
  loops (the luna grid's and the K = 300 subset's arm labels), and ``analysis/m4_selection.py`` on
  ``tests/test_m4_selection.py``'s hand-built loops;
- figures 3 and 4: ``analysis/gate_figures.py`` (``roc``, ``figure3``, ``figure4``) on
  ``tests/test_m4_gate_tables.py``'s synthetic evaluator runs and hand-built summaries; figure 4's optional g3.json is
  that module's hand-built g3.json in ``analysis/g3_runner.py``'s form (``g3_full``), the one figure4.json is drawn
  from.

Checked: figdata.py's copies of the modules' constants (and of harness/gitstate.py's untracked-code rule, against
gitstate itself on a scratch repository); the parsed series equal the files' values; missing points (and points
without an interval) are listed; a point outside its own interval is read, not refused; inputs of another format, a
changed file and inconsistent pairs are refused. The render smoke check runs render.py through ``uv run --project
analysis/figures`` on every input above, the hand-edited ones included, and is skipped unless
``BLL_FIGURES_ENV`` names the figures environment, outside the checkout. No real record is read.

The paper mode (``--paper``, results/decisions.md 2026-12-04): figdata's paper names cover every series, gate and
decomposition part and hold no code; in the figures environment, each figure and part renders with no title, note,
run id, code or role label among the texts it draws (summary.json's ``paper.texts``), at 6.5 in and 300 dpi, no text
under 9 pt, none overlapping; each part draws only its own values; the refusals hold. The unchanged-default check
re-renders the committed default renders whose inputs are all committed (figures 1, 2, 4 and 4b) and compares their
PDF and PNG bytes and summary.json with the committed ones (committed summaries, not raw records). The schematic
(``analysis/figures/schematic.py``) renders twice to the same bytes, without the removed texts, and refuses an
existing ``--out``."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_runner
from analysis import g3_screen as gs
from analysis import gate_figures as gf
from analysis import loop_replay as LR
from analysis import m4_decomposition as M4
from analysis import m4_fig1 as F
from analysis import m4_selection as MS
from analysis import post_freeze as pf
from bottomless.seeds import REPO_ROOT
from harness import gitstate as gst

import test_m4_fig1 as T1
import test_m4_gate_tables as TG
import test_m4_selection as TS
from synthetic_logs import TILT, make_spec, simulate, write_run
from home_check import names_home

FIG_DIR = REPO_ROOT / "analysis" / "figures"
sys.path.insert(0, str(FIG_DIR))
import figdata as fd  # noqa: E402

LUNA = {"label": "luna-flex", "kind": "scripted", "params": {"script": "e2e"}}
B = 40


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _dump(p: Path, obj) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def _refused(figure: str, given, match: str) -> None:
    with pytest.raises(fd.Refused, match=match):
        fd.load(figure, given)


# the inputs, made by the modules that write them ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def fig1_dirs(tmp_path_factory):
    """m4_fig1's output folders: the full inputs, one with two points missing, one from a synthetic g3.json."""
    root = tmp_path_factory.mktemp("fig1")
    out = {}
    g3 = T1.g3_fixture()
    del g3["descriptive"]["e1"]["arms"][T1.ARMS["c2"]]["20000"]
    boot = T1.boot_fixture(rows=[r for r in T1.boot_fixture()["rows"] if r["n_val"] != 20000])
    for name, kw in (("full", {}), ("missing", {"g3": g3, "boot": boot}),
                     ("synthetic", {"g3": T1.g3_fixture(synthetic=True)})):
        d = root / name
        d.mkdir()
        paths = T1._write(d, **kw)
        assert F.main(T1._args(paths, d / "out", run_id=f"fig1-{name}")) == 0
        out[name] = d / "out"
    return out


@pytest.fixture(scope="module")
def fig2_dirs(tmp_path_factory):
    """m4_decomposition boot's folder on the replay of four luna grid loops (K = 100; two instances, n = 200 and
    2,000) and one K = 300 subset loop (n = 200), and m4_selection's folder on two arms at n = 200 and 2,000."""
    tmp = tmp_path_factory.mktemp("fig2")
    rng = np.random.default_rng(20261129)
    grid, k300 = [], []
    for i in range(2):
        for n in (200, 2000):
            s = make_spec(LUNA, experiment="m2-f1-grid", instances=[f"inst-{i}"], draws=[0], n_val=[n], K=100,
                          max_attempts=104, shadow_R=2)
            grid.append((s, *simulate(TILT, s, rng)))
    s = make_spec(LUNA, experiment="m2-k300", instances=["inst-0"], draws=[0], n_val=[200], K=300, max_attempts=304,
                  shadow_R=2)
    k300.append((s, *simulate(TILT, s, rng)))
    write_run(tmp, "grid", grid)
    write_run(tmp, "k300", k300)
    common = ["--raw-root", str(tmp / "raw"), "--committed-root", str(tmp / "committed")]
    assert LR.main(["--run-id", "grid", "--run-id", "k300", *common, "--out", str(tmp / "replay")]) == 0
    decomp = tmp / "decomp"
    assert M4.main(["boot", "--run-id", "m4-decomp-boot-test", "--replay", str(tmp / "replay"), "--B", str(B),
                    "--out", str(decomp)]) == 0
    sel_root = tmp / "sel"
    lps = []
    srng = np.random.default_rng(7)
    for K in (6, 8):  # inference.arm_of keys on the K budget: two arms
        for i in range(9):
            dts = [float(x) for x in srng.normal(0.002, 0.01, K)]
            lps.append(TS.loop([{"dT": x, "accepted": bool(x > 0 or srng.random() < 0.2)} for x in dts],
                               instance=f"test-{i % 3}", draw=i // 3 % 2 if i < 6 else 0, n=200 if i < 6 else 2000))
    write_run(sel_root, "syn", lps)
    sel = tmp / "selection"
    assert MS.main(["--run-id", "m4-selection-test", "--loops-run", "syn", "--raw-root", str(sel_root / "raw"),
                    "--committed-root", str(sel_root / "committed"), "--K", "6", "--B", str(B), "--out",
                    str(sel)]) == 0
    sens = tmp / "selection-sens"
    assert MS.main(["--run-id", "m4-selection-sens", "--loops-run", "syn", "--raw-root", str(sel_root / "raw"),
                    "--committed-root", str(sel_root / "committed"), "--K", "6", "--B", "5", "--edit-flag",
                    "would_accept", "--out", str(sens)]) == 0
    return {"decomp": decomp, "selection": sel, "selection_sens": sens, "tmp": tmp}


@pytest.fixture(scope="module")
def gate_dirs(tmp_path_factory):
    """gate_figures' roc folders (both sides), its figure3 folder and a figure4 folder, on test_m4_gate_tables'
    synthetic evaluations (its fake table loader, as there) and hand-built summaries."""
    root = tmp_path_factory.mktemp("gates")
    evals = {"scm": TG.make_eval(root, "scm", "test-eval-scm"),
             "real": TG.make_eval(root, "real", "test-eval-real", gates=pf.EXTERNAL, ns=(200, 2000), seed=12)}

    def edit_table(input_runs, raw_root, results, version, *, prereg_version, check_git):
        return evals[version["seed_namespace"]]["tab"], g3_runner.eval_settings(version["expected_settings"])

    rocs = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(g3_runner, "edit_table", edit_table)
        for side in fd.SIDES:
            rocs[side] = root / f"roc-{side}"
            assert gf.main(TG.roc_args(evals[side], side, rocs[side])) == 0
    fig3 = root / "fig3"
    assert gf.main(["figure3", "--run-id", "test-fig3", "--scm-eval", str(evals["scm"]["out"]), "--real-eval",
                    str(evals["real"]["out"]), "--scm-roc", str(rocs["scm"]), "--real-roc", str(rocs["real"]),
                    "--out", str(fig3)]) == 0
    hand = root / "hand"
    hand.mkdir()
    scm, real = TG.hand_eval(hand, "scm", TG.SCM_VALUES), TG.hand_eval(hand, "real", TG.REAL_VALUES)
    out = {"root": root, "roc": rocs, "fig3": fig3}
    for name, synthetic in (("", False), ("_synthetic", True)):  # the second from a dry run's g3.json
        (root / f"g3{name}").mkdir()
        g3 = g3_full(root / f"g3{name}" / "g3.json", {"n=200": 1.0, "n=2000": 13 / 15}, synthetic=synthetic)
        fig4 = root / f"fig4{name}"
        assert gf.main(["figure4", "--run-id", f"test-fig4{name}", "--g3", str(g3), "--scm-summary", str(scm),
                        "--real-summary", str(real), "--out", str(fig4)]) == 0
        out.update({f"fig4{name}": fig4, f"g3{name}": root / f"g3{name}"})
    return out


HOLM = {"interval": [0.38, 0.95], "interval_level": 1 - 2 * 0.05 / 3}  # a one-sided claim at Holm step 0.05 / 3


def g3_full(path: Path, per: dict, *, synthetic: bool = False) -> Path:
    """test_m4_gate_tables' hand-built g3.json in g3_runner's form: its format string, the synthetic flag and, in the
    tau row's bootstrap reading, B and the Holm fields (as inference.holm_decide writes them through g3_runner;
    values made up)."""
    TG.hand_g3(path, per)
    g = _load(path)
    (row,) = [r for r in g["primary"]["tests"] if r["name"] == "tau"]
    row["bootstrap"].update(B=20000, **HOLM, step_alpha=0.05 / 3, p_holm=0.7, rank=5, rejected=False, passed=False)
    row.update(bootstrap_only=True, mixed=None)
    g.update(format=fd.FMT_G3, synthetic=synthetic)
    path.write_text(json.dumps(g), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def edge_dirs(fig1_dirs, fig2_dirs, gate_dirs, tmp_path_factory):
    """Each figure's inputs edited by hand in their modules' forms, with a point outside its own 95% interval in each
    (a percentile interval need not hold its full-sample point) and missing points: figure 1 with no C3-random point
    at all; figure 2 with the K = 300 row's S_K null and a grid point with no interval; figure 3 with a null
    matched_dfpr and an empty ROC curve; figure 4 with one side's interval null."""
    root = tmp_path_factory.mktemp("edge")
    ins, expect = {}, {}
    # figure 1: the CSV and its summary.json edited alike (value for value, as figdata checks)
    src = fig1_dirs["full"]
    s = _load(src / "summary.json")
    rows = list(csv.reader(io.StringIO((src / "fig1_data.csv").read_text(encoding="utf-8"), newline="")))
    head, body = rows[0], [r for r in rows[1:] if r[0] != "c3-random"]
    i_pt, i_lo, i_hi = (head.index(k) for k in ("point", "ci95_lo", "ci95_hi"))
    p = float(body[0][i_pt])
    body[0][i_lo], body[0][i_hi] = repr(p + 0.1), repr(p + 0.2)
    pts = [q for q in s["points"] if q["series"] != "c3-random"]
    assert (pts[0]["series"], pts[0]["n_val"], pts[0]["point"]) == (body[0][0], int(body[0][2]), p)
    pts[0] = {**pts[0], "ci95_lo": p + 0.1, "ci95_hi": p + 0.2}
    expect["fig1"] = [{"series": "c3-random", "n_val": n} for n in fd.FIG1_EXPECTED_N]
    d1 = root / "fig1"
    d1.mkdir()
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([head, *body])
    (d1 / "fig1_data.csv").write_text(buf.getvalue(), encoding="utf-8", newline="")
    _dump(d1 / "summary.json", {**s, "points": pts, "missing": expect["fig1"]})
    ins["fig1"] = [d1]
    # figure 2: the decomposition and the selection summary
    dec = _load(fig2_dirs["decomp"] / "summary.json")
    e = _row(dec["rows"], arm=fd.LUNA_ARM, n_val=200, K=30, subset="all")["S_K_SU"]
    e["ci95"] = [e["point"] + 0.1, e["point"] + 0.2]
    _row(dec["rows"], arm=fd.LUNA_ARM, n_val=2000, K=100, subset="all")["A_K_SU"]["ci95"] = None
    _row(dec["rows"], arm=fd.LUNA_K300_ARM, n_val=200, K=300, subset="all")["S_K_SU"].update(point=None, ci95=None)
    sel = _load(fig2_dirs["selection"] / "summary.json")
    q = next(r["selection"]["SQ"] for r in sel["rows"] if r["subset"] == "all" and r["selection"]["SQ"]["point"]
             is not None)
    q["ci95"] = [q["point"] - 0.3, q["point"] - 0.2]
    expect["fig2"] = [{"n_val": 200, "K": 300, "quantity": "S_K_SU", "loop_set": "k300", "what": "point"},
                      # the K = 300 subset's single loop: no interval in the module's own output
                      {"n_val": 200, "K": 300, "quantity": "A_K_SU", "loop_set": "k300", "what": "interval"},
                      {"n_val": 2000, "K": 100, "quantity": "A_K_SU", "loop_set": "grid", "what": "interval"},
                      *({"n_val": 20000, "K": K, "quantity": qq, "loop_set": "grid", "what": "point"}
                        for K in fd.LUNA_KS for qq in fd.DECOMP_QUANTITIES)]
    ins["fig2"] = [_dump(root / "fig2-decomp" / "summary.json", dec), _dump(root / "fig2-sel" / "summary.json", sel)]
    # figure 3 (figure3.json alone: an emptied curve no longer matches its roc.json)
    f3 = _load(gate_dirs["fig3"] / "figure3.json")
    lo, hi = f3["dfpr_range"]
    eps = 0.02 * (hi - lo)
    dots = [x for x in f3["dots"] if x["matched_dfpr"] is not None and None not in (x["matched_dfpr_ci"] or [None])]
    a, b = dots[2], dots[3]
    a["matched_dfpr_ci"] = [a["matched_dfpr"] + eps, a["matched_dfpr"] + 2 * eps]
    b["matched_dfpr"] = None
    f3["panels"][0]["curves"][3].update(drawn=[], auc=None)
    expect["fig3"] = [{"side": b["side"], "stratum": b["stratum"], "gate": b["gate"], "what": "matched_dfpr"},
                      {"side": "scm", "stratum": "n=200", "gate": fd.FIGURE_GATES[3], "what": "ROC curve"}]
    ins["fig3"] = [_dump(root / "fig3" / "figure3.json", f3)]
    # figure 4
    f4 = _load(gate_dirs["fig4"] / "figure4.json")
    p4 = f4["strata"]["n=200"]["points"][0]
    p4["scm"]["ci95"] = [p4["scm"]["point"] - 0.2, p4["scm"]["point"] - 0.1]
    p4["real"]["ci95"] = [p4["real"]["point"] + 0.1, p4["real"]["point"] + 0.2]
    f4["strata"]["n=2000"]["points"][1]["real"]["ci95"] = None
    expect["fig4"] = []
    ins["fig4"] = [_dump(root / "fig4" / "figure4.json", f4)]
    return {"in": ins, "missing": expect}


# figdata's copies of the modules' constants ---------------------------------------------------------------------------
def test_the_constants_are_the_modules(fig2_dirs, gate_dirs):
    assert fd.FMT_FIG1 == F.FORMAT and fd.FIG1_CSV_FIELDS == F.CSV_FIELDS and fd.FIG1_CAPTION == F.CAPTION
    assert fd.FIG1_SERIES == tuple(s[0] for s in F.SERIES) and fd.FIG1_EXPECTED_N == F.EXPECTED_N
    assert fd.FIG1_NOTE == F.note_text({"missing": []})
    missing = [{"series": "c2", "n_val": 20000}, {"series": "c1-acc", "n_val": 200}]
    assert fd.fig1_note(missing) == F.note_text({"missing": missing})
    assert fd.FMT_DECOMP == M4.FORMAT_BOOT and fd.FMT_SELECTION == MS.FORMAT
    assert set(fd.LUNA_KS) | {fd.K300} == set(M4.READ_KS) and fd.PRIMARY_CANDIDATES == LR.CANDIDATE_SETS[0]
    for label, cfg in ((fd.LUNA_ARM, "m2-f1-grid"), (fd.LUNA_K300_ARM, "m2-k300")):
        c = _load(REPO_ROOT / "harness" / "configs" / f"{cfg}.json")
        assert label == M4.arm_label({"arm": c["arms"][0], "experiment": c["groups"][0]["experiment"], "K": c["K"],
                                      "proposer_label": c["proposer"]["label"]})
    assert fd.FIGURE_GATES == gf.FIGURE_GATES and fd.SAMPLED_GATES == gf.SAMPLED_GATES
    assert fd.EVERY_EDIT_GATES == tuple(pf.EVERY_EDIT) == tuple(pf.TAU_GATES) == fd.TAU_GATES
    assert fd.REFERENCE_GATE == pf.REFERENCE and fd.TWO_STRATA == tuple(pf.TWO_STRATA)
    assert fd.FIG3_PANELS == tuple([("scm", s) for s in gf.SCM_PANELS] + [("real", s) for s in gf.REAL_PANELS])
    assert fd.LABEL_SOURCE == gf.LABEL_SOURCE  # render.py's figure-3 label sources
    assert (fd.GIT_CODE_DIRS, fd.GIT_CODE_FILES, fd.GIT_IMPORTABLE) == (gst.CODE_DIRS, gst.CODE_FILES, gst.IMPORTABLE)
    # the format strings the gate steps write (literals inside gate_figures' commands)
    assert _load(gate_dirs["fig3"] / "figure3.json")["format"] == fd.FMT_FIG3
    assert _load(gate_dirs["fig4"] / "figure4.json")["format"] == fd.FMT_FIG4
    assert fd.FMT_G3 == g3_runner.RESULTS_FORMAT  # the g3.json figure 4 may also read
    assert _load(gate_dirs["roc"]["scm"] / "roc.json")["format"] == fd.FMT_ROC
    assert _load(fig2_dirs["decomp"] / "summary.json")["format"] == fd.FMT_DECOMP


# figure 1 -------------------------------------------------------------------------------------------------------------
def _csv_rows(folder: Path) -> list[dict]:
    with open(folder / "fig1_data.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_fig1_series_are_the_csv(fig1_dirs):
    out = fig1_dirs["full"]
    got = fd.load("fig1", [out])
    d = got["data"]
    assert [i["role"] for i in got["inputs"]] == ["fig1_csv", "fig1_summary"]
    assert got["inputs"][0]["sha256"] == _sha(out / "fig1_data.csv") and got["inputs"][1]["format"] == F.FORMAT
    rows = {(r["series"], int(r["n_val"])): r for r in _csv_rows(out)}
    assert [s["id"] for s in d["series"]] == list(fd.FIG1_SERIES)
    labels = {sid: label for sid, label, _ in F.SERIES}
    n = 0
    for s in d["series"]:
        assert s["label"] == labels[s["id"]]
        assert [p["n_val"] for p in s["points"]] == list(T1.NS)
        for p in s["points"]:
            r = rows[(s["id"], p["n_val"])]
            assert p["point"] == float(r["point"]) and p["ci95_lo"] == float(r["ci95_lo"])
            assert p["ci95_hi"] == float(r["ci95_hi"]) and p["source"] == r["source"]
            n += 1
    assert n == len(rows) == 15
    # the g3 points are g3.json's values, exactly
    luna = next(s for s in d["series"] if s["id"] == "luna")["points"][1]
    ev = T1.g3_fixture()["descriptive"]["e1"]["arms"][T1.ARMS["luna"]]["2000"]
    assert [luna["point"], luna["ci95_lo"], luna["ci95_hi"]] == [ev["point"], *ev["ci95"]]
    assert d["missing"] == [] and d["synthetic"] is False and d["caption"] == F.CAPTION
    assert d["note"] == F.note_text({"missing": []}) and d["role"] == "descriptive"
    # the two files given one by one read the same
    assert fd.load("fig1", [out / "fig1_data.csv", out / "summary.json"])["data"] == d


def test_fig1_missing_points_and_the_synthetic_flag(fig1_dirs):
    d = fd.load("fig1", [fig1_dirs["missing"]])["data"]
    assert d["missing"] == [{"series": "c2", "n_val": 20000}, {"series": "c3-random", "n_val": 20000}]
    assert "c2 at n = 20,000; c3-random at n = 20,000." in d["note"]
    c2 = next(s for s in d["series"] if s["id"] == "c2")
    assert [p["n_val"] for p in c2["points"]] == [200, 2000]
    assert fd.load("fig1", [fig1_dirs["synthetic"]])["data"]["synthetic"] is True


def test_fig1_refusals(fig1_dirs, tmp_path):
    out = fig1_dirs["full"]
    csv_text = (out / "fig1_data.csv").read_text(encoding="utf-8")
    summary = _load(out / "summary.json")

    def case(name: str, text: str | None = None, s: dict | None = None) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "fig1_data.csv").write_text(csv_text if text is None else text, encoding="utf-8", newline="")
        _dump(d / "summary.json", summary if s is None else s)
        return d

    rows = list(csv.reader(io.StringIO(csv_text, newline="")))

    def text(rs) -> str:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rs)
        return buf.getvalue()

    assert text(rows) == csv_text  # the module's own CSV form
    _refused("fig1", [case("header", text([[c.replace("ci95_lo", "lo") for c in rows[0]], *rows[1:]]))], "header")
    changed = copy.deepcopy(rows)
    changed[1][4] = repr(float(changed[1][4]) + 1e-9)
    _refused("fig1", [case("point", text(changed))], "not its summary.json's")
    _refused("fig1", [case("dropped", text(rows[:-1]))], "not its summary.json's")
    _refused("fig1", [case("twice", text([*rows, rows[1]]))], "second row")
    unknown = copy.deepcopy(rows)
    unknown[1][0] = "sol"
    _refused("fig1", [case("unknown", text(unknown))], "not one of figure 1's")
    nan = copy.deepcopy(rows)
    nan[2][5] = "nan"
    _refused("fig1", [case("nan", text(nan))], "finite")
    _refused("fig1", [case("format", s={**summary, "format": "bottomless-m4-fig1-v0"})], "format string")
    _refused("fig1", [case("caption", s={**summary, "caption": "another"})], "caption")
    _refused("fig1", [case("missing", s={**summary, "missing": [{"series": "c2", "n_val": 200}]})], "missing points")
    _refused("fig1", [case("synthetic", s={**summary, "g3_synthetic": None})], "g3_synthetic")
    relabel = copy.deepcopy(summary)
    relabel["series"][1]["label"] = "another"
    _refused("fig1", [case("label", s=relabel)], "not its series' label")
    _refused("fig1", [case("series", s={**summary, "series": summary["series"][:4]})], "series are not")
    _refused("fig1", [out / "fig1_data.csv"], "no m4_fig1 summary.json")
    _refused("fig1", [out / "summary.json"], "no fig1_data.csv")
    _refused("fig1", [out, fig1_dirs["missing"]], "two")
    _refused("fig1", [out, out / "summary.json"], "named twice")
    _refused("fig1", [tmp_path / "nowhere"], "does not exist")
    empty = tmp_path / "empty"
    empty.mkdir()
    _refused("fig1", [empty], "holds none of fig1's files")


# figure 2 -------------------------------------------------------------------------------------------------------------
def _row(rows, **kw) -> dict:
    (r,) = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return r


def test_fig2_points_are_the_decomposition_rows(fig2_dirs):
    s = _load(fig2_dirs["decomp"] / "summary.json")
    got = fd.load("fig2", [fig2_dirs["decomp"]])
    d = got["data"]
    assert [i["role"] for i in got["inputs"]] == ["decomposition"] and d["selection"] is None
    assert [p["n_val"] for p in d["panels"]] == [200, 2000, 20000]
    for p in d["panels"]:
        for q in p["points"]:
            r = _row(s["rows"], arm=q["arm"], n_val=p["n_val"], K=q["K"], subset="all")
            e = r[q["quantity"]]
            assert (q["point"], q["ci95_lo"], q["ci95_hi"]) == (e["point"], *(e["ci95"] or [None, None]))
            assert q["loops"] == r["loops"]
    grid = [(p["n_val"], q["K"], q["quantity"]) for p in d["panels"] for q in p["points"] if q["loop_set"] == "grid"]
    assert grid == [(n, K, qq) for n in (200, 2000) for K in (10, 30, 100) for qq in fd.DECOMP_QUANTITIES]
    k300 = [(p["n_val"], q["K"], q["arm"]) for p in d["panels"] for q in p["points"] if q["loop_set"] == "k300"]
    assert k300 == [(200, 300, fd.LUNA_K300_ARM)] * 2  # S and A; the K = 300 subset's nested reads are not drawn
    assert d["k300_present"] == [200]
    # missing: the grid at n = 20,000 (no K = 300 point is missing: "where present")
    assert [m for m in d["missing"] if m["what"] == "point"] == [
        {"n_val": 20000, "K": K, "quantity": q, "loop_set": "grid", "what": "point"}
        for K in (10, 30, 100) for q in fd.DECOMP_QUANTITIES]
    # and every drawn point whose row has no interval (the K = 300 subset's single loop's A_K among them)
    nobar = sorted((p["n_val"], q["K"], q["quantity"], q["loop_set"]) for p in d["panels"] for q in p["points"]
                   if None in (_row(s["rows"], arm=q["arm"], n_val=p["n_val"], K=q["K"], subset="all")[q["quantity"]][
                       "ci95"] or [None]))
    assert sorted((m["n_val"], m["K"], m["quantity"], m["loop_set"]) for m in d["missing"]
                  if m["what"] == "interval") == nobar
    assert (200, 300, "A_K_SU", "k300") in nobar and all(ls == "k300" for *_, ls in nobar)
    assert d["role"] == "exploratory" and d["label"].startswith("exploratory") and d["B"] == B
    assert d["candidates"] == "valid" and d["settings_pooled"] == []


def test_fig2_selection_panel(fig2_dirs):
    s = _load(fig2_dirs["selection"] / "summary.json")
    d = fd.load("fig2", [fig2_dirs["decomp"], fig2_dirs["selection"]])["data"]
    sel = d["selection"]
    want = sorted(((r["namespace"], r["arm"], r["n_val"]) for r in s["rows"] if r["subset"] == "all"))
    assert [(r["namespace"], r["arm"], r["n_val"]) for r in sel["rows"]] == want and len(want) == 4
    assert len({r["arm"] for r in sel["rows"]}) == 2
    for r in sel["rows"]:
        e = _row(s["rows"], namespace=r["namespace"], arm=r["arm"], n_val=r["n_val"], subset="all")["selection"]["SQ"]
        assert (r["SQ"]["point"], r["SQ"]["ci95_lo"], r["SQ"]["ci95_hi"]) == (e["point"], *e["ci95"])
    assert sel["statistic"] == MS.STATISTIC and sel["statistic_status"] == MS.STATISTIC_STATUS
    assert sel["K"] == 6 and sel["B"] == B and sel["exploratory"] is False
    # an undefined SQ is listed, never drawn as a value
    s2 = copy.deepcopy(s)
    r0 = next(r for r in s2["rows"] if r["subset"] == "all")
    r0["selection"]["SQ"].update(point=None, ci95=[None, None])
    sel2 = fd.selection_data(s2)
    assert sel2["undefined"] == [{"namespace": r0["namespace"], "arm": r0["arm"], "n_val": r0["n_val"]}]


def test_fig2_refusals(fig2_dirs, tmp_path):
    s = _load(fig2_dirs["decomp"] / "summary.json")
    sel = _load(fig2_dirs["selection"] / "summary.json")

    def put(name: str, obj) -> Path:
        return _dump(tmp_path / name / "summary.json", obj)

    _refused("fig2", [put("cands", {**s, "candidates": "all_scored"})], "candidate set")
    _refused("fig2", [put("noluna", {**s, "rows": [r for r in s["rows"] if r["arm"] != fd.LUNA_ARM]})],
             "no row of the luna grid")
    two = copy.deepcopy(s)
    two["rows"].append(copy.deepcopy(_row(s["rows"], arm=fd.LUNA_ARM, n_val=200, K=30, subset="all")))
    _refused("fig2", [put("two", two)], "two rows")
    _refused("fig2", [put("fmt", {**s, "format": "bottomless-m4-decomposition-v2"})], "format string")
    _refused("fig2", [fig2_dirs["selection"]], "no m4_decomposition boot summary")
    _refused("fig2", [fig2_dirs["decomp"], put("d2", s)], "two m4_decomposition")
    _refused("fig2", [fig2_dirs["decomp"], fig2_dirs["selection_sens"]], "sensitivity reading")
    bad = copy.deepcopy(sel)
    next(r for r in bad["rows"] if r["subset"] == "all")["selection"]["SQ"]["ci95"] = [1.0, 0.0]
    _refused("fig2", [fig2_dirs["decomp"], put("order", bad)], "wrong order")
    # a figure-1 summary is not one figure 2 reads
    _refused("fig2", [fig2_dirs["decomp"], put("fig1", {"format": fd.FMT_FIG1})], "format string")


# figures 3 and 4 ------------------------------------------------------------------------------------------------------
def test_fig3_from_figure3_json_and_roc_json(gate_dirs):
    fig = _load(gate_dirs["fig3"] / "figure3.json")
    d = fd.load("fig3", [gate_dirs["fig3"]])["data"]
    assert [(p["side"], p["stratum"]) for p in d["panels"]] == list(fd.FIG3_PANELS)
    for p, pin in zip(d["panels"], fig["panels"]):
        assert p["title"] == pin["title"]
        for c, cin in zip(p["curves"], pin["curves"]):
            assert c["gate"] == cin["gate"] and c["auc"] == cin["auc"] and c["label"] == cin["label"]
            assert [list(v) for v in c["xy"]] == cin["drawn"] and c["source"].startswith("figure3.json")
    assert len(d["dots"]) == 5 * 11
    for x in d["dots"]:
        (want,) = [y for y in fig["dots"] if (y["side"], y["stratum"], y["gate"]) == (x["side"], x["stratum"],
                                                                                       x["gate"])]
        assert (x["matched_dfpr"], x["ci95_lo"], x["ci95_hi"]) == (want["matched_dfpr"], *want["matched_dfpr_ci"])
        assert x["label"] == want["label"] and x["edit_set"] == want["edit_set"]
    assert d["exploratory_gates"] == {"scm": {}, "real": {g: "exploratory; outside BH" for g in fd.SAMPLED_GATES}}
    assert d["missing"] == [] and d["dfpr_range"] == fig["dfpr_range"]
    # with both roc.json files, every vertex: the roc step's own lists
    d2 = fd.load("fig3", [gate_dirs["fig3"], gate_dirs["roc"]["scm"], gate_dirs["roc"]["real"]])["data"]
    assert d2["vertex_source"] == {"scm": "roc.json (every vertex)", "real": "roc.json (every vertex)"}
    for side in fd.SIDES:
        roc = {(c["stratum"], c["gate"]): c for c in _load(gate_dirs["roc"][side] / "roc.json")["curves"]}
        for p in (p for p in d2["panels"] if p["side"] == side):
            for c in p["curves"]:
                rc = roc[(p["stratum"], c["gate"])]
                assert [a for a, _ in c["xy"]] == rc["fpr"] and [b for _, b in c["xy"]] == rc["tpr"]
                assert len(c["xy"]) >= len(next(x for x in fig["panels"] if (x["side"], x["stratum"]) == (
                    side, p["stratum"]))["curves"][fd.FIGURE_GATES.index(c["gate"])]["drawn"])
    one = fd.load("fig3", [gate_dirs["fig3"], gate_dirs["roc"]["real"]])["data"]
    assert one["vertex_source"]["scm"].startswith("figure3.json") and one["vertex_source"]["real"].startswith("roc")


def test_fig3_refusals(gate_dirs, tmp_path):
    fig = _load(gate_dirs["fig3"] / "figure3.json")

    def put(name: str, obj, fname: str = "figure3.json") -> Path:
        return _dump(tmp_path / name / fname, obj)

    roc = _load(gate_dirs["roc"]["real"] / "roc.json")
    roc["curves"][0]["fpr"] = list(roc["curves"][0]["fpr"])  # same values, other bytes (compact -> spaced)
    _refused("fig3", [gate_dirs["fig3"], put("roc", roc, "roc.json")], "sha256 differs")
    _refused("fig3", [gate_dirs["fig3"], gate_dirs["roc"]["scm"], gate_dirs["roc"]["scm"] / "roc.json"],
             "named twice")
    twin = tmp_path / "twin"
    shutil.copytree(gate_dirs["roc"]["scm"], twin)
    _refused("fig3", [gate_dirs["fig3"], gate_dirs["roc"]["scm"], twin], "two roc.json inputs of one side")
    _refused("fig3", [put("gates", {**fig, "gates": fig["gates"][:-1]})], "eleven")
    _refused("fig3", [put("ci", {**fig, "ci": {"scm": 0.95, "real": 0.9}})], "interval levels")
    _refused("fig3", [put("dots", {**fig, "dots": fig["dots"][:-1]})], "one dot per panel")
    _refused("fig3", [put("panels", {**fig, "panels": fig["panels"][:4]})], "panels are not")
    bad = copy.deepcopy(fig)
    bad["panels"][0]["curves"][1]["drawn"][1] = [1.5, 0.2]
    _refused("fig3", [put("vertex", bad)], "outside the unit square")
    _refused("fig3", [_dump(tmp_path / "f4" / "figure4.json", _load(gate_dirs["fig4"] / "figure4.json"))],
             "format string")
    _refused("fig3", [gate_dirs["roc"]["scm"]], "no figure3.json")


def test_fig4_points_are_figure4_json(gate_dirs, tmp_path):
    fig = _load(gate_dirs["fig4"] / "figure4.json")
    d = fd.load("fig4", [gate_dirs["fig4"]])["data"]
    assert d["gates"] == list(pf.TAU_GATES) and d["tau_mean"] == fig["tau_mean"]
    assert d["tau_ci95"] == fig["tau_ci95"] and d["B"] == fig["B"]
    for st in fd.TWO_STRATA:
        assert d["strata"][st]["tau_b"] == fig["strata"][st]["tau_b"]
        for p, q in zip(d["strata"][st]["points"], fig["strata"][st]["points"]):
            assert p["gate"] == q["gate"] and (p["rank_scm"], p["rank_real"]) == (q["rank_scm"], q["rank_real"])
            for side in fd.SIDES:
                assert (p[side]["point"], p[side]["ci95_lo"], p[side]["ci95_hi"]) == (q[side]["point"],
                                                                                        *q[side]["ci95"])
    assert d["strata"]["n=2000"]["points"][0]["scm"]["point"] == 0.06  # the hand-built summary's value

    def put(name: str, obj) -> Path:
        return _dump(tmp_path / name / "figure4.json", obj)

    _refused("fig4", [put("gates", {**fig, "gates": fig["gates"][::-1]})], "six")
    _refused("fig4", [put("strata", {**fig, "strata": {"n=200": fig["strata"]["n=200"]}})], "strata")
    bad = copy.deepcopy(fig)
    bad["strata"]["n=200"]["points"][2]["real"]["point"] = None
    _refused("fig4", [put("point", bad)], "not a finite number")
    _refused("fig4", [put("fmt", {**fig, "format": "bottomless-gate-figure3-v1"})], "format string")
    _refused("fig4", [gate_dirs["fig4"], put("again", fig)], "two figure4.json")
    assert d["holm"] is None  # no g3.json given


def test_fig4_reads_tau_holm_from_g3_json(gate_dirs):
    """With the g3.json figure4.json was drawn from (a folder or the file, in either order), figure 4's data also holds
    τ's Holm-level interval, the tau row's bootstrap interval at its interval_level, quoted; the rest is as without
    it."""
    g3p = gate_dirs["g3"] / "g3.json"
    base = fd.load("fig4", [gate_dirs["fig4"]])
    assert [i["role"] for i in base["inputs"]] == ["figure4"] and base["data"]["holm"] is None
    got = fd.load("fig4", [gate_dirs["fig4"], gate_dirs["g3"]])
    assert [i["role"] for i in got["inputs"]] == ["figure4", "g3"]
    assert got["inputs"][1] == {"role": "g3", "path": fd.rel(g3p), "sha256": _sha(g3p), "format": fd.FMT_G3}
    assert _load(gate_dirs["fig4"] / "figure4.json")["g3"]["sha256"] == _sha(g3p)  # gate_figures' record of it
    row = next(r for r in _load(g3p)["primary"]["tests"] if r["name"] == "tau")
    assert got["data"]["holm"] == {"interval": row["bootstrap"]["interval"], "level": row["bootstrap"]["interval_level"],
                                   "status": row["status"], "run_id": "g3-test", "synthetic": False,
                                   "source": fd.HOLM_SOURCE}
    assert got["data"]["holm"]["interval"] == HOLM["interval"] and got["data"]["holm"]["level"] == HOLM["interval_level"]
    assert {k: v for k, v in got["data"].items() if k != "holm"} == {k: v for k, v in base["data"].items() if k != "holm"}
    assert fd.load("fig4", [g3p, gate_dirs["fig4"] / "figure4.json"])["data"] == got["data"]
    # a dry run's g3.json: read, its synthetic flag carried (summary.md marks it SYNTHETIC)
    syn = fd.load("fig4", [gate_dirs["fig4_synthetic"], gate_dirs["g3_synthetic"]])["data"]["holm"]
    assert syn == {**got["data"]["holm"], "synthetic": True}


def test_fig4_g3_json_refusals(gate_dirs, tmp_path):
    fig = _load(gate_dirs["fig4"] / "figure4.json")
    g3 = _load(gate_dirs["g3"] / "g3.json")

    def case(name: str, edit=None, f: dict | None = None) -> list[Path]:
        """figure4.json and an edited g3.json, figure4.json's g3 record naming the edited file's sha256 (so that the
        value checks, not the sha256 check, are what refuses)."""
        g = copy.deepcopy(g3)
        if edit is not None:
            edit(g, next(r for r in g["primary"]["tests"] if r.get("name") == "tau"))
        gp = _dump(tmp_path / name / "g3" / "g3.json", g)
        f = copy.deepcopy(fig if f is None else f)
        if isinstance(f.get("g3"), dict):
            f["g3"]["sha256"] = _sha(gp)
        return [_dump(tmp_path / name / "fig4" / "figure4.json", f), gp]

    # the same values in other bytes: not the g3.json figure4.json was drawn from
    respaced = tmp_path / "respaced" / "g3.json"
    respaced.parent.mkdir()
    respaced.write_text(json.dumps(g3, indent=1), encoding="utf-8")
    _refused("fig4", [gate_dirs["fig4"], respaced], "sha256 differs")
    assert fd.load("fig4", case("pinned"))["data"]["holm"]["interval"] == HOLM["interval"]  # the helper itself
    _refused("fig4", case("norecord", f={k: v for k, v in fig.items() if k != "g3"}), "records no g3.json sha256")

    def setb(**kw):
        return lambda g, r: r["bootstrap"].update(**kw)

    _refused("fig4", case("point", setb(point=fig["tau_mean"] + 1e-9)), "tau_mean")
    _refused("fig4", case("ci95", setb(ci95=[fig["tau_ci95"][0], fig["tau_ci95"][1] + 0.01])), "tau_ci95")
    _refused("fig4", case("bootB", setb(B=2000)), "bootstrap B is not figure4.json's B")
    _refused("fig4", case("extraB", lambda g, r: r["extra"].update(B=2000)), "extra B is not figure4.json's B")
    _refused("fig4", case("per", lambda g, r: r["extra"]["per_stratum"].update({"n=2000": 0.5})), "n=2000 tau-b")
    _refused("fig4", case("nointerval", lambda g, r: r["bootstrap"].pop("interval")), "interval has not two ends")
    _refused("fig4", case("halfinterval", setb(interval=[0.3, None])), "interval has not two ends")
    _refused("fig4", case("order", setb(interval=[0.9, 0.3])), "wrong order")
    _refused("fig4", case("level", setb(interval_level=1.5)), "between 0 and 1")
    _refused("fig4", case("nolevel", lambda g, r: r["bootstrap"].pop("interval_level")), "interval_level is not a")
    _refused("fig4", case("synthetic", lambda g, r: g.pop("synthetic")), "synthetic")
    _refused("fig4", case("notau", lambda g, r: g["primary"].update(
        tests=[x for x in g["primary"]["tests"] if x.get("name") != "tau"])), "no single primary test row 'tau'")
    _refused("fig4", case("twotau", lambda g, r: g["primary"]["tests"].append(copy.deepcopy(r))),
             "no single primary test row 'tau'")
    # B is compared only where both files carry one
    assert fd.load("fig4", case("noB", lambda g, r: (r["bootstrap"].pop("B"), r["extra"].pop("B"))))["data"]["holm"]
    # an interval that does not hold the point is quoted as it is, never refused
    assert fd.load("fig4", case("away", setb(interval=[0.1, 0.2])))["data"]["holm"]["interval"] == [0.1, 0.2]
    # the inputs as a whole
    _refused("fig4", [gate_dirs["fig4"], gate_dirs["g3"], _dump(tmp_path / "g3b" / "g3.json", g3)], "two g3.json")
    _refused("fig4", [gate_dirs["g3"]], "no figure4.json")
    _refused("fig4", [gate_dirs["fig3"]], "holds none of fig4's files")
    _refused("fig3", [gate_dirs["fig3"], gate_dirs["g3"] / "g3.json"], "format string")


def test_points_outside_their_intervals_and_missing_points(edge_dirs):
    """A point outside its own interval is read as it is (never refused); a series with no point keeps its summary
    label; figure 2 lists a K = 300 row's null point and a point without an interval; figure 3 a null dot and an empty
    curve."""
    ins, want = edge_dirs["in"], edge_dirs["missing"]
    d1 = fd.load("fig1", ins["fig1"])["data"]
    c3r = next(s for s in d1["series"] if s["id"] == "c3-random")
    assert c3r["points"] == [] and c3r["label"] == next(lab for sid, lab, _ in F.SERIES if sid == "c3-random")
    assert d1["missing"] == want["fig1"] and "c3-random at n = 200; c3-random at n = 2,000" in d1["note"]
    p = d1["series"][0]["points"][0]
    assert p["point"] < p["ci95_lo"] < p["ci95_hi"]
    d2 = fd.load("fig2", ins["fig2"])["data"]
    assert d2["missing"] == want["fig2"] and d2["k300_present"] == [200]
    pts = d2["panels"][0]["points"]
    s30 = next(x for x in pts if (x["quantity"], x["K"], x["loop_set"]) == ("S_K_SU", 30, "grid"))
    assert s30["point"] < s30["ci95_lo"]
    assert [x["quantity"] for x in pts if x["loop_set"] == "k300"] == ["A_K_SU"]
    a100 = next(x for x in d2["panels"][1]["points"] if (x["quantity"], x["K"]) == ("A_K_SU", 100))
    assert a100["ci95_lo"] is None and a100["ci95_hi"] is None and a100["point"] is not None
    assert any(None not in (r["SQ"]["point"], r["SQ"]["ci95_hi"]) and r["SQ"]["point"] > r["SQ"]["ci95_hi"]
               for r in d2["selection"]["rows"])
    d3 = fd.load("fig3", ins["fig3"])["data"]
    assert d3["missing"] == want["fig3"]
    assert any(None not in (x["matched_dfpr"], x["ci95_lo"]) and x["matched_dfpr"] < x["ci95_lo"] for x in d3["dots"])
    d4 = fd.load("fig4", ins["fig4"])["data"]
    p4 = d4["strata"]["n=200"]["points"][0]
    assert p4["scm"]["point"] > p4["scm"]["ci95_hi"] and p4["real"]["point"] < p4["real"]["ci95_lo"]
    assert d4["strata"]["n=2000"]["points"][1]["real"]["ci95_lo"] is None


def test_git_info_restates_gitstate(tmp_path):
    """figdata's untracked-code rule lists what harness/gitstate.py's lists, on a scratch repository: an untracked
    file under a code folder, an untracked importable file elsewhere, an ignored .venv's .py under analysis/ and an
    ignored importable file at the root; never __pycache__ or a non-code file elsewhere."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text(".venv/\n*.pyd\n__pycache__/\n", encoding="utf-8")
    for name in ("analysis/new.py", "analysis/notes.txt", "analysis/figures/.venv/lib/site.py",
                 "analysis/__pycache__/x.cpython-312.pyc", "results/run/x.py", "docs/a.md", "shadow.pyd", "data.json"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("", encoding="utf-8")
    got = fd.untracked_code(repo)
    assert got == gst._untracked_code(repo)
    assert got == sorted(["analysis/new.py", "analysis/notes.txt", "analysis/figures/.venv/lib/site.py",
                          "results/run/x.py", "shadow.pyd"])
    # no commit yet: git_info says so, with no value guessed
    assert fd.git_info(repo) == {"commit": None, "dirty_tracked": None, "untracked_code": None,
                                 "error": "CalledProcessError"}


CODES = re.compile(r"E1|S_K|A_K|O_K|\bC[1-5]\b|\bF[0-3]\b|luna-flex|glm-low|matched_dfpr|PREREG|R31|[Ee]xploratory|"
                   r"[Dd]escriptive|SYNTHETIC|\.json|\.py\b|\bm[234]-|\btest-|g3-test|fig1-|k1-g0")


def _codes_in(text: str) -> list[str]:
    """The design codes, run ids, role labels and gate codes in a text (``CODES``, and every figure gate's code but
    "greedy", which is also a plain word)."""
    return CODES.findall(text) + [g for g in fd.FIGURE_GATES if g != "greedy" and g in text]


def test_the_paper_names_cover_every_code_and_hold_none():
    assert list(fd.PAPER_GATES) == list(fd.FIGURE_GATES) and tuple(fd.PAPER_FIG1) == fd.FIG1_SERIES
    assert set(fd.DECOMP_QUANTITIES) | {"k300"} == set(fd.PAPER_DECOMP)
    names = [*fd.PAPER_GATES.values(), *fd.PAPER_FIG1.values(), *fd.PAPER_DECOMP.values(), *fd.PAPER_ARMS.values()]
    assert not [n for n in names if _codes_in(n)] and len(set(fd.PAPER_GATES.values())) == len(fd.PAPER_GATES)
    assert len(set(fd.PAPER_ARMS.values())) == len(fd.PAPER_ARMS)
    # the arm labels are analysis/inference.py arm_of labels: <arm>/<disclosure>/K<loop K>/<proposer label>
    assert all(re.fullmatch(r"F[013](-[a-z-]+)?/D[12]/K\d+/[a-z0-9-]+", a) for a in fd.PAPER_ARMS)
    assert fd.PAPER_ARMS[fd.LUNA_ARM.replace("/m2-f1-grid/", "/D1/")] == "gpt-6-luna, full score"
    assert fd.paper_arm("F1/D1/K100/c2") == "seed-swap noise proposer"
    with pytest.raises(fd.Refused, match="no paper name") as e:
        fd.paper_arm("F9/D1/K100/secret-arm")
    assert "secret" not in str(e.value)  # a refusal names no value read from an input


def test_rel_never_writes_an_absolute_or_home_path(tmp_path):
    for p in (tmp_path / "a" / "b.json", Path.home() / "x.json", Path.home()):
        r = fd.rel(p)
        assert r.startswith("outside-repo") and not names_home(r) and not re.match(r"[A-Za-z]:", r)
    assert fd.rel(FIG_DIR / "render.py") == "analysis/figures/render.py"


def test_the_figures_project_is_its_own():
    """The figures' environment: its own pyproject and lock, pinned as approved; the root's files untouched by it."""
    import tomllib

    proj = tomllib.loads((FIG_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    assert proj["project"]["name"] == "bottomless-figures"
    assert proj["project"]["requires-python"] == ">=3.12,<3.13"
    assert proj["project"]["dependencies"] == ["matplotlib==3.11.2", "numpy==2.5.3", "packaging==26.3"]
    assert proj["tool"]["uv"] == {"package": False, "exclude-newer": "2026-11-14T00:00:00Z"}
    lock = tomllib.loads((FIG_DIR / "uv.lock").read_text(encoding="utf-8"))
    vers = {p["name"]: p["version"] for p in lock["package"]}
    assert vers["matplotlib"] == "3.11.2" and vers["numpy"] == "2.5.3" and vers["packaging"] == "26.3"
    root = {p["name"]: p["version"] for p in tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))[
        "package"]}
    assert vers["numpy"] == root["numpy"] and vers["packaging"] == root["packaging"]  # the main lock's wheels
    assert lock["options"]["exclude-newer"].startswith("2026-11-14")
    assert "matplotlib" not in root  # the main project gains no plotting dependency
    names = set((FIG_DIR / n).name for n in os.listdir(FIG_DIR))
    assert {"pyproject.toml", "uv.lock", "render.py", "figdata.py", "README.md"} <= names


# the render smoke check -----------------------------------------------------------------------------------------------
FIG_ENV = os.environ.get("BLL_FIGURES_ENV", "")  # the figures environment, outside the checkout (README)
HAS_ENV = bool(FIG_ENV) and Path(FIG_ENV).is_dir() and not Path(FIG_ENV).resolve().is_relative_to(REPO_ROOT.resolve())
LINE = re.compile(r"^(inputs: \d+ files|wrote \S+ sha256 [0-9a-f]{64})$")


def _render(figure: str, ins: list[Path], out: Path, *extra: str) -> subprocess.CompletedProcess:
    return _figures_run(["analysis/figures/render.py", figure, *extra, *[x for p in ins for x in ("--in", str(p))],
                         "--out", str(out)])


def _figures_run(args: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}  # the main env's, which uv would warn about
    env["UV_PROJECT_ENVIRONMENT"] = str(Path(FIG_ENV).resolve())  # uv resolves a relative one in analysis/figures
    cmd = ["uv", "run", "--project", "analysis/figures", "--locked", "python", *args]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600, env=env)


def _no_paths(folder: Path) -> None:
    home = str(Path.home())
    for name in ("summary.json", "summary.md", "meta.json"):
        text = (folder / name).read_text(encoding="utf-8")
        assert home not in text and home.replace("\\", "/") not in text, name
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), name
        strings = [text]
        if name.endswith(".json"):
            strings = []

            def walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        strings.append(k)
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
                elif isinstance(o, str):
                    strings.append(o)
            walk(json.loads(text))
        assert not any(rx.search(t) for rx in gs.PATH_RES for t in strings), name


def _check_render(figure: str, out: Path, p: subprocess.CompletedProcess, ppm: int = 7874) -> tuple[dict, dict]:
    """One render's fixed lines, files, fonts, dpi (``ppm``, pixels per metre: 7874 at 200 dpi), summary and meta;
    returns (summary.json, meta.json)."""
    assert p.returncode == 0, p.stderr[-3000:]
    lines = p.stdout.splitlines()
    assert lines and all(LINE.match(x) for x in lines), lines
    names = [f"{figure}.pdf", f"{figure}.png", "summary.json", "summary.md", "meta.json"]
    assert [x.split()[1].rsplit("/", 1)[-1] for x in lines[1:]] == names
    for x, name in zip(lines[1:], names):
        assert x.split()[-1] == _sha(out / name)
    pdf, png = (out / f"{figure}.pdf").read_bytes(), (out / f"{figure}.png").read_bytes()
    assert pdf.startswith(b"%PDF-") and len(pdf) > 5000
    assert b"/FontFile2" in pdf and b"/Type3" not in pdf  # TrueType (fonttype 42), never Type 3
    assert b"/CreationDate" not in pdf
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 5000
    i = png.index(b"pHYs")  # 200 dpi = 7874 pixels per metre
    assert int.from_bytes(png[i + 4:i + 8], "big") == ppm
    s, meta = _load(out / "summary.json"), _load(out / "meta.json")
    assert s["format"] == fd.FORMAT and s["figure"] == figure and s["run_id"] == meta["run_id"] == out.name
    assert meta["matplotlib"] == "3.11.2" and meta["settings"]["pdf.fonttype"] == 42
    assert meta["script_sha256"] == _sha(FIG_DIR / "render.py")
    assert meta["figdata_sha256"] == _sha(FIG_DIR / "figdata.py")
    assert meta["environment"]["uv_lock_sha256"] == _sha(FIG_DIR / "uv.lock")
    assert meta["prereg_sha256"] == _sha(REPO_ROOT / "PREREG.md") and meta["git"]["commit"]
    assert isinstance(meta["git"]["untracked_code"], bool) and isinstance(meta["git"]["dirty_tracked"], bool)
    assert meta["outputs"] == {n: _sha(out / n) for n in names[:-1]}
    assert [i["sha256"] for i in meta["inputs"]] == [i["sha256"] for i in s["inputs"]]
    assert meta["command"].startswith("uv run --project analysis/figures python analysis/figures/render.py")
    _no_paths(out)
    return s, meta


@pytest.mark.skipif(not HAS_ENV, reason="BLL_FIGURES_ENV names no figures environment outside the checkout "
                                        "(see analysis/figures/README.md)")
def test_render_smoke(fig1_dirs, fig2_dirs, gate_dirs, edge_dirs, tmp_path):
    cases = {"fig1": [fig1_dirs["missing"]], "fig2": [fig2_dirs["decomp"], fig2_dirs["selection"]],
             "fig3": [gate_dirs["fig3"], gate_dirs["roc"]["real"]], "fig4": [gate_dirs["fig4"]]}
    for figure, ins in cases.items():
        shas = []
        for k in (1, 2):  # twice: the same inputs give the same bytes
            out = tmp_path / f"{figure}-{k}"
            s, _ = _check_render(figure, out, _render(figure, ins, out))
            shas.append((_sha(out / f"{figure}.pdf"), _sha(out / f"{figure}.png")))
        assert shas[0] == shas[1], figure
        if figure == "fig2":
            assert s["exploratory"] is True and "EXPLORATORY" in (out / "summary.md").read_text(encoding="utf-8")
            assert s["statistics"]["selection_statistic"] == MS.STATISTIC and "selection_quality" in s["drawn"]
        if figure == "fig1":
            assert s["missing"] == [{"series": "c2", "n_val": 20000}, {"series": "c3-random", "n_val": 20000}]
            assert s["caption"] == F.CAPTION and s["g3_synthetic"] is False
        if figure == "fig4":  # no g3.json: no Holm-level interval anywhere
            assert "tau_holm" not in s and "tau_holm" not in s["drawn"] and "holm_source" not in s["statistics"]
            assert [i["role"] for i in s["inputs"]] == ["figure4"]
            assert "Holm" not in (out / "summary.md").read_text(encoding="utf-8")
    # once each: the other input sets, and the hand-edited ones (points outside their own intervals, missing points)
    ROC = "roc.json (every vertex)"
    once = {"fig1-synthetic": ("fig1", [fig1_dirs["synthetic"]]), "fig1-edge": ("fig1", edge_dirs["in"]["fig1"]),
            "fig2-decomp": ("fig2", [fig2_dirs["decomp"]]), "fig2-edge": ("fig2", edge_dirs["in"]["fig2"]),
            "fig3-none": ("fig3", [gate_dirs["fig3"]]),
            "fig3-both": ("fig3", [gate_dirs["fig3"], gate_dirs["roc"]["scm"], gate_dirs["roc"]["real"]]),
            "fig3-edge": ("fig3", edge_dirs["in"]["fig3"]), "fig4-edge": ("fig4", edge_dirs["in"]["fig4"]),
            "fig4-g3": ("fig4", [gate_dirs["fig4"], gate_dirs["g3"]]),
            "fig4-g3-synthetic": ("fig4", [gate_dirs["fig4_synthetic"], gate_dirs["g3_synthetic"]])}
    for name, (figure, ins) in once.items():
        out = tmp_path / name
        s, _ = _check_render(figure, out, _render(figure, ins, out))
        if name.endswith("-edge"):
            assert s["missing"] == edge_dirs["missing"][figure], name
        if name == "fig1-synthetic":
            assert s["g3_synthetic"] is True and "SYNTHETIC" in (out / "summary.md").read_text(encoding="utf-8")
        if name == "fig1-edge":
            assert [x["present"] for x in s["drawn"]["series"]] == [x != "c3-random" for x in fd.FIG1_SERIES]
        if name == "fig2-decomp":
            assert "selection_quality" not in s["drawn"] and s["selection"] is None
        if name == "fig3-none":
            assert all(v.startswith("figure3.json") for v in s["vertex_source"].values())
        if name == "fig3-both":
            assert s["vertex_source"] == {"scm": ROC, "real": ROC}
        if name == "fig4-g3":  # tau's Holm-level interval, quoted from g3.json, beside the figure as without it
            g3p = gate_dirs["g3"] / "g3.json"
            text = "Holm-level (96.7%) interval [0.380, 0.950]"
            assert s["tau_holm"] == {"interval": HOLM["interval"], "level": HOLM["interval_level"],
                                     "status": "supported (bootstrap only)", "run_id": "g3-test", "synthetic": False,
                                     "source": fd.HOLM_SOURCE, "quoted_as": text}
            assert s["drawn"]["tau_holm"] == {"interval": HOLM["interval"], "level": HOLM["interval_level"]}
            assert s["statistics"]["holm_source"] == fd.HOLM_SOURCE and "quoted" in s["statistics"]["drawn"]
            assert [(i["role"], i["format"], i["sha256"]) for i in s["inputs"]] == [
                ("figure4", fd.FMT_FIG4, _sha(gate_dirs["fig4"] / "figure4.json")), ("g3", fd.FMT_G3, _sha(g3p))]
            md = (out / "summary.md").read_text(encoding="utf-8")
            assert text in md and "SYNTHETIC" not in md
            base = _load(tmp_path / "fig4-1" / "summary.json")
            assert {k: v for k, v in s.items() if k not in ("run_id", "inputs", "statistics", "drawn", "tau_holm")} == {
                k: v for k, v in base.items() if k not in ("run_id", "inputs", "statistics", "drawn")}
            assert {k: v for k, v in s["drawn"].items() if k != "tau_holm"} == base["drawn"]
            assert _sha(out / "fig4.pdf") != _sha(tmp_path / "fig4-1" / "fig4.pdf")  # the subtitle differs
        if name == "fig4-g3-synthetic":  # a dry run's g3.json: marked in summary.md, as figure 1's is
            assert s["tau_holm"]["synthetic"] is True
            assert "**SYNTHETIC:**" in (out / "summary.md").read_text(encoding="utf-8")
    # a refusal: exit 2, nothing on stdout, nothing written; an existing output is never overwritten
    p = _render("fig4", [gate_dirs["fig3"]], tmp_path / "refused")
    assert p.returncode == 2 and p.stdout == "" and p.stderr.startswith("refused: ")
    assert not (tmp_path / "refused").exists()
    p = _render("fig4", [gate_dirs["fig4"]], tmp_path / "fig4-1")
    assert p.returncode == 2 and "never overwritten" in p.stderr
    # any other failure (here: --out is a file): one fixed line, no traceback, exit 2, nothing written
    blocker = tmp_path / "a-file"
    blocker.write_bytes(b"")
    p = _render("fig4", [gate_dirs["fig4"]], blocker)
    assert p.returncode == 2 and p.stdout == "" and p.stderr == "refused: internal error (FileExistsError)\n"
    assert blocker.read_bytes() == b""


# the paper mode -------------------------------------------------------------------------------------------------------
PAPER_PPM = 11811  # 300 dpi in pixels per metre


def _paper_selection(fig2_dirs, tmp: Path) -> Path:
    """m4_selection's test summary with its two arm labels renamed to two the paper names (the paper's main loops and
    the seed-swap noise proposer), so that --part sq can draw it."""
    s = _load(fig2_dirs["selection"] / "summary.json")
    arms = sorted({r["arm"] for r in s["rows"]})
    to = dict(zip(arms, ["F1/D1/K100/luna-flex", "F1/D1/K100/c2"]))
    for r in s["rows"]:
        r["arm"] = to[r["arm"]]
    return _dump(tmp / "sel-paper" / "summary.json", s)


def _check_paper(figure: str, out: Path, p: subprocess.CompletedProcess, part: str | None) -> tuple[dict, dict]:
    """A --paper render: the default checks at 300 dpi, then the part, the page (6.5 in wide), the smallest text, no
    layout fault, and no title, note, run id, code or role label among the texts drawn."""
    s, meta = _check_render(figure, out, p, PAPER_PPM)
    pp = s["paper"]
    assert pp["part"] == part and meta["paper"]["part"] == part and "--paper" in meta["command"]
    assert pp["page_in"][0] == 6.5 and pp["png_dpi"] == 300 and meta["settings"]["png_dpi"] == 300
    assert pp["png_px"][0] == 1950 and abs(pp["png_px"][1] - pp["page_in"][1] * 300) <= 1
    assert pp["min_text_pt"] >= 9 and pp["layout"] == {"overlaps": 0, "clipped": 0}
    texts = pp["texts"]
    assert texts and s["title"] not in texts and not any(t.startswith("Figure") for t in texts)
    assert not [t for t in texts if _codes_in(t)], [t for t in texts if _codes_in(t)]
    for note in pp["caption_notes"]:  # the default render's title, subtitle and notes are not drawn
        assert note not in texts and not any(len(t) > 40 and t in note for t in texts)
    assert all(any(lab in t for t in texts) for lab in pp["labels"].values())  # every name used is drawn
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "**Paper mode**" in md and "## Caption notes" in md
    return s, meta


@pytest.mark.skipif(not HAS_ENV, reason="BLL_FIGURES_ENV names no figures environment outside the checkout "
                                        "(see analysis/figures/README.md)")
def test_paper_renders(fig1_dirs, fig2_dirs, gate_dirs, tmp_path):
    sel = _paper_selection(fig2_dirs, tmp_path)
    roc = [gate_dirs["fig3"], gate_dirs["roc"]["scm"], gate_dirs["roc"]["real"]]
    cases = {"fig1": ("fig1", [fig1_dirs["full"]], None),
             "fig2-decomposition": ("fig2", [fig2_dirs["decomp"], sel], None),
             "fig2-sq": ("fig2", [fig2_dirs["decomp"], sel], "sq"),
             "fig3-dfpr": ("fig3", roc, "dfpr"), "fig3-full": ("fig3", roc, "full"),
             "fig4": ("fig4", [gate_dirs["fig4"], gate_dirs["g3"]], None)}
    got = {}
    for name, (figure, ins, part) in cases.items():
        out = tmp_path / name
        extra = ["--paper", *(["--part", part] if part else [])]
        s, _ = _check_paper(figure, out, _render(figure, ins, out, *extra),
                            part if part or figure != "fig2" else "decomposition")
        got[name] = s
    # the same inputs give the same bytes
    again = tmp_path / "fig3-dfpr-again"
    _check_paper("fig3", again, _render("fig3", roc, again, "--paper", "--part", "dfpr"), "dfpr")
    assert all(_sha(again / f) == _sha(tmp_path / "fig3-dfpr" / f) for f in ("fig3.pdf", "fig3.png"))
    # each part draws only its own: fig2's decomposition no selection rows (its input read all the same), its sq part
    # the selection rows alone, in the paper's order; fig3's dfpr the dots without greedy's, its full part everything
    d = got["fig2-decomposition"]
    assert "panels" in d["drawn"] and "selection_quality" not in d["drawn"] and len(d["inputs"]) == 2
    assert set(d["paper"]["labels"]) == {"S_K_SU", "A_K_SU", "k300"}
    q = got["fig2-sq"]
    assert list(q["drawn"]) == ["selection_quality"] and q["drawn"]["selection_quality"]
    assert [r["arm"] for r in q["drawn"]["selection_quality"]] == sorted(
        (r["arm"] for r in q["drawn"]["selection_quality"]), key=list(fd.PAPER_ARMS).index)
    assert "gpt-6-luna, full score, n = 200" in q["paper"]["texts"] and "selection quality" in q["paper"]["texts"]
    f = got["fig3-dfpr"]
    assert list(f["drawn"]) == ["dots"] and len(f["drawn"]["dots"]) == 5 * 10
    assert all(x["gate"] != "greedy" for x in f["drawn"]["dots"])
    assert fd.PAPER_GATES["greedy"] not in f["paper"]["texts"]
    assert {fd.PAPER_GATES[g] for g in fd.FIGURE_GATES[1:]} <= set(f["paper"]["texts"])
    full = got["fig3-full"]
    assert len(full["drawn"]["dots"]) == 5 * 11 and full["drawn"]["curves"]
    assert set(fd.PAPER_GATES.values()) <= set(full["paper"]["texts"])
    assert got["fig4"]["tau_holm"]["quoted_as"] not in " ".join(got["fig4"]["paper"]["texts"])
    assert {"optimism (SU)", "validation size n"} <= set(got["fig1"]["paper"]["texts"])
    # the refusals: exit 2, a refused line, nothing written
    sel_codes = _dump(tmp_path / "sel-codes" / "summary.json", _load(fig2_dirs["selection"] / "summary.json"))
    refusals = {"part-alone": ("fig2", [fig2_dirs["decomp"], sel], ["--part", "sq"], "with --paper only"),
                "fig1-part": ("fig1", [fig1_dirs["full"]], ["--paper", "--part", "sq"], "has no part"),
                "fig2-dfpr": ("fig2", [fig2_dirs["decomp"]], ["--paper", "--part", "dfpr"], "has no part"),
                "fig3-nopart": ("fig3", [gate_dirs["fig3"]], ["--paper"], "--part dfpr"),
                "sq-noselection": ("fig2", [fig2_dirs["decomp"]], ["--paper", "--part", "sq"], "selection-quality"),
                "sq-codes": ("fig2", [fig2_dirs["decomp"], sel_codes], ["--paper", "--part", "sq"], "no paper name"),
                "fig1-dry": ("fig1", [fig1_dirs["synthetic"]], ["--paper"], "dry run"),
                "fig4-dry": ("fig4", [gate_dirs["fig4_synthetic"], gate_dirs["g3_synthetic"]], ["--paper"], "dry run")}
    for name, (figure, ins, extra, match) in refusals.items():
        out = tmp_path / f"refused-{name}"
        p = _render(figure, ins, out, *extra)
        assert p.returncode == 2 and p.stdout == "" and p.stderr.startswith("refused: ") and match in p.stderr, name
        assert not out.exists(), name


COMMITTED_DEFAULTS = ("m4-render-fig1-20261129", "m4-render-fig2-20261129", "m4-render-fig4-20261129",
                      "m4-render-fig4b-20261129")


@pytest.mark.skipif(not HAS_ENV, reason="BLL_FIGURES_ENV names no figures environment outside the checkout "
                                        "(see analysis/figures/README.md)")
@pytest.mark.parametrize("run_id", COMMITTED_DEFAULTS)
def test_default_renders_unchanged(run_id, tmp_path):
    """A committed default render, drawn again from its committed inputs into a folder of its run id: the same PDF and
    PNG bytes as its meta.json records, and the same summary.json bytes as committed (figure 3's inputs include
    roc.json copies outside the checkout, so it is not here)."""
    folder = REPO_ROOT / "results" / "m4-figures" / run_id
    meta = _load(folder / "meta.json")
    ins = [REPO_ROOT / i["path"] for i in meta["inputs"]]
    assert all(not i["path"].startswith("outside-repo") and _sha(p) == i["sha256"] for i, p in zip(meta["inputs"], ins))
    figure = meta["figure"]
    out = tmp_path / run_id
    p = _render(figure, ins, out)
    _check_render(figure, out, p)
    assert {n: _sha(out / n) for n in (f"{figure}.pdf", f"{figure}.png")} == {
        n: meta["outputs"][n] for n in (f"{figure}.pdf", f"{figure}.png")}
    assert (out / "summary.json").read_bytes() == (folder / "summary.json").read_bytes()


@pytest.mark.skipif(not HAS_ENV, reason="BLL_FIGURES_ENV names no figures environment outside the checkout "
                                        "(see analysis/figures/README.md)")
def test_schematic(tmp_path):
    shas = []
    for k in (1, 2):
        out = tmp_path / f"schematic-{k}"
        p = _figures_run(["analysis/figures/schematic.py", "--out", str(out)])
        assert p.returncode == 0, p.stderr[-3000:]
        lines = p.stdout.splitlines()
        assert [x.split()[1].rsplit("/", 1)[-1] for x in lines] == ["schematic.png", "schematic.svg", "meta.json"]
        assert all(LINE.match(x) and x.split()[-1] == _sha(out / x.split()[1].rsplit("/", 1)[-1]) for x in lines)
        meta = _load(out / "meta.json")
        assert meta["run_id"] == out.name and meta["script_sha256"] == _sha(FIG_DIR / "schematic.py")
        assert meta["outputs"] == {n: _sha(out / n) for n in ("schematic.png", "schematic.svg")}
        assert meta["git"]["commit"] and isinstance(meta["git"]["dirty_tracked"], bool)
        assert "(b) The accounting of the gain" in meta["texts"] and "hidden SCM" in meta["texts"]
        assert not [t for t in meta["texts"] if "no data" in t or "xploratory" in t]
        png = (out / "schematic.png").read_bytes()
        i = png.index(b"pHYs")
        assert int.from_bytes(png[i + 4:i + 8], "big") == PAPER_PPM
        assert (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")) == (1950, 945)
        assert b"<dc:date>" not in (out / "schematic.svg").read_bytes()
        shas.append((_sha(out / "schematic.png"), _sha(out / "schematic.svg")))
        text = (out / "meta.json").read_text(encoding="utf-8")
        assert str(Path.home()) not in text and not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text)
    assert shas[0] == shas[1]  # the same script gives the same bytes
    before = {n: _sha(tmp_path / "schematic-1" / n) for n in ("schematic.png", "schematic.svg", "meta.json")}
    p = _figures_run(["analysis/figures/schematic.py", "--out", str(tmp_path / "schematic-1")])
    assert p.returncode == 2 and p.stdout == "" and "never overwritten" in p.stderr
    assert {n: _sha(tmp_path / "schematic-1" / n) for n in before} == before
