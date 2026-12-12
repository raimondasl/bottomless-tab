"""analysis/gate_figures.py (M4 readings R27, R25, R41, Gap 20's figure 3, PLAN's figure 4) on synthetic data only:
evaluator summaries built with ``gates.evaluate.evaluate`` on ``gates.evaluate.synthetic_loops`` and generated gate
result rows (as tests/test_post_freeze.py builds its evaluations), and hand-built summaries and a hand-built g3.json
for figure 4. No loop record of a real run and nothing under results/ but the committed freeze settings is read."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_runner
from analysis import gate_figures as gf
from analysis import post_freeze as pf
from gates import evaluate as gev
from gates.scores import GateSettings

FROZEN = pf.FROZEN_PREREG_SHA256
AMENDED = pf.PREREG_CHAIN[1]["sha256"]
B = 40
SAMPLED_DRAWS = (0, 1)
OCCAM_SWEEP = ("occam_B16", "occam_B64")


# synthetic evaluations ------------------------------------------------------------------------------------------------
def _rows(loops, rng, gates):
    """Result rows of external gates: the judge on every edit (scores on a 0.005 grid, so tied, and some null), the
    sampled gates on draws 0 and 1, Occam B = 16 and 64 on part of those."""
    rows = []
    for lp in loops:
        for a, tr in lp.truth.items():
            for g in gates:
                if g != pf.JUDGE and lp.draw not in SAMPLED_DRAWS:
                    continue
                if g in OCCAM_SWEEP and a % 3:
                    continue
                s = float(tr.dT) + 0.004 * rng.standard_normal()
                if g == pf.JUDGE:
                    s = None if a % 11 == 0 else round(s / 0.005) * 0.005
                cost = {"extra_fits": 0.0 if g == pf.JUDGE else 6.0, "extra_llm_calls": 1.0 if g == pf.JUDGE else 0.0,
                        "extra_usd": 0.01 if g == pf.JUDGE else 0.0,
                        "extra_cpu_seconds": None if g == pf.JUDGE else 12.0}
                rows.append({"gate": g, "loop_id": lp.ctx.loop_id, "a": int(a), "score": s,
                             "accept": s is not None and s > 0, **cost})
    return rows


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_eval(root: Path, side: str, run_id: str, *, gates=pf.EXTERNAL + OCCAM_SWEEP, ns=(200, 2000, 20000),
              seed=11, replicates=True) -> dict:
    """An evaluator run's folder as gates.evaluate.run writes it (summary.json, meta.json and, with ``replicates``,
    its export), on generated loops and result rows, under the frozen settings of its PREREG version."""
    prereg = FROZEN if side == "scm" else AMENDED
    entry = pf.PREREG_CHAIN[0] if side == "scm" else pf.PREREG_CHAIN[1]
    loops = gev.synthetic_loops(seed=seed, instances=4, loops_per_instance=3, ns=ns, proposals_per_loop=12)
    rng = np.random.default_rng(seed)
    res = root / "copies" / run_id / "results.jsonl"
    res.parent.mkdir(parents=True)
    res.write_text("".join(json.dumps(r) + "\n" for r in _rows(loops, rng, gates)), encoding="utf-8")
    tab = gev.build_table(loops, GateSettings(), gev.read_results([res]))
    s = dataclasses.replace(g3_runner.eval_settings(pf.frozen_command(entry, side)["settings"]), bootstrap=B,
                            chunk=B)
    rdir, written = root / "replicates" / run_id, None
    if replicates:
        summary, rep = gev.evaluate_replicates(tab, s)
        rep.index.update(run_id=run_id, synthetic=False, exploratory=False, input_runs=["grid"],
                         loop_namespaces=["main"] if side == "scm" else ["real-test"], prereg_version=prereg,
                         prereg_sha256=prereg)
        written = gev.write_replicates(rdir, rep)
    else:
        summary = gev.evaluate(tab, s)
    meta = {"experiment": "gates", "run_id": run_id, "generated_by": "gates/evaluate.py", "prereg_version": prereg,
            "prereg_sha256": prereg, "synthetic": False, "exploratory": False, "input_runs": ["grid"],
            "gate_results": [str(res)], "gate_results_sha256": {str(res): _sha(res)}, "settings": s.to_json(),
            "gate_settings": GateSettings().to_json(), "bootstrap_seed": gev.bootstrap_seed(s)["string"],
            "replicates": written, "unfrozen": gev.unfrozen()}
    out = root / "gates" / run_id
    gev.write(out, summary, meta)
    return {"tab": tab, "s": s, "out": out, "rdir": rdir, "results": res, "loops": loops,
            "summary": json.loads((out / "summary.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def evals(tmp_path_factory):
    root = tmp_path_factory.mktemp("gate-figures")
    return {"root": root, "scm": make_eval(root, "scm", "test-eval-scm"),
            "real": make_eval(root, "real", "test-eval-real", gates=pf.EXTERNAL, ns=(200, 2000), seed=12)}


@pytest.fixture
def fake_table(monkeypatch, evals):
    """``g3_runner.edit_table`` returns the evaluation's own table (the loop records route is the frozen loader's),
    with the settings of the version it is given; every call is recorded."""
    calls = []

    def edit_table(input_runs, raw_root, results, version, *, prereg_version, check_git):
        side = version["seed_namespace"]
        calls.append({"input_runs": list(input_runs), "results": [Path(p) for p in results],
                      "prereg_version": prereg_version, "check_git": check_git, "side": side,
                      "chain_position": version["chain_position"]})
        return evals[side]["tab"], g3_runner.eval_settings(version["expected_settings"])

    monkeypatch.setattr(g3_runner, "edit_table", edit_table)
    return calls


def roc_args(e: dict, side: str, out: Path, **kw) -> list[str]:
    args = ["roc", "--run-id", f"test-roc-{side}", "--input-run", kw.get("input_run", "grid"), "--seed-namespace",
            side, "--prereg-version", kw.get("prereg", AMENDED), "--gate-results", str(kw.get("results", e["results"])),
            "--raw-root", str(out.parent / "raw-loops"), "--eval", str(e["out"]), "--replicates-dir", str(e["rdir"]),
            "--out", str(out)]
    return args


LINE = re.compile(r"^(wrote \S+|[A-Za-z0-9_.]+ sha256: [0-9a-f]{64})$")


def check_console(capsys) -> list[str]:
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert lines and lines[0].startswith("wrote ") and all(LINE.match(x) for x in lines), lines
    assert out.err == ""
    return lines


def no_absolute_paths(folder: Path) -> None:
    home = str(Path.home())
    for p in folder.iterdir():
        text = p.read_text(encoding="utf-8")
        assert home not in text and home.replace("\\", "/") not in text, p.name
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), p.name
        if p.suffix == ".json":
            json.loads(text)


# (b) ROC points ---------------------------------------------------------------------------------------------------------
def mann_whitney(score, y) -> float:
    pos, neg = [s for s, l in zip(score, y) if l], [s for s, l in zip(score, y) if not l]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def test_roc_points_count_ties_one_half():
    # one positive tied with one negative at the top, one negative below: the tie is one straight segment
    r = gf.roc_points(np.array([1.0, 1.0, 0.0]), np.array([True, False, False]))
    assert r["fpr"] == [0.0, 0.5, 1.0] and r["tpr"] == [0.0, 1.0, 1.0] and r["n_scores"] == 2
    assert r["auc"] == pytest.approx(0.75, abs=1e-15)
    # every score tied: the diagonal, AUC one half; -inf (no score) ranks below every scored edit
    r = gf.roc_points(np.zeros(6), np.array([1, 0, 1, 0, 0, 1], bool))
    assert r["fpr"] == [0.0, 1.0] and r["tpr"] == [0.0, 1.0] and r["auc"] == 0.5
    s = np.array([0.3, -math.inf, 0.1, -math.inf, 0.2])
    y = np.array([True, True, False, False, False])
    r = gf.roc_points(s, y)
    assert r["auc"] == pytest.approx(mann_whitney(s, y), abs=1e-15) and r["n_scores"] == 4
    # no negative edit: undefined
    assert gf.roc_points(np.array([1.0, 2.0]), np.array([True, True]))["auc"] is None


def test_roc_auc_equals_auc_w_and_the_evaluator_on_every_gate_and_stratum(evals):
    for side in ("scm", "real"):
        e = evals[side]
        curves = gf.roc_curves(e["tab"], e["s"], e["summary"], side)
        strata = list(gev.strata_masks(e["tab"], e["s"]))
        assert [(c["stratum"], c["gate"]) for c in curves] == list(itertools.product(strata, e["tab"].gates))
        for c in curves:
            ent = e["summary"]["strata"][c["stratum"]]["gates"][c["gate"]]
            assert c["n_edits"] == ent["n_edits"] and c["edit_set"] == ent["edit_set"]
            assert abs(c["auc"] - ent["auc"]) <= 1e-12 and c["auc_summary"] == ent["auc"]
            assert c["fpr"][0] == 0.0 and c["tpr"][0] == 0.0 and c["fpr"][-1] == 1.0 and c["tpr"][-1] == 1.0
            assert all(np.diff(c["fpr"]) >= 0) and all(np.diff(c["tpr"]) >= 0)
            assert c["n_points"] == c["n_scores"] + 1
            # the labels of tables --select all: the real side's sampled gates outside BH, Occam B = 16, 64 exploratory
            want = ("exploratory; outside BH" if side == "real" and c["gate"] in pf.SAMPLED
                    else "exploratory" if c["gate"] in OCCAM_SWEEP else "descriptive")
            assert c["label"] == want == gf.row_label(side, c["gate"], "all")
    # an independent pairwise Mann-Whitney count on one gate with ties and null scores
    e = evals["scm"]
    mask = gev.strata_masks(e["tab"], e["s"])["n=200"]
    ii = np.flatnonzero(mask & e["tab"].resolved & e["tab"].has(pf.JUDGE) & e["tab"].has(pf.REFERENCE))
    sc, y = e["tab"].scores[pf.JUDGE][ii], e["tab"].label[ii]
    assert np.isneginf(sc).any() and len(set(sc.tolist())) < sc.size  # null scores and ties are exercised
    c = next(c for c in gf.roc_curves(e["tab"], e["s"], e["summary"], "scm")
             if c["stratum"] == "n=200" and c["gate"] == pf.JUDGE)
    assert abs(c["auc"] - mann_whitney(sc.tolist(), y.tolist())) <= 1e-12


def test_subset_gates_use_only_their_own_edits(evals):
    e = evals["scm"]
    tab, masks = e["tab"], gev.strata_masks(e["tab"], e["s"])
    curves = {(c["stratum"], c["gate"]): c for c in gf.roc_curves(tab, e["s"], e["summary"], "scm")}
    for st, mask in masks.items():
        n_all = int((mask & tab.resolved).sum())
        for g in ("fresh_seed", "occam_B16"):
            own = int((mask & tab.resolved & tab.has(g)).sum())
            assert 0 < own < n_all and curves[st, g]["n_edits"] == own and curves[st, g]["edit_set"] == "subset"
            assert curves[st, g]["n_pos"] + curves[st, g]["n_neg"] == own
        assert curves[st, "split_validation"]["n_edits"] == n_all and curves[st, "split_validation"]["edit_set"] == "all"


def test_roc_refuses_a_summary_that_is_not_the_tables(evals):
    import copy

    e = evals["scm"]
    bad = copy.deepcopy(e["summary"])
    bad["strata"]["n=2000"]["gates"]["thresholdout"]["auc"] += 1e-9
    with pytest.raises(gf.Refused, match="not the evaluator summary's to 1e-12"):
        gf.roc_curves(e["tab"], e["s"], bad, "scm")
    bad = copy.deepcopy(e["summary"])
    del bad["strata"]["pooled"]["gates"]["occam_B32"]
    with pytest.raises(gf.Refused, match="only one of the table and the summary"):
        gf.roc_curves(e["tab"], e["s"], bad, "scm")
    bad = copy.deepcopy(e["summary"])
    bad["gates"].append("no_such_gate")
    with pytest.raises(gf.Refused, match="unknown to the evaluator summary"):
        gf.roc_curves(e["tab"], e["s"], bad, "scm")
    # the gates in another order (result files given in another order): compared as a set, not refused
    other = copy.deepcopy(e["summary"])
    other["gates"] = list(reversed(other["gates"]))
    assert gf.roc_curves(e["tab"], e["s"], other, "scm") == gf.roc_curves(e["tab"], e["s"], e["summary"], "scm")
    bad = copy.deepcopy(e["summary"])
    bad["strata"]["n=200"]["gates"]["fresh_seed"]["n_edits"] -= 1
    with pytest.raises(gf.Refused, match="count or edit set"):
        gf.roc_curves(e["tab"], e["s"], bad, "scm")


# (a) tables -------------------------------------------------------------------------------------------------------------
def test_tables_rows_equal_the_summary_fields(evals, tmp_path, capsys):
    e = evals["scm"]
    out = tmp_path / "tables"
    assert gf.main(["tables", "--run-id", "test-tables", "--eval", str(e["out"]), "--out", str(out)]) == 0
    check_console(capsys)
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json", "summary.md", "tables.csv",
                                                     "tables.md"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = summary["rows"]
    want = [(st, g) for st, sd in e["summary"]["strata"].items() for g in sd["gates"]]
    assert [(r["stratum"], r["gate"]) for r in rows] == want
    for r in rows:
        ent = e["summary"]["strata"][r["stratum"]]["gates"][r["gate"]]
        for k in gf.GATE_FIELDS:
            assert r[k] == ent.get(k), (r["gate"], k)
        for k in gf.CI_FIELDS:
            assert (r[f"{k}_ci_lo"], r[f"{k}_ci_hi"]) == (ent[f"{k}_ci"]["lo"], ent[f"{k}_ci"]["hi"])
        for c in gev.COST_FIELDS:
            assert r[c] == ent["cost"][c]
        assert r["eval_run"] == "test-eval-scm" and r["B"] == B and r["ci_level"] == 0.95
        assert r["label"] == ("exploratory" if r["gate"] in OCCAM_SWEEP else "descriptive")
    # the CSV holds the same values, floats exactly
    import csv

    with open(out / "tables.csv", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(rows)
    for cr, r in zip(csv_rows, rows):
        for k in ("auc", "matched_dfpr", "matched_dfpr_ci_lo", "extra_usd"):
            assert (cr[k] == "" and r[k] is None) or float(cr[k]) == r[k]
    # the pairs block: one row per stratum for occam_B32&fresh_seed, its values the summary's
    pairs = summary["pairs"]
    assert {p["pair"] for p in pairs} == {gf.PAIR_OCCAM} and len(pairs) == len(e["summary"]["strata"])
    for p in pairs:
        sp = e["summary"]["strata"][p["stratum"]]["pairs"][gf.PAIR_OCCAM]
        assert p["auc_diff"] == sp["auc_diff"] and p["n_edits"] == sp["n_edits"]
        assert p["per_gate"]["occam_B32"]["auc"] == sp["per_gate"]["occam_B32"]["auc"]
    md = (out / "tables.md").read_text(encoding="utf-8")
    assert "### n>=2000" in md and f"Pair `{gf.PAIR_OCCAM}`" in md
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "done" and meta["outputs"]["tables.csv"] == _sha(out / "tables.csv")
    assert meta["input_runs"][0]["meta_sha256"] == _sha(e["out"] / "meta.json")
    assert meta["prereg"]["sha256"] == _sha(gf.REPO / "PREREG.md") and meta["script_sha256"] == _sha(
        gf.REPO / gf.SCRIPT)
    assert meta["git"]["commit"] and {"dirty_tracked", "untracked_code"} <= set(meta["git"])
    assert {"python", "numpy", "scipy"} <= set(meta["packages"])
    no_absolute_paths(out)


def test_tables_sampled_real_lists_exactly_the_four_gates(evals, tmp_path, capsys):
    e = evals["real"]
    assert set(e["tab"].gates) >= set(pf.EXTERNAL)  # the synthetic real summary carries every external gate
    out = tmp_path / "sampled"
    assert gf.main(["tables", "--run-id", "test-sampled", "--eval", str(e["out"]), "--select", "sampled-real",
                    "--out", str(out)]) == 0
    check_console(capsys)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = summary["rows"]
    assert {r["gate"] for r in rows} == set(pf.SAMPLED) == {"fresh_seed", "train_cv", "fresh_agent_recovery",
                                                            "occam_B32"}
    assert {r["stratum"] for r in rows} == {"n=200", "n=2000", "pooled"}  # the real side: no n>=2000 pool
    assert len(rows) == 4 * 3 and all(r["label"] == "exploratory; outside BH" for r in rows)
    assert all(r["edit_set"] == "subset" for r in rows)
    assert [p["pair"] for p in summary["pairs"]] == [gf.PAIR_OCCAM] * 3
    assert summary["exploratory"] is True and summary["role"] == "exploratory; outside BH"
    assert "EXPLORATORY; OUTSIDE BH" in (out / "tables.md").read_text(encoding="utf-8")
    assert "exploratory" in (out / "summary.md").read_text(encoding="utf-8")
    # the selection is for a real evaluation only
    assert gf.main(["tables", "--run-id", "x", "--eval", str(evals["scm"]["out"]), "--select", "sampled-real",
                    "--out", str(tmp_path / "wrong-side")]) == 2
    assert "refused:" in capsys.readouterr().err and not (tmp_path / "wrong-side").exists()


def test_tables_occam_sweep_and_an_unknown_gate(evals, tmp_path, capsys):
    out = tmp_path / "sweep"
    assert gf.main(["tables", "--run-id", "test-sweep", "--eval", str(evals["scm"]["out"]), "--select",
                    "occam-sweep", "--out", str(out)]) == 0
    check_console(capsys)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert {r["gate"] for r in summary["rows"]} == {"fresh_agent_recovery", "occam_B16", "occam_B32", "occam_B64"}
    assert all(r["label"] == "exploratory" for r in summary["rows"]) and summary["pairs"] == []
    from gates import occam

    assert set(gf.SELECTIONS["occam-sweep"]["gates"]) == {occam.result_gate(b) for b in (0, 16, 32, 64)}
    # an evaluation without the B = 16 and 64 rows: refused, nothing written
    root = tmp_path / "no-sweep"
    root.mkdir()
    bare = make_eval(root, "scm", "test-eval-no-sweep", gates=pf.EXTERNAL, ns=(200, 2000), seed=5, replicates=False)
    assert gf.main(["tables", "--run-id", "x", "--eval", str(bare["out"]), "--select", "occam-sweep", "--out",
                    str(tmp_path / "refused")]) == 2
    err = capsys.readouterr().err
    assert "occam_B16" in err and "unknown gate" in err and not (tmp_path / "refused").exists()


def test_an_existing_output_folder_is_refused(evals, tmp_path, capsys):
    out = tmp_path / "taken"
    out.mkdir()
    for argv in (["tables", "--run-id", "x", "--eval", str(evals["scm"]["out"]), "--out", str(out)],
                 roc_args(evals["scm"], "scm", out),
                 ["figure3", "--run-id", "x", "--scm-eval", "a", "--real-eval", "b", "--scm-roc", "c", "--real-roc",
                  "d", "--out", str(out)],
                 ["figure4", "--run-id", "x", "--g3", "a", "--scm-summary", "b/summary.json", "--real-summary",
                  "c/summary.json", "--out", str(out)]):
        assert gf.main(argv) == 2
        assert "exists already" in capsys.readouterr().err
    assert list(out.iterdir()) == []


# (b) and (c): the roc command and figure 3 -------------------------------------------------------------------------------
def test_roc_and_figure3_end_to_end(evals, fake_table, tmp_path, capsys):
    outs = {}
    for side in ("scm", "real"):
        e = evals[side]
        out = tmp_path / f"roc-{side}"
        assert gf.main(roc_args(e, side, out)) == 0, capsys.readouterr().err
        check_console(capsys)
        outs[side] = out
        roc = json.loads((out / "roc.json").read_text(encoding="utf-8"))
        assert roc["eval"] == {"run_id": f"test-eval-{side}", "summary_sha256": _sha(e["out"] / "summary.json"),
                               "meta_sha256": _sha(e["out"] / "meta.json")}
        curves = gf.roc_curves(e["tab"], e["s"], e["summary"], side)
        assert roc["curves"] == json.loads(json.dumps(curves))  # floats exactly as computed
        for c in roc["curves"]:
            ent = e["summary"]["strata"][c["stratum"]]["gates"][c["gate"]]
            assert abs(gf.trapezoid_auc(c["fpr"], c["tpr"]) - ent["auc"]) <= 1e-12
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        assert meta["step"] == "roc" and meta["prereg"]["evaluation_version"]["chain_position"] == (
            0 if side == "scm" else 1)
        assert any(p["path"].endswith("replicates.json") for p in meta["inputs"])
        assert "--eval" in meta["command"] and all(not re.match(r"[A-Za-z]:", x) for x in meta["command"])
        summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summ["labels"] == sorted({c["label"] for c in roc["curves"]}) and summ["exploratory"] is True
        assert ("exploratory; outside BH" in summ["labels"]) == (side == "real")
        assert "exploratory" in (out / "summary.md").read_text(encoding="utf-8")
        no_absolute_paths(out)
    # the loader was called on the evaluation's inputs, with the checkout's PREREG version and the git check
    assert [c["side"] for c in fake_table] == ["scm", "real"]
    for c, side in zip(fake_table, ("scm", "real")):
        assert c["input_runs"] == ["grid"] and c["results"] == [evals[side]["results"]]
        assert c["prereg_version"] == AMENDED and c["check_git"] is True

    out3 = tmp_path / "fig3"
    assert gf.main(["figure3", "--run-id", "test-fig3", "--scm-eval", str(evals["scm"]["out"]), "--real-eval",
                    str(evals["real"]["out"]), "--scm-roc", str(outs["scm"]), "--real-roc", str(outs["real"]),
                    "--out", str(out3)]) == 0, capsys.readouterr().err
    check_console(capsys)
    root = ET.fromstring((out3 / "figure3.svg").read_text(encoding="utf-8"))
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    polylines = root.findall(".//{http://www.w3.org/2000/svg}polyline")
    assert len(polylines) >= 5 * len(gf.FIGURE_GATES)
    fig = json.loads((out3 / "figure3.json").read_text(encoding="utf-8"))
    assert [(p["side"], p["stratum"]) for p in fig["panels"]] == [
        ("scm", "n=200"), ("scm", "n=2000"), ("scm", "n>=2000"), ("real", "n=200"), ("real", "n=2000")]
    for p in fig["panels"]:
        assert [c["gate"] for c in p["curves"]] == list(gf.FIGURE_GATES)
        for c in p["curves"]:
            ent = evals[p["side"]]["summary"]["strata"][p["stratum"]]["gates"][c["gate"]]
            assert c["auc"] == ent["auc"] and c["drawn"][0] == [0.0, 0.0] and c["drawn"][-1] == [1.0, 1.0]
    assert len(fig["dots"]) == 5 * len(gf.FIGURE_GATES)
    for d in fig["dots"]:
        ent = evals[d["side"]]["summary"]["strata"][d["stratum"]]["gates"][d["gate"]]
        assert d["matched_dfpr"] == ent["matched_dfpr"]
        assert d["matched_dfpr_ci"] == [ent["matched_dfpr_ci"]["lo"], ent["matched_dfpr_ci"]["hi"]]
        assert d["matched_fpr"] == ent["matched_fpr"] and d["edit_set"] == ent["edit_set"]
        # the real side's four sampled gates are exploratory, outside BH (PREREG.md:680); every other dot descriptive
        want = "exploratory; outside BH" if d["side"] == "real" and d["gate"] in pf.SAMPLED else "descriptive"
        assert d["label"] == want
    assert all(c["label"] == gf.row_label(p["side"], c["gate"], "all") for p in fig["panels"] for c in p["curves"])
    summ = json.loads((out3 / "summary.json").read_text(encoding="utf-8"))
    assert summ["labels"] == ["descriptive", "exploratory; outside BH"] and summ["exploratory"] is True
    assert summ["exploratory_gates"] == {"scm": {}, "real": {g: "exploratory; outside BH" for g in gf.SAMPLED_GATES}}
    assert "exploratory; outside BH" in (out3 / "summary.md").read_text(encoding="utf-8")
    texts = [t.text or "" for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert any("exploratory; outside BH" in t for t in texts)
    no_absolute_paths(out3)

    # an evaluation whose intervals are not at 95%: refused (the figure draws 95% intervals)
    import shutil

    ci90 = tmp_path / "eval-real-ci90"
    shutil.copytree(evals["real"]["out"], ci90)
    m = json.loads((ci90 / "meta.json").read_text(encoding="utf-8"))
    m["settings"]["ci"] = 0.9
    (ci90 / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    assert gf.main(["figure3", "--run-id", "x", "--scm-eval", str(evals["scm"]["out"]), "--real-eval", str(ci90),
                    "--scm-roc", str(outs["scm"]), "--real-roc", str(outs["real"]),
                    "--out", str(tmp_path / "fig3-ci90")]) == 2
    assert "interval level" in capsys.readouterr().err and not (tmp_path / "fig3-ci90").exists()

    # a roc folder of another evaluator run is refused (here: the SCM folder given as the real one)
    assert gf.main(["figure3", "--run-id", "x", "--scm-eval", str(evals["scm"]["out"]), "--real-eval",
                    str(evals["real"]["out"]), "--scm-roc", str(outs["scm"]), "--real-roc", str(outs["scm"]),
                    "--out", str(tmp_path / "fig3-bad")]) == 2
    assert "refused:" in capsys.readouterr().err and not (tmp_path / "fig3-bad").exists()


def test_figure3_refuses_an_unknown_gate(evals, fake_table, tmp_path, capsys):
    outs = {}
    for side in ("scm", "real"):
        outs[side] = tmp_path / f"roc-{side}"
        assert gf.main(roc_args(evals[side], side, outs[side])) == 0
    capsys.readouterr()
    # drop a figure gate's curves from the real roc.json (and its meta's record of it does not matter here)
    p = outs["real"] / "roc.json"
    roc = json.loads(p.read_text(encoding="utf-8"))
    roc["curves"] = [c for c in roc["curves"] if c["gate"] != "train_cv"]
    p.write_text(json.dumps(roc), encoding="utf-8")
    assert gf.main(["figure3", "--run-id", "x", "--scm-eval", str(evals["scm"]["out"]), "--real-eval",
                    str(evals["real"]["out"]), "--scm-roc", str(outs["scm"]), "--real-roc", str(outs["real"]),
                    "--out", str(tmp_path / "f")]) == 2
    err = capsys.readouterr().err
    assert "train_cv" in err and "unknown gate" in err


def test_roc_refuses_inputs_that_are_not_the_evaluations(evals, fake_table, tmp_path, capsys):
    e = evals["real"]
    other = tmp_path / "other.jsonl"
    other.write_text(e["results"].read_text(encoding="utf-8") + "\n", encoding="utf-8")  # other bytes
    cases = [(dict(results=other), "exactly the recorded copies"), (dict(input_run="another"), "input runs"),
             (dict(prereg=FROZEN), "earlier in section 11's chain")]
    for kw, msg in cases:
        out = tmp_path / f"r-{len(fake_table)}-{msg[:5]}"
        assert gf.main(roc_args(e, "real", out, **kw)) == 2
        assert msg in capsys.readouterr().err and not out.exists()
    out = tmp_path / "wrong-ns"
    args = roc_args(e, "real", out)
    args[args.index("--seed-namespace") + 1] = "scm"
    assert gf.main(args) == 2 and not out.exists()
    capsys.readouterr()
    assert fake_table == []  # every refusal came before the table was read


# (d) figure 4 -----------------------------------------------------------------------------------------------------------
def hand_eval(root: Path, side: str, values: dict) -> Path:
    """An evaluator folder by hand: per stratum, τ's six gates' matched_dfpr with an interval."""
    d = root / f"hand-{side}"
    d.mkdir()
    strata = {st: {"gates": {g: {"matched_dfpr": v, "matched_dfpr_ci": {"lo": v - 0.01, "hi": v + 0.02},
                                 "n_edits": 100, "edit_set": "all"} for g, v in zip(pf.TAU_GATES, vals)}}
              for st, vals in values.items()}
    (d / "summary.json").write_text(json.dumps({"strata": strata}), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"run_id": f"hand-eval-{side}", "settings": {
        "seed_namespace": side, "bootstrap": 20000, "ci": 0.95}}), encoding="utf-8")
    return d / "summary.json"


def hand_g3(path: Path, per: dict, point: float | None = None, gates=pf.TAU_GATES) -> Path:
    mean = pf.r12(sum(per.values()) / 2) + 0.0 if point is None else point
    row = {"name": "tau", "status": "supported (bootstrap only)",
           "bootstrap": {"point": mean, "ci95": [0.4, 0.9], "ci90": [0.45, 0.88]},
           "extra": {"tau_gates": list(gates), "left_out": {}, "per_stratum": per, "B": 20000}}
    path.write_text(json.dumps({"run_id": "g3-test", "primary": {"tests": [{"name": "h1_slope"}, row]}}),
                    encoding="utf-8")
    return path


SCM_VALUES = {"n=200": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06], "n=2000": [0.06, 0.05, 0.04, 0.03, 0.02, 0.01]}
# n=200: the same order (tau-b 1); n=2000: one adjacent pair swapped (13/15)
REAL_VALUES = {"n=200": [0.11, 0.12, 0.13, 0.14, 0.15, 0.16], "n=2000": [0.06, 0.05, 0.04, 0.02, 0.03, 0.01]}


def test_figure4_known_tau_b(tmp_path, capsys):
    scm, real = hand_eval(tmp_path, "scm", SCM_VALUES), hand_eval(tmp_path, "real", REAL_VALUES)
    g3 = hand_g3(tmp_path / "g3.json", {"n=200": 1.0, "n=2000": 13 / 15})
    out = tmp_path / "fig4"
    assert gf.main(["figure4", "--run-id", "test-fig4", "--g3", str(g3), "--scm-summary", str(scm),
                    "--real-summary", str(real), "--out", str(out)]) == 0, capsys.readouterr().err
    check_console(capsys)
    fig = json.loads((out / "figure4.json").read_text(encoding="utf-8"))
    assert fig["strata"]["n=200"]["tau_b"] == pytest.approx(1.0, abs=1e-15)
    assert fig["strata"]["n=2000"]["tau_b"] == pytest.approx(13 / 15, abs=1e-15)
    assert fig["tau_mean"] == pf.r12((1 + 13 / 15) / 2)
    pts = fig["strata"]["n=2000"]["points"]
    assert [p["gate"] for p in pts] == list(pf.TAU_GATES)
    assert [p["rank_scm"] for p in pts] == [6, 5, 4, 3, 2, 1] and [p["rank_real"] for p in pts] == [6, 5, 4, 2, 3, 1]
    assert pts[0]["scm"] == {"point": 0.06, "ci95": [0.06 - 0.01, 0.06 + 0.02]}
    ET.fromstring((out / "figure4.svg").read_text(encoding="utf-8"))
    no_absolute_paths(out)


def test_figure4_ties_and_refusals(tmp_path, capsys):
    # a tie in the real ranking: tau-b = 14 / sqrt(15 * 14), ranks averaged
    scm = hand_eval(tmp_path, "scm", {"n=200": [1, 2, 3, 4, 5, 6], "n=2000": [1, 2, 3, 4, 5, 6]})
    real = hand_eval(tmp_path, "real", {"n=200": [1, 2, 3, 4, 5, 5], "n=2000": [1, 2, 3, 4, 5, 6]})
    t = 14 / math.sqrt(15 * 14)
    g3 = hand_g3(tmp_path / "g3.json", {"n=200": t, "n=2000": 1.0})
    out = tmp_path / "ok"
    assert gf.main(["figure4", "--run-id", "x", "--g3", str(g3), "--scm-summary", str(scm), "--real-summary",
                    str(real), "--out", str(out)]) == 0
    capsys.readouterr()
    fig = json.loads((out / "figure4.json").read_text(encoding="utf-8"))
    assert abs(fig["strata"]["n=200"]["tau_b"] - t) <= 1e-15
    assert [p["rank_real"] for p in fig["strata"]["n=200"]["points"]][-2:] == [5.5, 5.5]

    def refused(g3p, scm_p=scm, real_p=real) -> str:
        o = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        assert gf.main(["figure4", "--run-id", "x", "--g3", str(g3p), "--scm-summary", str(scm_p),
                        "--real-summary", str(real_p), "--out", str(o)]) == 2
        assert not o.exists()
        return capsys.readouterr().err

    assert "not g3.json's to 1e-12" in refused(hand_g3(tmp_path / "g3-bad.json", {"n=200": t + 1e-9, "n=2000": 1.0}))
    assert "bootstrap point" in refused(hand_g3(tmp_path / "g3-pt.json", {"n=200": t, "n=2000": 1.0}, point=0.5))
    assert "six gates" in refused(hand_g3(tmp_path / "g3-five.json", {"n=200": t, "n=2000": 1.0},
                                          gates=pf.TAU_GATES[:5]))
    # a gate missing from one side
    s = json.loads(real.read_text(encoding="utf-8"))
    del s["strata"]["n=2000"]["gates"][pf.JUDGE]
    real.write_text(json.dumps(s), encoding="utf-8")
    err = refused(g3)
    assert "missing from stratum 'n=2000' of the real summary" in err and pf.JUDGE in err
    # the sides swapped
    assert "is a real evaluation" in refused(g3, scm_p=real, real_p=scm)
    # intervals not at 95% (the figure draws 95% intervals): refused
    d = tmp_path / "hand-ci90"
    d.mkdir()
    (d / "summary.json").write_text(scm.read_text(encoding="utf-8"), encoding="utf-8")
    m = json.loads((scm.parent / "meta.json").read_text(encoding="utf-8"))
    m["settings"]["ci"] = 0.9
    (d / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    assert "interval level" in refused(g3, scm_p=d / "summary.json")


def test_main_refuses_only_refusals(monkeypatch, tmp_path, capsys):
    # a programming error inside a step raises as a traceback, never as a 'refused:' line
    def boom(a):
        raise KeyError("not a refusal")

    monkeypatch.setitem(gf.COMMANDS, "tables", boom)
    with pytest.raises(KeyError):
        gf.main(["tables", "--run-id", "x", "--eval", "a", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists() and "refused:" not in capsys.readouterr().err
    # a field that is not a number is refused without echoing it
    with pytest.raises(gf.Refused, match="should be a number") as ei:
        gf._num("0.5x")
    assert "0.5x" not in str(ei.value)


def test_run_as_a_script_prints_fixed_lines_only(evals, tmp_path):
    import os
    import subprocess
    import sys

    out = tmp_path / "script"
    p = subprocess.run([sys.executable, "-m", "analysis.gate_figures", "tables", "--run-id", "test-script", "--eval",
                        str(evals["real"]["out"]), "--select", "sampled-real", "--out", str(out)], cwd=gf.REPO,
                       capture_output=True, text=True, timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0 and p.stderr == "", p.stderr[-2000:]
    lines = p.stdout.splitlines()
    assert lines[0].startswith("wrote ") and all(LINE.match(x) for x in lines)
    assert [x.split()[0] for x in lines[1:]] == ["tables.csv", "tables.md", "summary.json", "summary.md", "meta.json"]
    for x in lines[1:]:
        name, _, h = x.split()
        assert _sha(out / name) == h
    p = subprocess.run([sys.executable, "-m", "analysis.gate_figures", "tables", "--run-id", "x", "--eval",
                        str(tmp_path / "nowhere"), "--out", str(tmp_path / "none")], cwd=gf.REPO, capture_output=True,
                       text=True, timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 2 and p.stdout == "" and p.stderr.startswith("refused: ")


# small pieces -----------------------------------------------------------------------------------------------------------
def test_figure_gates_and_encoding():
    assert gf.FIGURE_GATES[0] == "greedy" and gf.FIGURE_GATES[1:] == tuple(pf.RANKED) and len(gf.FIGURE_GATES) == 11
    styles = [gf.gate_style(g)[0] for g in gf.FIGURE_GATES]
    assert len(set(styles)) == len(styles)  # every gate drawn distinctly (hue and dash together)
    assert set(gf.EVERY_EDIT_GATES) | set(gf.SAMPLED_GATES) == set(pf.RANKED)
    with pytest.raises(gf.Refused, match="no figure encoding"):
        gf.gate_style("occam_B16")
    pts = gf.thin([0.0, 0.0001, 0.0002, 0.5, 1.0], [0.0, 0.0002, 0.0004, 0.6, 1.0])
    assert pts == [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)]
    assert gf.nice_ticks(-0.03, 0.12) == [0.0, 0.05, 0.1]
    assert gf.nice_ticks(-0.1, 0.1) == [-0.1, -0.05, 0.0, 0.05, 0.1]
