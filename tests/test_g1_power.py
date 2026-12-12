"""analysis/g1_power.py: the plan's power table, the variance components, the pairing and the draws solve."""

from __future__ import annotations

import json
import math

import pytest

from analysis import g1_power as gp


def test_plan_table_recomputed():
    pr = gp.plan_reference()
    assert pr["se_mean_12x10"] == pytest.approx(0.22, abs=0.005)
    assert pr["se_paired_12x10"] == pytest.approx(0.13, abs=0.005)
    assert pr["mdd_paired_12x10"] == pytest.approx(0.36, abs=0.005)
    assert pr["se_mean_4x3"] == pytest.approx(0.45, abs=0.005)


def test_components_balanced_by_hand():
    groups = {"a": [1.0, 3.0], "b": [5.0, 7.0], "c": [9.0, 11.0]}
    c = gp.components(groups)
    # MSW = (2 + 2 + 2) / 3 = 2; MSB = 2 * ((2-6)^2 + 0 + (10-6)^2) / 2 = 32; n0 = 2
    assert c["msw"] == pytest.approx(2.0)
    assert c["msb"] == pytest.approx(32.0)
    assert c["n0"] == pytest.approx(2.0)
    assert c["sd_within"] == pytest.approx(math.sqrt(2.0))
    assert c["sd_between"] == pytest.approx(math.sqrt((32.0 - 2.0) / 2.0))
    lo, hi = c["sd_within_ci95"]
    assert lo < c["sd_within"] < hi
    assert c["sd_within_upper80"] > c["sd_within"]
    assert c["sd_between_upper80"] > math.sqrt(32.0 / 2.0)  # the bound on MSB / n0 at 2 df lies above it


def test_singletons_do_not_change_within():
    base = gp.components({"a": [1.0, 3.0], "b": [5.0, 7.0]})
    more = gp.components({"a": [1.0, 3.0], "b": [5.0, 7.0], "p": [4.0], "q": [6.0]})
    assert more["sd_within"] == pytest.approx(base["sd_within"])
    assert more["n_groups"] == 4 and more["n_loops"] == 6


def test_draws_needed_and_instances_fallback():
    target_var = (gp.MDD_TARGET / (gp.Z_ALPHA + gp.Z_POWER)) ** 2
    s = gp.draws_needed(0.0, 1.0)
    assert s["draws"] == math.ceil(1.0 / (12 * target_var))
    d = s["draws"]
    assert (gp.Z_ALPHA + gp.Z_POWER) * gp.se(0.0, 1.0, 12, d) <= gp.MDD_TARGET
    assert (gp.Z_ALPHA + gp.Z_POWER) * gp.se(0.0, 1.0, 12, d - 1) > gp.MDD_TARGET
    big = gp.draws_needed(1.0, 1.0)  # 1/12 > target_var: no number of draws is enough at 12 instances
    assert big["draws"] is None
    i = big["instances_at_10_draws"]
    assert (gp.Z_ALPHA + gp.Z_POWER) * gp.se(1.0, 1.0, i, 10) <= gp.MDD_TARGET


def _loop(run, iid, draw, n, label, kind, e1, cell, done=True, truncated=False):
    return {"run_id": run, "loop_id": f"{run}-{iid}-{draw}-{n}-{label}", "instance_id": iid, "draw": draw,
            "n_val": n, "proposer_label": label, "proposer_kind": kind, "cell_id": cell, "done": done,
            "reads": [{"K": 10, "E1_SU": e1 / 2, "truncated": False},
                      {"K": 100, "E1_SU": e1, "truncated": truncated}]}


def test_pairs_and_truncation():
    loops = []
    vals = {("i1", 0): (1.0, 0.5), ("i1", 1): (1.4, 0.4), ("i2", 0): (2.0, 1.0), ("i2", 1): (2.2, 0.8)}
    for (iid, d), (a, c) in vals.items():
        cell = f"{iid}-{d}"
        loops.append(_loop("A", iid, d, 200, "luna", "llm", a, cell))
        loops.append(_loop("C", iid, d, 200, "c3t", "c3t", c, cell))
    loops.append(_loop("A", "i3", 0, 200, "luna", "llm", 9.0, "i3-0", truncated=True))  # K = 100 read left out
    loops.append(_loop("A", "i4", 0, 200, "luna", "llm", 9.0, "i4-0", done=False))  # not done: no reads
    rep = gp.analyse(loops)
    arm = next(a for a in rep["arms"] if a["proposer_label"] == "luna" and a["K"] == 100)
    assert arm["n_loops"] == 4 and arm["n_groups"] == 2
    arm10 = next(a for a in rep["arms"] if a["proposer_label"] == "luna" and a["K"] == 10)
    assert arm10["n_loops"] == 5  # the truncated loop's K = 10 read counts
    pair = next(p for p in rep["pairs"] if p["K"] == 100)
    assert (pair["agent"], pair["control"]) == ("luna", "c3t")
    diffs = [a - c for a, c in vals.values()]
    assert pair["mean"] == pytest.approx(sum(diffs) / 4)
    assert rep["loops"]["not_done"] == ["A-i4-0-200-luna"]
    assert all("half95" in r for r in arm["designs"]) and not any("solve" in r for r in arm["designs"])
    assert any("solve" in r for r in pair["designs"])
    assert not any(r["sds"] == "no instance term" for r in pair["designs"])  # both instances have two cells


def test_unreplicated_pairs_get_no_instance_term_row():
    loops = []
    for iid, (a, c) in {"i1": (1.0, 0.5), "i2": (2.0, 0.8), "i3": (1.5, 1.4)}.items():
        loops += [_loop("A", iid, 0, 200, "luna", "llm", a, iid), _loop("C", iid, 0, 200, "c3t", "c3t", c, iid)]
    pair = next(p for p in gp.analyse(loops)["pairs"] if p["K"] == 100)
    assert pair["sd_within"] is None and pair["sd_total"] is not None
    rows = [r for r in pair["designs"] if r["sds"] == "no instance term" and "se" in r]
    r12 = next(r for r in rows if (r["instances"], r["draws"]) == (12, 10))
    assert r12["se"] == pytest.approx(pair["sd_total"] / math.sqrt(120))


def test_pair_refuses_two_agents_in_a_cell():
    loops = [_loop("A", "i1", 0, 200, "luna", "llm", 1.0, "x"), _loop("B", "i1", 0, 200, "luna", "llm", 1.1, "x"),
             _loop("C", "i1", 0, 200, "c3t", "c3t", 0.5, "x")]
    with pytest.raises(SystemExit):
        gp.analyse(loops)


# sensitivity readings with loops left out (decisions.md, 2026-10-12 (evening), item 2) ------------------------------
def _paired_loops() -> list[dict]:
    loops = []
    vals = {("i1", 0): (1.0, 0.5), ("i1", 1): (1.4, 0.4), ("i2", 0): (2.0, 1.0), ("i2", 1): (2.2, 0.8)}
    for (iid, d), (a, c) in vals.items():
        cell = f"{iid}-{d}"
        loops += [_loop("A", iid, d, 200, "luna", "llm", a, cell), _loop("C", iid, d, 200, "c3t", "c3t", c, cell)]
    return loops


def test_without_an_exclusion_the_report_is_as_before():
    rep = gp.analyse(_paired_loops())
    assert set(rep) == {"arms", "pairs", "plan_reference", "loops"}
    md = gp.render(rep, "x", [])
    assert "Sensitivity reading" not in md and "An input loops.jsonl" not in md
    assert gp.analyse(_paired_loops(), None) == rep
    # summary.md without an exclusion is the one with an (empty) exclusion less exactly its lines: nothing is added,
    # not even a blank line, when there is none
    assert gp.sensitivity_lines(rep) == []
    x = {**rep, "exclusion": {"what": "w", "sources": [], "left_out": [], "not_found": []}}
    lines, md0, md1 = gp.sensitivity_lines(x), md.splitlines(), gp.render(x, "x", []).splitlines()
    assert lines and len(md1) == len(md0) + len(lines)
    i = next(j for j in range(len(md1)) if md1[j:j + len(lines)] == lines)
    assert md1[:i] + md1[i + len(lines):] == md0


def test_an_exclusion_drops_the_loops_and_says_why():
    from analysis import contention_rules as cr

    gone = "A-i1-1-200-luna"
    ex = cr.Exclusion({gone: "affected", "A-i9-0-200-luna": "not here"}, [])
    rep = gp.analyse(_paired_loops(), ex)
    arm = next(a for a in rep["arms"] if a["proposer_label"] == "luna" and a["K"] == 100)
    assert arm["n_loops"] == 3 and arm["n_groups"] == 2
    ctrl = next(a for a in rep["arms"] if a["proposer_label"] == "c3t" and a["K"] == 100)
    assert ctrl["n_loops"] == 4  # the control of the left-out cell stays in its own arm
    pair = next(p for p in rep["pairs"] if p["K"] == 100)
    assert pair["n_loops"] == 3  # ... but forms no pair
    assert pair["mean"] == pytest.approx(((1.0 - 0.5) + (2.0 - 1.0) + (2.2 - 0.8)) / 3)
    assert rep["exclusion"]["left_out"] == [{"run_id": "A", "loop_id": gone, "done": True, "why": "affected"}]
    assert rep["exclusion"]["not_found"] == ["A-i9-0-200-luna"] and rep["loops"]["read"] == 7
    md = gp.render(rep, "x", [])
    assert "**Sensitivity reading: 1 loop(s) left out of every table below**" in md
    assert f"- Left out: `A/{gone}`: affected." in md and "`A-i9-0-200-luna`" in md


def test_a_loop_the_rule_names_is_dropped_from_the_records_pilot_run_only():
    """Loop ids can repeat across runs: a loop the rule names (only_run) is dropped by (run_id, loop_id), so a line
    of another run with the same id stays in; a listed loop (no only_run) is dropped from every run."""
    from analysis import contention_rules as cr

    loops = _paired_loops()
    twin = {**loops[2], "run_id": "B"}  # A's (i1, 1) agent loop under the same loop id in another run
    twin_cell = {**twin, "cell_id": "twin"}
    rule = cr.Exclusion({twin["loop_id"]: "affected"}, [], {twin["loop_id"]: "B"})
    rep = gp.analyse(loops + [twin_cell], rule)
    assert rep["exclusion"]["left_out"] == [{"run_id": "B", "loop_id": twin["loop_id"], "done": True,
                                             "why": "affected"}]
    arm = next(a for a in rep["arms"] if a["proposer_label"] == "luna" and a["K"] == 100)
    assert arm["n_loops"] == 4  # A's loop of that id stays in
    listed = cr.Exclusion({twin["loop_id"]: "listed"}, [])
    rep2 = gp.analyse(loops + [twin_cell], listed)
    assert [(y["run_id"], y["loop_id"]) for y in rep2["exclusion"]["left_out"]] == [("A", twin["loop_id"]),
                                                                                    ("B", twin["loop_id"])]
    none = gp.analyse(loops, cr.Exclusion({twin["loop_id"]: "affected"}, [], {twin["loop_id"]: "B"}))
    assert none["exclusion"]["left_out"] == [] and none["exclusion"]["not_found"] == [twin["loop_id"]]
    assert "Named but left out of nothing" in gp.render(none, "x", [])


def test_an_input_written_with_loops_left_out_is_reported():
    tag = {"what": "a sensitivity reading", "left_out": [{"run_id": "A", "loop_id": "A-i3-0-200-luna", "why": "w"}]}
    loops = [{**r, "sensitivity": tag} for r in _paired_loops()]
    rep = gp.analyse(loops)
    assert rep["inputs_sensitivity"] == [tag] and "exclusion" not in rep
    md = gp.render(rep, "x", [])
    assert "**An input loops.jsonl was written by loop_summary with 1 loop(s) left out**" in md
    assert "- `A/A-i3-0-200-luna`: w." in md


def test_the_cli_never_overwrites_a_full_power_summary_with_a_sensitivity_one(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gp, "OUT_ROOT", tmp_path / "power")
    src = tmp_path / "loops.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in _paired_loops()), encoding="utf-8")
    gp.main(["--run-id", "full", "--loops", str(src)])
    meta = json.loads((tmp_path / "power" / "full" / "meta.json").read_text(encoding="utf-8"))
    assert "exclusion" not in meta and "--exclude" not in meta["command"]
    lst = tmp_path / "leave-out.txt"
    lst.write_text("A-i1-1-200-luna  # affected\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="without loops left out"):
        gp.main(["--run-id", "full", "--loops", str(src), "--exclude-loops", str(lst)])
    gp.main(["--run-id", "sens", "--loops", str(src), "--exclude-loops", str(lst)])
    out = tmp_path / "power" / "sens"
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exclusion"]["left_out"][0]["loop_id"] == "A-i1-1-200-luna" and "--exclude-loops" in meta["command"]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["exclusion"]["left_out"][0]["why"] == "affected"
    assert "Sensitivity reading: 1 loop(s) left out" in (out / "summary.md").read_text(encoding="utf-8")
    gp.main(["--run-id", "sens", "--loops", str(src), "--exclude-loops", str(lst)])  # a sensitivity folder: rerun is fine
