"""analysis/m4_fpr_slow.py: R23, greedy's false-promotion rate at each n (decisions :5998's statistic), on hand-built
loops.jsonl lines and synthetic loop logs only (no record of a real run is read):

- the point and counts on hand counts, with unresolved accepted edits out of the denominator, loops left out by
  reason, and the K = 100 read used (not the nested ones);
- the seed strings, and the replicates against a second implementation of the two-stage draw written here from the
  stream's definition (SeedSequence([20261016, crc32("fpr-slow"), crc32("n<n>")])), reproducible and independent of
  the lines' order; undefined replicates dropped and counted;
- the refusals: another setting (arm, disclosure, K budget, proposer), namespace or n, duplicates, counts that do not
  nest;
- the cross-check against an evaluator summary: compared, absent, not committed, unreadable;
- the CLI: fixed stdout lines only, the three files, relative paths only, the fixed K and B;
- that a loops.jsonl line written by loop_summary from synthetic logs carries the counts this module reads;
- that the four hash-frozen analysis files keep the sha256 PREREG section 8 records.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as LS
from analysis import m4_fpr_slow as m
from synthetic_logs import EDIT, make_spec, simulate, write_run
from home_check import names_home

REPO = Path(__file__).resolve().parents[1]

# PREREG section 8 (PREREG.md line 1155): the freeze commit's sha256 of the four hash-frozen analysis files
FROZEN_SHA256 = {
    "analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
    "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
    "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
    "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0",
}
GIT_STUB = {"commit": "0" * 40, "dirty_tracked": False, "untracked_code": False}


# fixtures -------------------------------------------------------------------------------------------------------------
def line(loop_id: str, inst: str, draw: int, n: int, accepted: int, false: int, unresolved: int = 0, *,
         done: bool = True, arm: str = "F1", disclosure: str = "D1", K: int = 100, label: str = "luna-flex",
         namespace: str = "main", read_K: int = 100, run_id: str = "syn-grid") -> dict:
    """A loops.jsonl line as loop_summary's loop_line writes it (the fields this module reads), with nested reads at
    K = 10 and 30 holding other counts, so that a wrong read would show."""
    reads = []
    if done:
        reads = [{"K": 10, "K_read": 10, "truncated": False, "incumbent": 1, "n_accepted": 1, "n_accepted_false": 1,
                  "n_accepted_unresolved": 0},
                 {"K": 30, "K_read": 30, "truncated": False, "incumbent": 2, "n_accepted": 2, "n_accepted_false": 0,
                  "n_accepted_unresolved": 0}]
        if read_K is not None:
            reads.append({"K": read_K, "K_read": read_K, "truncated": False, "incumbent": 3, "n_accepted": accepted,
                          "n_accepted_false": false, "n_accepted_unresolved": unresolved})
    return {"run_id": run_id, "loop_id": loop_id, "experiment": "syn", "namespace": namespace, "instance_id": inst,
            "draw": draw, "n_val": n, "arm": arm, "disclosure": disclosure, "K": K, "proposer_label": label,
            "proposer_kind": "llm", "model_requested": "gpt-6-luna", "done": done, "truncated": False, "reads": reads}


def lid(inst: str, draw: int, n: int) -> str:
    return f"main-{inst}-d{draw}-n{n}-F1-D1-K100-luna-flex"


# (accepted, false, unresolved) or None (not done) per (instance, draw), at each n
HAND = {
    200: {("i0", 0): (4, 3, 0), ("i0", 1): (2, 1, 0), ("i1", 0): (5, 2, 1), ("i1", 1): (0, 0, 0),
          ("i2", 0): (3, 3, 0), ("i2", 1): None},
    2_000: {("i0", 0): (6, 2, 0), ("i0", 1): (3, 0, 0), ("i1", 0): (4, 1, 0), ("i1", 1): (2, 2, 0),
            ("i2", 0): (1, 0, 0), ("i2", 1): (5, 1, 0)},
    20_000: {("i0", 0): (7, 1, 0), ("i0", 1): (2, 0, 0), ("i1", 0): (3, 1, 0), ("i1", 1): (4, 0, 0),
             ("i2", 0): (2, 1, 0), ("i2", 1): (6, 0, 0)},
}


def hand_lines() -> list[dict]:
    out = []
    for n, cells in HAND.items():
        for (inst, d), c in cells.items():
            out.append(line(lid(inst, d, n), inst, d, n, 0, 0, done=False) if c is None else
                       line(lid(inst, d, n), inst, d, n, *c))
    return out


def write_jsonl(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


def independent_reps(units: list[tuple[str, int, int]], n: int, B: int) -> np.ndarray:
    """A second implementation of the two-stage draw and the ratio from the stream's definition: instances in
    first-seen order, then loops within each drawn instance, both with replacement; Σ false / Σ resolved, NaN when no
    resolved accepted edit is drawn. ``units``: (instance, false, resolved) in the module's unit order."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, zlib.crc32(b"fpr-slow"),
                                                        zlib.crc32(f"n{n}".encode())]))
    groups: dict[str, list[int]] = {}
    for i, (inst, _, _) in enumerate(units):
        groups.setdefault(inst, []).append(i)
    gl = list(groups.values())
    out = np.empty(B)
    for b in range(B):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        idx = [g[k] for g in picks for k in rng.integers(0, len(g), len(g))]
        f, r = sum(units[i][1] for i in idx), sum(units[i][2] for i in idx)
        out[b] = f / r if r > 0 else math.nan
    return out


def sorted_units(cells: dict) -> list[tuple[str, int, int]]:
    """(instance, false, resolved) of the done loops, in the module's order: (instance, namespace, draw, loop id)."""
    return [(inst, c[1], c[0] - c[2]) for (inst, d), c in sorted(cells.items()) if c is not None]


# the frozen files -----------------------------------------------------------------------------------------------------
def test_the_four_frozen_analysis_files_have_the_sha256_prereg_records():
    prereg = (REPO / "PREREG.md").read_text(encoding="utf-8")
    for path, sha in FROZEN_SHA256.items():
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha, path
        assert f"`{path}` `{sha}`" in prereg, path


# the point and counts -------------------------------------------------------------------------------------------------
def test_point_and_counts_by_hand():
    s, _ = m.analyse(hand_lines())
    rows = {r["n_val"]: r for r in s["rows"]}
    assert [r["n_val"] for r in s["rows"]] == [200, 2_000, 20_000]
    r = rows[200]
    # false 3 + 1 + 2 + 0 + 3 = 9; resolved 4 + 2 + (5 − 1) + 0 + 3 = 13; i2 d1 not done
    assert (r["loops"], r["instances"], r["false"], r["accepted_resolved"], r["accepted_unresolved"]) == \
        (5, 3, 9, 13, 1)
    assert r["fpr"]["point"] == pytest.approx(9 / 13)
    assert r["left_out"] == {"not done": 1}
    r = rows[2_000]
    assert (r["loops"], r["false"], r["accepted_resolved"]) == (6, 6, 21)
    assert r["fpr"]["point"] == pytest.approx(6 / 21) and r["left_out"] == {}
    r = rows[20_000]
    assert (r["loops"], r["false"], r["accepted_resolved"]) == (6, 3, 24)
    assert r["fpr"]["point"] == pytest.approx(3 / 24)
    # a ratio of sums, not a mean of per-loop shares
    shares = [c[1] / (c[0] - c[2]) for c in HAND[200].values() if c is not None and c[0] - c[2] > 0]
    assert rows[200]["fpr"]["point"] != pytest.approx(sum(shares) / len(shares))


def test_unresolved_accepted_edits_are_out_of_the_denominator():
    lines = [line(lid("i0", 0, n), "i0", 0, n, 10, 2, 0) for n in m.NS]
    lines[0] = line(lid("i0", 0, 200), "i0", 0, 200, 10, 2, 6)  # 4 resolved, 2 of them false
    s, _ = m.analyse(lines)
    r = s["rows"][0]
    assert (r["accepted_resolved"], r["false"], r["accepted_unresolved"]) == (4, 2, 6)
    assert r["fpr"]["point"] == pytest.approx(0.5)
    assert s["rows"][1]["fpr"]["point"] == pytest.approx(0.2)


def test_the_read_at_K_100_is_used_and_a_loop_without_one_is_left_out():
    lines = hand_lines()
    lines.append(line(lid("i3", 0, 200), "i3", 0, 200, 9, 9, read_K=None))  # done, reads at 10 and 30 only
    s, _ = m.analyse(lines)
    r = s["rows"][0]
    assert r["left_out"] == {"no read at K = 100": 1, "not done": 1}
    assert (r["false"], r["accepted_resolved"], r["instances"]) == (9, 13, 3)
    # the nested reads (K = 10: 1 of 1 false) would give a point of 1.0
    assert r["fpr"]["point"] == pytest.approx(9 / 13)


def test_a_read_with_no_incumbent_is_left_out_by_its_own_reason():
    """A read the truncated-K rule exclude left (incumbent None, K_read None, no counts) is left out and counted;
    one with no incumbent that is not marked truncated has its own reason; one with an incumbent but no counts
    still refuses."""
    lines = hand_lines()
    ex = line(lid("i3", 0, 200), "i3", 0, 200, 9, 9)
    ex["reads"][-1] = {"K": 100, "K_read": None, "truncated": True, "incumbent": None}
    lines.append(ex)
    s, _ = m.analyse(lines)
    r = s["rows"][0]
    assert r["left_out"] == {"excluded truncated read": 1, "not done": 1}
    assert (r["false"], r["accepted_resolved"], r["instances"]) == (9, 13, 3)
    assert r["fpr"]["point"] == pytest.approx(9 / 13)
    ex["reads"][-1] = {"K": 100, "K_read": 100, "truncated": False, "incumbent": None}
    assert m.read_counts(ex) == (None, "no incumbent at K = 100")
    ex["reads"][-1] = {"K": 100, "K_read": 100, "truncated": True, "incumbent": 4}
    with pytest.raises(m.Refused, match="no accepted-edit counts"):
        m.read_counts(ex)


def test_no_resolved_accepted_edit_at_an_n_gives_no_point():
    lines = [line(lid(i, 0, n), i, 0, n, 3, 1) for i in ("i0", "i1") for n in m.NS]
    lines = [x if x["n_val"] != 2_000 else line(x["loop_id"], x["instance_id"], 0, 2_000, 0, 0) for x in lines]
    s, boots = m.analyse(lines, B=200)
    r = s["rows"][1]
    assert r["fpr"] == {"point": None, "ci95": [None, None], "se": None, "undefined": 200}
    assert boots[2_000].n_undefined == 200


# the bootstrap --------------------------------------------------------------------------------------------------------
def test_seed_strings():
    assert m.seed_string(200) == "20261016/fpr-slow/n200"
    assert m.seed_string(20_000) == "20261016/fpr-slow/n20000"
    s, _ = m.analyse(hand_lines(), B=50)
    assert s["seed_strings"] == {"200": "20261016/fpr-slow/n200", "2000": "20261016/fpr-slow/n2000",
                                 "20000": "20261016/fpr-slow/n20000"}
    assert s["seed"] == 20261016 and s["B"] == 50


def test_replicates_match_a_second_implementation_and_are_reproducible():
    B = 2_000
    s1, b1 = m.analyse(hand_lines(), B=B)
    s2, b2 = m.analyse(hand_lines(), B=B)
    for n in m.NS:
        ref = independent_reps(sorted_units(HAND[n]), n, B)
        np.testing.assert_array_equal(np.isnan(b1[n].reps), np.isnan(ref))
        np.testing.assert_allclose(b1[n].reps[~np.isnan(ref)], ref[~np.isnan(ref)], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(b1[n].reps, b2[n].reps)
    assert s1["rows"] == s2["rows"]
    # the interval and SE from the defined replicates
    for r in s1["rows"]:
        reps = b1[r["n_val"]].reps
        ok = reps[~np.isnan(reps)]
        assert r["fpr"]["ci95"] == pytest.approx([np.quantile(ok, 0.025), np.quantile(ok, 0.975)])
        assert r["fpr"]["se"] == pytest.approx(float(np.std(ok, ddof=1)))
        assert r["fpr"]["undefined"] == int(np.isnan(reps).sum())


def test_the_replicates_do_not_depend_on_the_order_of_the_lines():
    lines = hand_lines()
    _, b1 = m.analyse(lines, B=300)
    random.Random(7).shuffle(lines)
    _, b2 = m.analyse(lines, B=300)
    for n in m.NS:
        np.testing.assert_array_equal(b1[n].reps, b2[n].reps)


def test_distinct_streams_per_n():
    """The same loops at each n draw from different streams (the seed strings differ)."""
    lines = [line(lid(i, d, n), i, d, n, 4, 1 + d) for i in ("i0", "i1", "i2") for d in (0, 1) for n in m.NS]
    _, b = m.analyse(lines, B=300)
    assert b[200].point == b[2_000].point == b[20_000].point
    assert not np.array_equal(b[200].reps, b[2_000].reps)
    assert not np.array_equal(b[2_000].reps, b[20_000].reps)


def test_undefined_replicates_are_dropped_and_counted():
    """Only i0 has resolved accepted edits at n = 200: a replicate that draws no i0 has no value."""
    lines = [line(lid(i, d, n), i, d, n, 3, 1) for i in ("i0", "i1", "i2") for d in (0, 1) for n in m.NS]
    lines = [x if x["n_val"] != 200 or x["instance_id"] == "i0" else
             line(x["loop_id"], x["instance_id"], x["draw"], 200, 0, 0) for x in lines]
    B = 2_000
    s, b = m.analyse(lines, B=B)
    units = sorted_units({(x["instance_id"], x["draw"]): (x["reads"][-1]["n_accepted"],
                                                          x["reads"][-1]["n_accepted_false"], 0)
                          for x in lines if x["n_val"] == 200})
    ref = independent_reps(units, 200, B)
    und = int(np.isnan(ref).sum())
    assert 0 < und < B
    r = s["rows"][0]
    assert r["fpr"]["undefined"] == und == b[200].n_undefined
    assert r["fpr"]["point"] == pytest.approx(1 / 3)
    ok = ref[~np.isnan(ref)]
    assert r["fpr"]["ci95"] == pytest.approx([np.quantile(ok, 0.025), np.quantile(ok, 0.975)])
    assert b[200].undefined == "drop"


# the refusals ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over", [{"arm": "F0"}, {"disclosure": "D2"}, {"K": 300}, {"label": "glm-flex"},
                                  {"namespace": "pilot"}])
def test_another_setting_or_namespace_refuses_the_file(over):
    lines = hand_lines()
    lines.append(line("other-loop", "i5", 0, 200, 3, 1, **over))
    with pytest.raises(m.Refused):
        m.analyse(lines)


def test_another_n_refuses():
    lines = hand_lines() + [line("n500-loop", "i0", 0, 500, 3, 1)]
    with pytest.raises(m.Refused, match="n = \\[500\\]"):
        m.analyse(lines)


def test_an_absent_n_refuses():
    lines = [x for x in hand_lines() if x["n_val"] != 20_000]
    with pytest.raises(m.Refused, match="no loop at n"):
        m.analyse(lines)


def test_duplicates_refuse():
    lines = hand_lines()
    with pytest.raises(m.Refused, match="more than one line"):
        m.analyse(lines + [dict(lines[0])])
    twin = line("another-id", "i0", 0, 200, 1, 0)  # a second loop of the setting in the cell (main, i0, 0, 200)
    with pytest.raises(m.Refused, match="two loops"):
        m.analyse(lines + [twin])


@pytest.mark.parametrize("counts", [(3, 3, 1), (2, 0, 3), (-1, 0, 0), (2.0, 1, 0), (True, 0, 0)])
def test_counts_that_do_not_nest_refuse(counts):
    lines = hand_lines()
    lines[0]["reads"][-1].update(zip(m.COUNT_FIELDS, counts))
    with pytest.raises(m.Refused, match="nest"):
        m.analyse(lines)


def test_a_read_without_counts_or_a_line_without_a_field_refuses():
    lines = hand_lines()
    del lines[0]["reads"][-1]["n_accepted_false"]
    with pytest.raises(m.Refused, match="no accepted-edit counts"):
        m.analyse(lines)
    lines = hand_lines()
    del lines[3]["done"]
    with pytest.raises(m.Refused, match="has no"):
        m.analyse(lines)


def test_lines_that_are_not_json_refuse():
    with pytest.raises(m.Refused, match="not JSON"):
        m.parse_lines(b'{"a": 1}\nnot json\n')
    with pytest.raises(m.Refused, match="no line"):
        m.parse_lines(b"\n\n")
    assert m.parse_lines(b'{"a": 1}\n\n{"b": 2}\n') == [{"a": 1}, {"b": 2}]


# the cross-check ------------------------------------------------------------------------------------------------------
def eval_summary(path: Path, natives: dict, n_edits: dict) -> Path:
    strata = {f"n={n}": {"stratum": f"n={n}", "gates": {"greedy": {"native_fpr": v, "n_edits": n_edits[n]},
                                                         "effect_size_k1": {"native_fpr": 0.0}}}
              for n, v in natives.items()}
    strata["pooled"] = {"gates": {}}
    path.write_text(json.dumps({"strata": strata}), encoding="utf-8")
    return path


def test_cross_check_compared(tmp_path):
    s, _ = m.analyse(hand_lines(), B=50)
    p = eval_summary(tmp_path / "summary.json", {200: 9 / 13, 2_000: 6 / 21, 20_000: 0.5},
                     {200: 13, 2_000: 20, 20_000: 24})
    cc, rec = m.cross_check(s["rows"], p, check_git=False)
    assert cc["status"] == "compared" and cc["gate"] == "greedy" and cc["metric"] == "native_fpr"
    rows = {x["n_val"]: x for x in cc["rows"]}
    assert rows[200]["agree"] is True and rows[200]["same_edit_count"] is True
    assert rows[2_000]["agree"] is True and rows[2_000]["same_edit_count"] is False
    assert rows[20_000]["agree"] is False and rows[20_000]["difference"] == pytest.approx(3 / 24 - 0.5)
    assert rec["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and rec["committed_unchanged"] is None
    assert rec["path"] == "(outside the repository)/summary.json"


def test_cross_check_absent_not_committed_unreadable(tmp_path):
    s, _ = m.analyse(hand_lines(), B=20)
    cc, rec = m.cross_check(s["rows"], tmp_path / "missing.json")
    assert (cc["status"], cc["rows"], rec) == ("absent", [], None)
    p = eval_summary(tmp_path / "summary.json", {200: 0.1, 2_000: 0.1, 20_000: 0.1}, {200: 1, 2_000: 1, 20_000: 1})
    cc, rec = m.cross_check(s["rows"], p)  # outside the repository: never committed
    assert cc["status"] == "not committed" and cc["rows"] == [] and rec is not None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    cc, _ = m.cross_check(s["rows"], bad, check_git=False)
    assert cc["status"] == "unreadable"
    bad.write_text(json.dumps({"no_strata": 1}), encoding="utf-8")
    assert m.cross_check(s["rows"], bad, check_git=False)[0]["status"] == "unreadable"


def test_cross_check_with_a_stratum_or_greedy_missing(tmp_path):
    s, _ = m.analyse(hand_lines(), B=20)
    p = tmp_path / "summary.json"
    p.write_text(json.dumps({"strata": {"n=200": {"gates": {"split_validation": {"native_fpr": 0.1}}}}}),
                 encoding="utf-8")
    cc, _ = m.cross_check(s["rows"], p, check_git=False)
    assert cc["status"] == "compared"
    assert all(x["greedy_native_fpr"] is None and x["agree"] is None for x in cc["rows"])


# the CLI --------------------------------------------------------------------------------------------------------------
OUT_LINE = re.compile(r"^wrote [^\n]+/(summary\.json|summary\.md|meta\.json) sha256 [0-9a-f]{64}$")
READ_LINE = re.compile(r"^read \d+ lines from [^\n]+$")
ABSOLUTE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|/home/|/Users/|/tmp/")


def _cli(tmp_path, monkeypatch, capsys, *extra, lines=None, eval_path=None):
    monkeypatch.setattr(m, "git_record", lambda: dict(GIT_STUB))
    loops = write_jsonl(tmp_path / "loops.jsonl", lines if lines is not None else hand_lines())
    out = tmp_path / "out"
    ev = eval_path if eval_path is not None else tmp_path / "no-eval.json"
    code = m.main(["--run-id", "m4-fpr-slow-test", "--loops", str(loops), "--out", str(out), "--eval-summary",
                   str(ev), *extra])
    cap = capsys.readouterr()
    return code, cap.out, cap.err, out, loops


def test_cli_prints_fixed_lines_only_and_writes_three_files(tmp_path, monkeypatch, capsys):
    code, stdout, stderr, out, loops = _cli(tmp_path, monkeypatch, capsys)
    assert code == 0 and stderr == ""
    printed = stdout.splitlines()
    assert len(printed) == 4 and READ_LINE.match(printed[0]) and printed[0].startswith(f"read {18} lines")
    assert all(OUT_LINE.match(x) for x in printed[1:])
    for name, x in zip(m.OUTPUTS, printed[1:]):
        assert x.endswith(hashlib.sha256((out / name).read_bytes()).hexdigest())
    assert printed[0] == "read 18 lines from (outside the repository)/loops.jsonl"
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["format"] == "bottomless-m4-fpr-slow-v1" and s["statistic"] == m.STATISTIC
    assert s["label"] == "descriptive" and s["exploratory"] is False and s["role"] == inf.DESCRIPTIVE
    assert {"format", "statistic", "seed_strings", "rows", "cross_check"} <= set(s)
    assert set(s["rows"][0]) >= {"n_val", "loops", "instances", "accepted_resolved", "false", "fpr"}
    assert set(s["rows"][0]["fpr"]) == {"point", "ci95", "se", "undefined"}
    assert s["cross_check"]["status"] == "absent" and s["B"] == 2_000
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["git"] == GIT_STUB and meta["exit_reason"] == "completed"
    assert meta["prereg"]["sha256"] == hashlib.sha256((REPO / "PREREG.md").read_bytes()).hexdigest()
    assert meta["inputs"] == [{"role": "loops", "path": "(outside the repository)/loops.jsonl",
                               "sha256": hashlib.sha256(loops.read_bytes()).hexdigest(), "lines": 18,
                               "committed_unchanged": None}]
    assert meta["code_sha256"]["analysis/m4_fpr_slow.py"] == \
        hashlib.sha256((REPO / "analysis" / "m4_fpr_slow.py").read_bytes()).hexdigest()
    assert meta["settings"]["seed_strings"] == s["seed_strings"] and meta["input_runs"] == ["syn-grid"]
    assert meta["command"].startswith("uv run python -m analysis.m4_fpr_slow --run-id m4-fpr-slow-test --loops ")
    assert meta["command_form"] == m.COMMAND_FORM and meta["command_form"].startswith("effective")
    assert meta["argv"] == ["--run-id", "m4-fpr-slow-test", "--loops", "(outside the repository)/loops.jsonl",
                            "--out", "(outside the repository)/out", "--eval-summary",
                            "(outside the repository)/no-eval.json"]
    assert {"python", "numpy", "scipy"} <= set(meta["packages"]) and meta["started_utc"] and meta["finished_utc"]
    assert meta["outputs_sha256"] == {k: hashlib.sha256((out / k).read_bytes()).hexdigest()
                                      for k in ("summary.json", "summary.md")}
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "**Role: descriptive (no test; not in Holm or BH).**" in md and m.STATISTIC in md
    assert "75 → 71" in md and "PREREG.md:99" in md
    assert "What this does not show" in md and "20261016/fpr-slow/n200" in md
    for name in m.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert not ABSOLUTE.search(text), name
        assert str(tmp_path) not in text and tmp_path.name not in text and not names_home(text), name


def test_cli_cross_check_line_in_the_files(tmp_path, monkeypatch, capsys):
    ev = eval_summary(tmp_path / "summary-eval.json", {200: 9 / 13, 2_000: 6 / 21, 20_000: 3 / 24},
                      {200: 13, 2_000: 21, 20_000: 24})
    code, stdout, _, out, _ = _cli(tmp_path, monkeypatch, capsys, eval_path=ev)
    assert code == 0 and len(stdout.splitlines()) == 4
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["cross_check"]["status"] == "not committed"  # the CLI always requires the committed file
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert [x["role"] for x in meta["inputs"]] == ["loops", "eval_summary"]
    assert "Not made" in (out / "summary.md").read_text(encoding="utf-8")


def test_run_with_the_cross_check_compared_renders_it(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "git_record", lambda: dict(GIT_STUB))
    ev = eval_summary(tmp_path / "ev.json", {200: 9 / 13, 2_000: 6 / 21, 20_000: 3 / 24},
                      {200: 13, 2_000: 21, 20_000: 24})
    loops = write_jsonl(tmp_path / "loops.jsonl", hand_lines())
    res = m.run("m4-fpr-slow-x", loops, out=tmp_path / "o", eval_summary=ev, check_git=False)
    assert [p.rsplit("/", 1)[1] for p, _ in res["written"]] == list(m.OUTPUTS)
    assert json.loads((tmp_path / "o" / "meta.json").read_text(encoding="utf-8"))["argv"] is None  # not via main
    s = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert s["cross_check"]["status"] == "compared" and all(x["agree"] for x in s["cross_check"]["rows"])
    md = (tmp_path / "o" / "summary.md").read_text(encoding="utf-8")
    assert "agree: yes" in md and "same count: yes" in md


@pytest.mark.parametrize("extra", [("--K", "30"), ("--B", "500")])
def test_cli_refuses_another_K_or_B(tmp_path, monkeypatch, capsys, extra):
    code, stdout, stderr, out, _ = _cli(tmp_path, monkeypatch, capsys, *extra)
    assert code == 2 and stdout == "" and stderr.startswith("refused: the statistic is fixed")
    assert not out.exists()


def test_cli_refuses_a_bad_file_with_one_line_and_writes_nothing(tmp_path, monkeypatch, capsys):
    lines = hand_lines() + [line("x", "i9", 0, 200, 1, 1, label="glm-flex")]
    code, stdout, stderr, out, _ = _cli(tmp_path, monkeypatch, capsys, lines=lines)
    assert code == 2 and stdout == "" and len(stderr.splitlines()) == 1 and stderr.startswith("refused: ")
    assert not out.exists()


def test_run_refuses_an_unsafe_run_id_or_an_out_folder_with_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "git_record", lambda: dict(GIT_STUB))
    loops = write_jsonl(tmp_path / "loops.jsonl", hand_lines())
    with pytest.raises(m.Refused, match="safe id"):
        m.run("../x", loops, out=tmp_path / "o", eval_summary=tmp_path / "none.json")
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(m.Refused, match="already holds"):
        m.run("ok-id", loops, out=tmp_path / "o", eval_summary=tmp_path / "none.json")


def test_typed_args_keep_the_tokens_and_write_paths_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    loops = REPO / "tests" / "fixtures" / "loops.jsonl"  # compared as a path only; never read
    typed = ["--run-id", "rid-1", "--loops", "tests/fixtures/loops.jsonl", f"--out={tmp_path / 'o'}",
             "--eval-summary", "/tmp/ev.json", "--K", "100", "~/x.json"]
    got = m.typed_args(typed, (loops, tmp_path / "o", None))
    assert got == ["--run-id", "rid-1", "--loops", "tests/fixtures/loops.jsonl",
                   "--out=(outside the repository)/o", "--eval-summary", "(outside the repository)/ev.json", "--K",
                   "100", "(outside the repository)/x.json"]
    assert not any(ABSOLUTE.search(x) for x in got)


def test_git_record_leaves_the_git_error_message_out(monkeypatch):
    monkeypatch.setattr(LS, "git_info", lambda: {"commit": None, "dirty_tracked": None, "untracked_code": None,
                                                 "error": "git status exited 128: fatal: C:\\Users\\someone\\repo"})
    g = m.git_record()
    assert g == {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": m.GIT_ERROR_TEXT}
    assert not ABSOLUTE.search(json.dumps(g))
    monkeypatch.setattr(LS, "git_info", lambda: dict(GIT_STUB))
    assert m.git_record() == GIT_STUB


def test_paths_inside_the_repository_are_relative():
    assert m._rel(REPO / "analysis" / "m4_fpr_slow.py") == "analysis/m4_fpr_slow.py"
    assert m._rel(REPO / "tests" / "fixtures" / "f.json") == "tests/fixtures/f.json"
    assert m._rel(Path.home() / "elsewhere" / "f.json") == "(outside the repository)/f.json"
    # the defaults (compared as paths, nothing under results/ is touched)
    assert m.EVAL_SUMMARY == REPO / "results" / "gates" / "m2-eval-scm" / "summary.json"
    assert m.OUT_ROOT == REPO / "results" / "m4-fpr-slow"


# loop_summary's lines carry the counts read here ----------------------------------------------------------------------
def test_counts_read_from_a_loop_summary_line_equal_the_records(tmp_path):
    """A loops.jsonl line that loop_summary writes from synthetic logs (loop_row, loop_line) carries the K read's
    n_accepted, n_accepted_false and n_accepted_unresolved, and read_counts returns them; they equal the accepted
    edits counted here from the records (attempts made by the read, a > 0, accepted; label false)."""
    loops = []
    for d, seed in ((0, 3), (1, 11)):
        spec = make_spec(None, draws=[d], max_attempts=24)
        recs, arrays, info = simulate(EDIT, spec, np.random.default_rng(seed))
        loops.append((spec, recs, arrays, info))
    write_run(tmp_path, "syn", loops)
    s = LS.summarise(["syn"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed",
                     ref_root=tmp_path / "ref-hpo")
    by_draw = {lp[0]["draw"]: lp for lp in loops}
    seen = 0
    for row in s["loops"]:
        ln = json.loads(json.dumps(LS.clean(LS.loop_line(row))))
        K = int(ln["K"])
        c, why = m.read_counts(ln, K)
        assert why is None
        recs = by_draw[ln["draw"]][1]
        acc = [r for r in LS.upto(recs, K) if r["a"] > 0 and r["accepted"]]
        assert c == {"accepted": len(acc), "false": sum(r["label"] is False for r in acc),
                     "unresolved": sum(r.get("label_status") == "unresolved" for r in acc),
                     "resolved": len(acc) - sum(r.get("label_status") == "unresolved" for r in acc)}
        seen += len(acc)
        assert m.setting_of(ln) == f"{ln['arm']}/{ln['disclosure']}/K{ln['K']}/{ln['proposer_label']}"
    assert seen > 0
