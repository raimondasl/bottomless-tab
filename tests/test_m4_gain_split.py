"""analysis/m4_gain_split.py (comment 94): the accepted edits' summed true gain split by label, on synthetic loop logs
and hand-edited copies of them only (no record of a real run is read):

- the split, counts and share on simulated F1 loops at n = 200 (K = 100, luna-flex label, namespace main), against a
  second computation written here from the records, and the share's replicates against a second two-stage draw;
- the identities it checks: Σ ΔT = T_0 − T_K, the line's counts, E2 and E2_SU;
- the refusals: a broken chain, a label that does not match ΔT, an unresolved or prefix-labelled accepted edit, a sum
  that does not telescope, counts or E2 that differ from the line, σ0 that differs from loop.json, another loop's
  records;
- the CLI: fixed stdout lines only, the three files, relative paths only.
"""

from __future__ import annotations

import copy
import json
import math
import re
import zlib

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as LS
from analysis import m4_fpr_slow as fs
from analysis import m4_gain_split as m
from synthetic_logs import EDIT, make_spec, simulate, write_run
from home_check import names_home

LUNA = {"label": "luna-flex", "kind": "scripted", "params": {"script": "e2e"}}
RUN = "syn-grid"


def _loops(seeds=((0, 3, 1.0), (1, 11, 0.7), (2, 5, 1.3), (3, 8, 0.9))):
    """Four loops with different σ0, so a pooled SU in place of each loop's own would show."""
    out = []
    for d, seed, sigma0 in seeds:
        spec = make_spec(LUNA, namespace="main", draws=[d], K=100, max_attempts=150)
        recs, arrays, info = simulate(EDIT, spec, np.random.default_rng(seed), run_id=RUN, sigma0=sigma0)
        out.append((spec, recs, arrays, info))
    return out


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """Four simulated loops written as a run, and their loops.jsonl lines as loop_summary writes them."""
    root = tmp_path_factory.mktemp("grid")
    loops = _loops()
    write_run(root, RUN, loops)
    s = LS.summarise([RUN], raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "ref-hpo")
    lines = [json.loads(json.dumps(LS.clean(LS.loop_line(r)))) for r in s["loops"]]
    return root, loops, lines


@pytest.fixture
def at200(monkeypatch):
    monkeypatch.setattr(fs, "NS", (200,))


def _loader(root):
    return lambda rid, lid: m.load_loop(root / "raw", rid, lid)


def test_the_synthetic_loops_are_of_r23s_setting(grid):
    _, loops, lines = grid
    assert {fs.setting_of(x) for x in lines} == {fs.ARM}
    assert {x["namespace"] for x in lines} == {"main"} and {x["n_val"] for x in lines} == {200}
    assert all(lp[0]["full_scoring"] == "all" for lp in loops)
    assert len({lp[3]["sigma0_ll"] for lp in loops}) == 4


def test_split_equals_a_second_computation_from_the_records(grid, at200):
    root, loops, lines = grid
    summary, digests = m.analyse(lines, _loader(root))
    (row,) = summary["rows"]
    imp_su = fal_su = 0.0
    n_imp = n_fal = 0
    for spec, recs, _, info in loops:
        su = info["sigma0_ll"] / math.sqrt(spec["n_val"])
        acc = [r for r in recs if r["a"] > 0 and r["accepted"] and r["k"] <= 100]
        for r in acc:
            assert r["label"] == (r["dT_ll"] > r["delta"])
        imp_su += sum(r["dT_ll"] for r in acc if r["label"]) / su
        fal_su += sum(r["dT_ll"] for r in acc if not r["label"]) / su
        n_imp += sum(bool(r["label"]) for r in acc)
        n_fal += sum(not r["label"] for r in acc)
    assert n_imp > 0 and n_fal > 0  # both classes occur, so the split is not trivial
    assert (row["improving"], row["false"], row["accepted"], row["loops"]) == (n_imp, n_fal, n_imp + n_fal, 4)
    assert row["gain_su"]["improving"] == pytest.approx(imp_su, abs=1e-9)
    assert row["gain_su"]["false"] == pytest.approx(fal_su, abs=1e-9)
    assert row["share_improving"]["point"] == pytest.approx(imp_su / (imp_su + fal_su), abs=1e-12)
    assert row["mean_gain_su_per_edit"]["false"] == pytest.approx(fal_su / n_fal, abs=1e-12)
    # the counts are R23's
    fr = [fs.read_counts(x)[0] for x in lines]
    assert (sum(c["resolved"] for c in fr), sum(c["false"] for c in fr)) == (row["accepted"], row["false"])
    # the mean per loop is the mean E2_SU of the lines
    e2 = [next(e for e in x["reads"] if e["K"] == 100)["E2_SU"] for x in lines]
    assert row["mean_gain_su_per_loop"] == pytest.approx(sum(e2) / len(e2), abs=1e-9)
    assert len(digests) == 4 and summary["exploratory"] is True
    assert summary["seed_strings"] == {"200": "20261016/gain-split/n200"}


def _draw(instances: list[str], B: int, parts: tuple) -> np.ndarray:
    """A second two-stage draw from the stream's definition: SeedSequence([20261016, crc32(part), ...]); instances
    with replacement in first-seen order, then each drawn instance's loops with replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(p.encode()) for p in parts)]))
    order = list(dict.fromkeys(instances))
    members = {i: [k for k, x in enumerate(instances) if x == i] for i in order}
    W = np.zeros((B, len(instances)))
    for b in range(B):
        if len(order) == 1:
            pick = rng.integers(0, len(instances), len(instances))
            np.add.at(W[b], pick, 1)
            continue
        for i in rng.integers(0, len(order), len(order)):
            mem = members[order[i]]
            np.add.at(W[b], [mem[j] for j in rng.integers(0, len(mem), len(mem))], 1)
    return W


def test_replicates_match_a_second_draw():
    units = [{"instance_id": f"i{k % 3}", "namespace": "main", "draw": k, "loop_id": f"L{k}",
              "gain_su_improving": float(k % 4 + 1), "gain_su_false": float((k % 3) - 0.5)} for k in range(9)]
    b = m.share_boot(units, 200, B=50)
    W = inf.stream_weights([u["instance_id"] for u in units], 50, ("gain-split", "n200"))
    num = np.array([u["gain_su_improving"] for u in units])
    den = num + np.array([u["gain_su_false"] for u in units])
    assert np.allclose(b.reps, (W @ num) / (W @ den), equal_nan=True)
    W2 = _draw([u["instance_id"] for u in units], 50, ("gain-split", "n200"))
    assert np.array_equal(W, W2)
    assert m.seed_string(2000) == "20261016/gain-split/n2000"


# refusals ---------------------------------------------------------------------------------------------------------------
def _one(grid):
    root, loops, lines = grid
    lg = m.load_loop(root / "raw", RUN, lines[0]["loop_id"])
    return copy.deepcopy(lines[0]), copy.deepcopy(lg)


def _acc(lg):
    return [r for r in lg.records if r["a"] > 0 and r["accepted"] and r["k"] <= 100]


def test_one_loop_passes_unchanged(grid):
    line, lg = _one(grid)
    u = m.loop_split(line, lg)
    assert u["accepted"] == len(_acc(lg))


@pytest.mark.parametrize("damage, why", [
    (lambda line, lg: _acc(lg)[-1].update(parent_attempt=0), "one chain"),
    (lambda line, lg: _acc(lg)[0].update(label=not _acc(lg)[0]["label"]), "label or dT_full"),
    (lambda line, lg: _acc(lg)[0].update(label_status="unresolved"), "resolved and labelled"),
    (lambda line, lg: _acc(lg)[0].update(label_rows=10), "full-set"),
    (lambda line, lg: _acc(lg)[0].update(dT_full=_acc(lg)[0]["dT_ll"] + 1e-6), "label or dT_full"),
    (lambda line, lg: line.update(sigma0_ll=line["sigma0_ll"] * 2), "σ0_ll"),
    (lambda line, lg: next(e for e in line["reads"] if e["K"] == 100).update(n_accepted_false=-1), "counts"),
    (lambda line, lg: next(e for e in line["reads"] if e["K"] == 100).update(E2=1.0), "E2 is not"),
    (lambda line, lg: next(e for e in line["reads"] if e["K"] == 100).update(E2_SU=1e3), "E2_SU"),
    (lambda line, lg: line.update(loop_id="other"), "another loop"),
    (lambda line, lg: lg.records.pop(1), "not numbered"),
    (lambda line, lg: next(e for e in line["reads"] if e["K"] == 100).update(incumbent=0), "is not the line's"),
    (lambda line, lg: _acc(lg)[0].update(dT_ll=float("nan")), "full-set"),
    (lambda line, lg: _acc(lg)[0].update(delta=float("inf")), "full-set"),
    (lambda line, lg: line.update(n_val=2000), "line's n"),
])
def test_refusals(grid, damage, why):
    line, lg = _one(grid)
    damage(line, lg)
    with pytest.raises(m.Refused, match=why):
        m.loop_split(line, lg)


def test_a_sum_that_does_not_telescope_refuses(grid):
    """Shift one accepted edit's ΔT and its δ together (the label and the chain stay as they were): the sum no
    longer equals T_0 − T_K."""
    line, lg = _one(grid)
    r = _acc(lg)[0]
    r.update(dT_ll=r["dT_ll"] + 1e-6, delta=r["delta"] + 1e-6)
    r.pop("dT_full", None)
    with pytest.raises(m.Refused, match="do not sum"):
        m.loop_split(line, lg)


# the CLI ----------------------------------------------------------------------------------------------------------------
def test_cli_writes_three_files_and_prints_fixed_lines(grid, at200, tmp_path, monkeypatch, capsys):
    root, _, lines = grid
    lf = tmp_path / "loops.jsonl"
    lf.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    monkeypatch.setattr(m.fs, "git_record", lambda: {"commit": "0" * 40, "dirty_tracked": False,
                                                     "untracked_code": False})
    out = tmp_path / "out"
    rc = m.main(["--run-id", "syn-split", "--loops", str(lf), "--raw-root", str(root / "raw"), "--out", str(out),
                 "--fpr-summary", str(tmp_path / "absent.json")])
    assert rc == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("read 4 lines from ") and printed[1] == "read the raw records of 4 loops"
    assert all(re.fullmatch(r"wrote .+ sha256 [0-9a-f]{64}", x) for x in printed[2:]) and len(printed) == 5
    for name in m.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert "\r\n" not in text and "Users" not in text and not names_home(text)
        assert not re.search(r"[A-Za-z]:[\\/]", text)  # no drive path, escaped in JSON or not
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["raw_records"]["loops"] == 4 and meta["exploratory"] is True
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["cross_check"]["status"] == "absent"
    # a second run into the same folder refuses
    rc = m.main(["--run-id", "syn-split", "--loops", str(lf), "--raw-root", str(root / "raw"), "--out", str(out)])
    assert rc == 2


def test_cross_check_compares_counts(tmp_path):
    rows = [{"n_val": 200, "accepted": 10, "false": 7}]
    p = tmp_path / "fpr.json"
    p.write_text(json.dumps({"rows": [{"n_val": 200, "accepted_resolved": 10, "false": 7}]}), encoding="utf-8")
    cc, rec = m.cross_check(rows, p, check_git=False)
    assert cc["status"] == "compared" and cc["rows"][0]["agree"] is True and rec["role"] == "fpr_summary"
    p.write_text(json.dumps({"rows": [{"n_val": 200, "accepted_resolved": 10, "false": 6}]}), encoding="utf-8")
    assert m.cross_check(rows, p, check_git=False)[0]["rows"][0]["agree"] is False


def test_undefined_replicates_are_dropped_and_counted():
    """A replicate that draws mostly the instances whose loops lost true gain has Σ true gain ≤ 0: it is dropped from
    the interval and counted."""
    units = [{"instance_id": f"i{k}", "namespace": "main", "draw": 0, "loop_id": f"L{k}",
              "improving": 1, "false": 1, "gain_su_improving": g, "gain_su_false": f, "gain_nats_improving": g,
              "gain_nats_false": f} for k, (g, f) in enumerate(((13.0, 0.0), (0.0, -6.0), (0.0, -6.0)))]
    s = m.row_at(units, 200, {}, B=200)["share_improving"]
    assert s["point"] == pytest.approx(13.0) and 0 < s["undefined"] < 200
    assert s["ci95"][0] is not None and s["se"] is not None
