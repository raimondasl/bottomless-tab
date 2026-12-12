"""analysis/offline_online.py (R26: the offline per-edit approximation against the online result;
decisions.md:9439-9448), on synthetic fixtures only (no loop record of a real run is read):

- a hand-built three-cell comparison whose D is checked by hand, and its replicates against a second implementation of
  the two-stage bootstrap written here (interface 6.1-6.2's generator and draw order) in exact rational arithmetic;
- the seed strings and their streams;
- a shared cell whose greedy loop is outside the loop sample is left out of both sides (and an offline edit of such a
  loop is refused);
- the same multiplicities weight both sides (equal sides give D_b = 0 exactly), and permuting the rows' order leaves
  the replicates unchanged;
- a zero denominator in a replicate gives NaN, counted, the interval over the defined replicates; no point when the
  full sample has a zero denominator;
- a real data namespace under seed namespace "scm" (and an SCM one under "real") is refused;
- the plan of six comparisons and its refusals; a malformed row's counts kept out of a refusal's detail;
- a selection's fingerprint in meta.json (its loops' keys and lines sha256);
- end to end on ``tests/gate_fakes.py``'s ``source_run`` records (the harness's own records on the fake sandbox) with
  a synthetic gated run, through ``g3_runner.edit_table`` and ``gates.evaluate.matched_points``;
- the command end to end on ``analysis/g3_synth.py``'s small profile, against a second implementation from the raw
  files (records, the copies' result rows, the design grid's loop sample); its console, outputs, privacy (all five of
  the screen's lines on every output, the user-name line exercised), refusals (a real design config other than the
  spec's included) and stops.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_runner as gr
from analysis import inference as inf
from analysis import offline_online as oo
from analysis import online_fpr as ofpr

REPO = Path(__file__).resolve().parents[1]
SEED = 20261016
B = 2000
GATED = {"arm": "F1-fresh-seed", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}
GREEDY = {"arm": "F1", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}


# a second implementation of the bootstrap (interface 6.1-6.2), written here -----------------------------------------
def ref_rng(parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, *[zlib.crc32(str(p).encode("utf-8")) for p in parts]]))


def ref_W(unit_instance, nB: int, parts) -> np.ndarray:
    """Groups by instance in first appearance; per replicate the groups drawn (all, when one), then each drawn group's
    units."""
    groups: dict = {}
    for i, lab in enumerate(unit_instance):
        groups.setdefault(lab, []).append(i)
    gl = list(groups.values())
    G = ref_rng(parts)
    W = np.zeros((nB, len(unit_instance)))
    for b in range(nB):
        drawn = gl if len(gl) == 1 else [gl[j] for j in G.integers(0, len(gl), len(gl))]
        for grp in drawn:
            for j in G.integers(0, len(grp), len(grp)):
                W[b, grp[j]] += 1
    return W


def ref_D(W: np.ndarray, f_on, r_on, f_off, a_off) -> list:
    """Per replicate, D_b in exact rational arithmetic (None when a denominator is 0)."""
    out = []
    for w in W:
        w = [int(x) for x in w]
        ro, ao = sum(a * b for a, b in zip(w, r_on)), sum(a * b for a, b in zip(w, a_off))
        if ro == 0 or ao == 0:
            out.append(None)
        else:
            out.append(Fraction(sum(a * b for a, b in zip(w, f_on)), ro)
                       - Fraction(sum(a * Fraction(b) for a, b in zip(w, f_off)), ao))
    return out


def ref_quantile(x: np.ndarray, q: float) -> float:
    s = np.sort(x)
    h = (s.size - 1) * q
    i = int(math.floor(h))
    lo, hi = s[i], s[min(i + 1, s.size - 1)]
    return float(lo + (h - i) * (hi - lo))


def parts_of(ns: str, gate: str, n: int) -> tuple:
    return ("inference", "offline-online", ns, gate, f"n{n}")


# hand-built rows and points ---------------------------------------------------------------------------------------
def row(setting: dict, inst: str, draw: int, counts: tuple[int, int, int], *, n: int = 200, ns: str = "main",
        run_id: str = "r") -> dict:
    acc, res, false = counts
    return {**setting, "run_id": run_id, "loop_id": f"{setting['arm']}-{inst}-d{draw}-n{n}", "namespace": ns,
            "instance_id": inst, "draw": draw, "n_val": n, "K": 100, "done": True, "n_accepted": acc,
            "n_resolved": res, "n_false": false}


def gl(inst: str, draw: int, n: int = 200) -> str:
    return f"F1-{inst}-d{draw}-n{n}"


def points(edits, gate: str = "fresh_seed", ns: str = "main") -> dict:
    """matched_points' fields this module reads: per edit its loop, the gate's acceptance and the label."""
    return {"gate": gate, "loop": np.array([e[0] for e in edits], dtype=object),
            "accept_gate": np.array([float(e[1]) for e in edits], np.float64),
            "label": np.array([bool(e[2]) for e in edits], bool),
            "namespace": np.array([ns] * len(edits), dtype=object)}


# the hand-built three cells: online (n_false, n_resolved) and offline (Σ acc·(1 − label), Σ acc) per cell
#   (i1, 0): online 1 / 4; offline edits (1, 0), (1, 1), (0, 0) -> 1 / 2
#   (i1, 1): online 0 / 2; offline edit (1, 1) -> 0 / 1
#   (i2, 0): online 2 / 3; offline edits (1, 0), (1, 0), (1, 1) -> 2 / 3
# FPR_online = 3 / 9, FPR_offline = 3 / 6, D = 1/3 - 1/2 = -1/6
def three_cells():
    gated = [row(GATED, "i1", 0, (5, 4, 1)), row(GATED, "i1", 1, (2, 2, 0)), row(GATED, "i2", 0, (3, 3, 2)),
             row(GATED, "i3", 0, (1, 1, 1))]  # (i3, 0): gated only
    greedy = [row(GREEDY, "i1", 0, (3, 3, 0)), row(GREEDY, "i1", 1, (1, 1, 0)), row(GREEDY, "i2", 0, (3, 3, 0)),
              row(GREEDY, "i2", 1, (2, 2, 2))]  # (i2, 1): greedy only
    pts = points([(gl("i1", 0), 1, 0), (gl("i1", 0), 1, 1), (gl("i1", 0), 0, 0), (gl("i1", 1), 1, 1),
                  (gl("i2", 0), 1, 0), (gl("i2", 0), 1, 0), (gl("i2", 0), 1, 1), (gl("i2", 1), 1, 0)])
    sample = [gl("i1", 0), gl("i1", 1), gl("i2", 0), gl("i2", 1)]
    return gated, greedy, pts, sample


def test_a_hand_built_three_cell_comparison_checked_by_hand():
    gated, greedy, pts, sample = three_cells()
    res = oo.comparison(gated, greedy, pts, sample, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    assert res["FPR_online"] == pytest.approx(1 / 3, abs=1e-15)
    assert res["FPR_offline"] == pytest.approx(1 / 2, abs=1e-15)
    assert res["D"] == pytest.approx(-1 / 6, abs=1e-15)
    assert res["FPR_online_all_shared"] == pytest.approx(1 / 3, abs=1e-15)  # every shared cell is in the sample
    assert res["counts"] == {"cells_used": 3, "shared_cells": 3, "shared_cells_outside_sample": 0, "only_gated": 1,
                             "only_greedy": 1, "gated_loops": 3, "greedy_loops": 3, "gated_loops_at_n": 4,
                             "greedy_loops_at_n": 4, "instances": 2, "resolved_accepted_edits_online": 9,
                             "resolved_accepted_edits_online_all_shared": 9, "offline_matched_edits": 7,
                             "offline_accepts": 6}
    assert res["role"] == "descriptive; outside Holm and BH; no p-value" and res["B"] == B
    # the replicates against the second implementation, cells ordered (instance, namespace, draw)
    W = ref_W(["i1", "i1", "i2"], B, parts_of("scm", "fresh-seed", 200))
    assert np.array_equal(res["_W"], W)
    want = ref_D(W, [1, 0, 2], [4, 2, 3], [1, 0, 2], [2, 1, 3])
    got = res["_reps"]
    assert [x is None for x in want] == list(np.isnan(got))
    assert all(abs(float(w) - g) <= 1e-12 for w, g in zip(want, got) if w is not None)
    ok = np.array([float(w) for w in want if w is not None])
    assert res["ci95"] == pytest.approx([ref_quantile(ok, 0.025), ref_quantile(ok, 0.975)], abs=1e-12)
    assert res["undefined"] == sum(w is None for w in want) and res["defined"] == B - res["undefined"]
    assert res["undefined_share"] == res["undefined"] / B


def test_the_seed_strings_and_their_streams():
    gated, greedy, pts, sample = three_cells()
    seen = []
    for ns, gate, n in (("scm", "fresh-seed", 200), ("scm", "train-cv", 2000), ("real", "train-cv", 200)):
        ev_gate = {"fresh-seed": "fresh_seed", "train-cv": "train_cv"}[gate]
        nsd = "main" if ns == "scm" else "real"
        rs = [{**r, "namespace": nsd, "n_val": n, "loop_id": r["loop_id"].replace("n200", f"n{n}")} for r in gated]
        gs = [{**r, "namespace": nsd, "n_val": n, "loop_id": r["loop_id"].replace("n200", f"n{n}")} for r in greedy]
        p = points([(lid.replace("n200", f"n{n}"), a, y) for lid, a, y in zip(pts["loop"], pts["accept_gate"],
                                                                                pts["label"])], ev_gate, nsd)
        res = oo.comparison(rs, gs, p, [s.replace("n200", f"n{n}") for s in sample], seed_namespace=ns, gate=gate,
                            n=n, B=B)
        assert res["seed_string"] == f"20261016/inference/offline-online/{ns}/{gate}/n{n}"
        assert res["seed_string"] == oo.seed_string(ns, gate, n)
        assert np.array_equal(res["_W"], ref_W(["i1", "i1", "i2"], B, parts_of(ns, gate, n)))
        seen.append(res["_W"])
    assert not np.array_equal(seen[0], seen[1]) and not np.array_equal(seen[1], seen[2])  # one stream each


def test_a_cell_whose_greedy_loop_is_outside_the_sample_is_left_out_of_both_sides():
    gated, greedy, pts, sample = three_cells()
    gated = gated + [row(GATED, "i2", 1, (4, 4, 4))]  # now (i2, 1) is shared, its greedy loop outside the sample
    pts_in = points([e for e in zip(pts["loop"], pts["accept_gate"], pts["label"]) if e[0] != gl("i2", 1)])
    sample_in = [s for s in sample if s != gl("i2", 1)]
    res = oo.comparison(gated, greedy, pts_in, sample_in, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    ref = oo.comparison(*three_cells()[:2], pts_in, sample_in, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    assert res["D"] == ref["D"] == pytest.approx(-1 / 6, abs=1e-15)
    assert np.array_equal(res["_reps"], ref["_reps"], equal_nan=True)  # same cells used, same draws
    assert res["FPR_online_all_shared"] == pytest.approx(7 / 13, abs=1e-15)  # the outside cell counts here only
    c = res["counts"]
    assert (c["cells_used"], c["shared_cells"], c["shared_cells_outside_sample"], c["only_greedy"]) == (3, 4, 1, 0)
    assert c["resolved_accepted_edits_online"] == 9 and c["resolved_accepted_edits_online_all_shared"] == 13
    assert c["offline_matched_edits"] == 7
    # a sampled gate's point on a loop outside the sample is refused
    with pytest.raises(oo.Refused, match="outside the loop sample"):
        oo.comparison(gated, greedy, pts, sample_in, seed_namespace="scm", gate="fresh-seed", n=200, B=B)


def test_the_same_multiplicities_weight_both_sides_and_row_order_does_not_matter():
    gated, greedy, _, sample = three_cells()
    # offline sums equal to the online counts cell by cell: (1, 4), (0, 2), (2, 3)
    same = points([(gl("i1", 0), 1, 0), (gl("i1", 0), 1, 1), (gl("i1", 0), 1, 1), (gl("i1", 0), 1, 1),
                   (gl("i1", 1), 1, 1), (gl("i1", 1), 1, 1),
                   (gl("i2", 0), 1, 0), (gl("i2", 0), 1, 0), (gl("i2", 0), 1, 1)])
    res = oo.comparison(gated, greedy, same, sample, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    assert res["D"] == 0.0
    defined = res["_reps"][~np.isnan(res["_reps"])]
    assert defined.size == B and np.all(defined == 0.0)  # one W for both sides: every replicate exactly 0
    # permuting the rows and the points leaves the replicates unchanged, bit for bit
    _, _, pts, _ = three_cells()
    a = oo.comparison(gated, greedy, pts, sample, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    perm = [3, 1, 6, 0, 7, 2, 5, 4]
    p2 = {k: (v[perm] if isinstance(v, np.ndarray) else v) for k, v in pts.items()}
    b = oo.comparison(gated[::-1], [greedy[i] for i in (2, 0, 3, 1)], p2, sample[::-1], seed_namespace="scm",
                      gate="fresh-seed", n=200, B=B)
    assert np.array_equal(a["_reps"], b["_reps"], equal_nan=True) and np.array_equal(a["_W"], b["_W"])
    assert a["D"] == b["D"] and a["ci95"] == b["ci95"]
    # the same cells given to agreement in another order: the same W columns for the same cells
    cells = [{"namespace": "main", "instance_id": i, "draw": d, "n_false": f, "n_resolved": r, "acc_false": af,
              "acc": ac} for i, d, f, r, af, ac in (("i2", 0, 2, 3, 2, 3), ("i1", 1, 0, 2, 0, 1),
                                                     ("i1", 0, 1, 4, 1, 2))]
    c1 = oo.agreement(cells, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    c2 = oo.agreement(cells[::-1], seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    assert np.array_equal(c1["_reps"], c2["_reps"], equal_nan=True)
    assert np.array_equal(c1["_reps"], a["_reps"], equal_nan=True)


def test_a_zero_denominator_gives_nan_and_is_counted():
    # (i1, 0): no resolved online edit; (i2, 0): no offline accept. A replicate drawing one instance only is undefined.
    gated = [row(GATED, "i1", 0, (1, 0, 0)), row(GATED, "i2", 0, (2, 2, 1))]
    greedy = [row(GREEDY, "i1", 0, (1, 1, 0)), row(GREEDY, "i2", 0, (1, 1, 0))]
    pts = points([(gl("i1", 0), 1, 0), (gl("i2", 0), 0, 1)])
    res = oo.comparison(gated, greedy, pts, [gl("i1", 0), gl("i2", 0)], seed_namespace="scm", gate="fresh-seed",
                        n=200, B=B)
    assert res["FPR_online"] == 0.5 and res["FPR_offline"] == 1.0 and res["D"] == -0.5
    W = ref_W(["i1", "i2"], B, parts_of("scm", "fresh-seed", 200))
    undefined = int(((W[:, 0] == 0) | (W[:, 1] == 0)).sum())
    assert 0 < undefined < B
    assert res["undefined"] == undefined == int(np.isnan(res["_reps"]).sum())
    assert res["undefined_share"] == undefined / B and res["defined"] == B - undefined
    assert np.all(res["_reps"][~np.isnan(res["_reps"])] == -0.5) and res["ci95"] == [-0.5, -0.5]
    # no point when the full sample's denominator is 0; every replicate undefined; no interval
    none = oo.comparison([row(GATED, "i1", 0, (1, 0, 0))], [row(GREEDY, "i1", 0, (1, 1, 0))],
                         points([(gl("i1", 0), 1, 0)]), [gl("i1", 0)], seed_namespace="scm", gate="fresh-seed",
                         n=200, B=B)
    assert none["D"] is None and none["FPR_online"] is None and none["FPR_offline"] == 1.0  # label 0: a false edit
    assert none["undefined"] == B and none["undefined_share"] == 1.0 and none["ci95"] == [None, None]
    empty = oo.comparison([], [], points([], "train_cv"), [], seed_namespace="real", gate="train-cv", n=200, B=B)
    assert empty["D"] is None and empty["undefined_share"] == 1.0 and empty["counts"]["cells_used"] == 0


def test_a_real_namespace_under_seed_scm_is_refused():
    gated, greedy, pts, sample = three_cells()
    real = [{**r, "namespace": "real"} for r in gated], [{**r, "namespace": "real"} for r in greedy]
    with pytest.raises(oo.Refused, match="data namespace 'real' under seed namespace 'scm'"):
        oo.comparison(*real, points([], ns="real"), sample, seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    with pytest.raises(oo.Refused, match="data namespace 'main' under seed namespace 'real'"):
        oo.comparison(gated, greedy, pts, sample, seed_namespace="real", gate="fresh-seed", n=200, B=B)
    with pytest.raises(oo.Refused, match="data namespace 'real' under seed namespace 'scm'"):
        oo.comparison(gated, greedy, {**pts, "namespace": np.array(["real"] * 8, dtype=object)}, sample,
                      seed_namespace="scm", gate="fresh-seed", n=200, B=B)
    with pytest.raises(oo.Refused, match="data namespace 'real' under seed namespace 'scm'"):
        oo.agreement([{"namespace": "real", "instance_id": "d", "draw": 0, "n_false": 0, "n_resolved": 1,
                       "acc_false": 0, "acc": 1}], seed_namespace="scm", gate="fresh-seed", n=200)
    with pytest.raises(oo.Refused, match="seed_namespace"):
        oo.agreement([], seed_namespace="bottomless", gate="fresh-seed", n=200)


def test_the_other_refusals_of_a_comparison():
    gated, greedy, pts, sample = three_cells()
    kw = {"seed_namespace": "scm", "gate": "fresh-seed", "n": 200, "B": B}
    with pytest.raises(oo.Refused, match="points are of gate 'train_cv'"):
        oo.comparison(gated, greedy, {**pts, "gate": "train_cv"}, sample, **kw)
    with pytest.raises(oo.Refused, match="read at K|takes reads"):
        oo.comparison([{**gated[0], "K": 30}], greedy, pts, sample, **kw)
    with pytest.raises(oo.Refused, match="takes reads"):
        oo.comparison([{**gated[0], "n_val": 2000}], greedy, pts, sample, **kw)
    with pytest.raises(oo.Refused, match="n_false <= n_resolved"):
        oo.comparison([{**gated[0], "n_false": 5}], greedy, pts, sample, **kw)
    # a malformed row's counts stay out of the refusal's detail (errors.txt may be read before the screen)
    with pytest.raises(oo.Refused, match="n_resolved <= n_accepted fails") as e:
        oo.comparison([{**gated[0], "n_accepted": 7777, "n_resolved": 8888, "n_false": 6666}], greedy, pts, sample,
                      **kw)
    assert not any(v in str(e.value) for v in ("7777", "8888", "6666"))
    with pytest.raises(oo.Refused, match=r"n_false is not a non-negative integer \(a float") as e:
        oo.comparison([{**gated[0], "n_false": 3.25}], greedy, pts, sample, **kw)
    assert "3.25" not in str(e.value)
    with pytest.raises(oo.Refused, match="not done"):
        oo.comparison([{**gated[0], "done": False}], greedy, pts, sample, **kw)
    with pytest.raises(oo.Refused, match="two loops"):
        oo.comparison(gated + [gated[0]], greedy, pts, sample, **kw)
    with pytest.raises(oo.Refused, match="gate is one of"):
        oo.comparison(gated, greedy, pts, sample, **{**kw, "gate": "occam"})


# the plan -----------------------------------------------------------------------------------------------------------
def _sels(arm1="F1-train-cv", arm2="F1-fresh-seed", r1="F1-fresh-seed", r2="F1-train-cv"):
    return {"online_rank1": {"arm": arm1}, "online_rank2": {"arm": arm2}, "real_online_rank1": {"arm": r1},
            "real_online_rank2": {"arm": r2}}


def test_the_plan_is_six_comparisons_in_the_gated_arms_order():
    steps = oo.plan({"selections": _sels(), "gated_arms": ["F1-train-cv", "F1-fresh-seed"]})
    assert [(p["arm"], p["place"], p["n"]) for p in steps] == [
        ("F1-fresh-seed", "scm", 200), ("F1-fresh-seed", "scm", 2000), ("F1-fresh-seed", "real", 200),
        ("F1-train-cv", "scm", 200), ("F1-train-cv", "scm", 2000), ("F1-train-cv", "real", 200)]
    assert [p["selection"] for p in steps] == ["online_rank2", "online_rank2", "real_online_rank1", "online_rank1",
                                               "online_rank1", "real_online_rank2"]
    assert [p["partner"] for p in steps] == ["luna", "luna", "real_greedy"] * 2
    assert [p["evaluator_gate"] for p in steps] == ["fresh_seed"] * 3 + ["train_cv"] * 3
    assert [p["gate"] for p in steps] == ["fresh-seed"] * 3 + ["train-cv"] * 3
    with pytest.raises(oo.Refused, match="0 scm online selections have it"):
        oo.plan({"selections": _sels(arm2="F1-train-cv"), "gated_arms": ["F1-train-cv", "F1-fresh-seed"]})
    with pytest.raises(oo.Refused, match="gated_arms"):
        oo.plan({"selections": _sels(), "gated_arms": ["F1-train-cv", "G-split"]})


def test_a_selections_record_is_its_loops_keys_and_lines_sha256():
    from types import SimpleNamespace

    lines = [{"run_id": "r2", "loop_id": "a", "done": True, "x": 1}, {"run_id": "r1", "loop_id": "b", "done": True},
             {"run_id": "r1", "loop_id": "a", "done": True, "y": [2, 3]}]
    rec = oo.selection_record(SimpleNamespace(lines=lines))
    keys = "r1/a\nr1/b\nr2/a"
    canon = "\n".join(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                      for x in (lines[2], lines[1], lines[0]))
    assert rec == {"loops": 3, "keys_sha256": hashlib.sha256(keys.encode()).hexdigest(),
                   "lines_sha256": hashlib.sha256(canon.encode()).hexdigest()}
    assert oo.selection_record(SimpleNamespace(lines=lines[::-1])) == rec  # the lines' order does not matter
    changed = oo.selection_record(SimpleNamespace(lines=[{**lines[0], "x": 2}, *lines[1:]]))
    assert changed["keys_sha256"] == rec["keys_sha256"] and changed["lines_sha256"] != rec["lines_sha256"]


def test_the_frozen_analysis_files_are_unchanged():
    for path, sha in gr.FROZEN_FILES_SHA256.items():
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha, path


# end to end on the harness's own records (tests/gate_fakes.py source_run) with a synthetic gated run --------------
@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    from gate_fakes import source_run

    return source_run(tmp_path_factory.mktemp("oo-src"), loop_data)


def _rec(a, k, *, accepted=True, label=None, label_status=None, status="valid") -> dict:
    return {"a": a, "k": k, "status": status, "accepted": accepted, "label": label, "label_status": label_status}


# the synthetic gated run: per n, its records (counted as counts_rows counts them: online_fpr.loop_row at K = 100)
GATED_RECS = {200: [_rec(0, 0), _rec(1, 1, label=True, label_status="resolved"),
                    _rec(2, 2, label=False, label_status="resolved"), _rec(3, 3, accepted=False),
                    _rec(4, 4, label=False, label_status="resolved"), _rec(5, 5, label=None, label_status="pending")],
              2000: [_rec(0, 0), _rec(1, 1, label=True, label_status="resolved"),
                     _rec(2, 2, status="train_error", label=False, label_status="resolved"),
                     _rec(3, 3, label=False, label_status="resolved")]}
GATED_COUNTS = {200: (2, 3), 2000: (1, 2)}  # (n_false, n_resolved)


def _loop_row(spec, run_id: str, arm: str | None = None, loop_id: str | None = None) -> dict:
    return {"run_id": run_id, "loop_id": loop_id or spec.loop_id, "namespace": spec.namespace,
            "instance_id": spec.instance_id, "draw": int(spec.draw), "n_val": int(spec.n_val), "arm": arm or spec.arm,
            "disclosure": spec.disclosure, "loop_K": int(spec.K), "proposer_label": spec.proposer.label, "K": 100,
            "done": True}


def test_end_to_end_on_harness_records_with_a_synthetic_gated_run(kit, tmp_path):
    from gate_fakes import FIXTURE_SCOPE, SAMPLE_SEED
    from gates import evaluate as gev
    from gates.scores import GateSettings

    s = gev.EvalSettings(bootstrap=40, chunk=20, **FIXTURE_SCOPE)
    designed = gr.pf.designed_edit_sets(kit.roots.raw, [kit.run_id], [kit.design], settings=s, sample_seed=SAMPLE_SEED)
    sample = designed["loop_sample"]
    assert sorted(sample) == sorted(sp.loop_id for sp in kit.specs)  # the fixture's two loops are the sample
    # fresh-seed replay's result rows on the sample's edits: accepted unless its attempt index is divisible by 3
    keys = designed["strata"]["pooled"]["sample"]
    accept = {(lid, a): a % 3 != 0 for lid, a in keys}
    res_file = tmp_path / "m2-fresh-seed" / "results.jsonl"
    res_file.parent.mkdir(parents=True)
    res_file.write_text("".join(json.dumps({"gate": "fresh_seed", "loop_id": lid, "a": a, "score": 0.01 * a,
                                            "accept": accept[(lid, a)], "extra_fits": 1.0, "extra_llm_calls": 0.0,
                                            "extra_usd": 0.0, "extra_cpu_seconds": 1.0}) + "\n"
                                for lid, a in keys), encoding="utf-8")
    version = {"expected_settings": s.to_json(), "gate_settings": GateSettings().to_json()}
    tab, s2 = gr.edit_table([kit.run_id], kit.roots.raw, [res_file], version, prereg_version=gr.AMENDED_PREREG,
                            check_git=True)
    masks = gev.strata_masks(tab, s2)
    for spec in kit.specs:
        n = int(spec.n_val)
        recs = kit.records(spec)
        greedy = ofpr.loop_row(_loop_row(spec, kit.run_id), recs, 100)
        gated = ofpr.loop_row(_loop_row(spec, "m3-synthetic-gated", "F1-fresh-seed", f"{spec.loop_id}-gated"),
                              GATED_RECS[n], 100)
        assert (gated["n_false"], gated["n_resolved"]) == GATED_COUNTS[n]
        pts = gev.matched_points(tab, masks[f"n={n}"], "fresh_seed", s2)
        res = oo.comparison([gated], [greedy], pts, sample, seed_namespace="scm", gate="fresh-seed", n=n, B=B)
        # the offline side from the harness's records and the result rows, by hand: the resolved accepted edits
        edits = [r for r in recs if r["a"] > 0 and r["status"] == "valid" and r.get("accepted") is True
                 and r.get("label_status") == "resolved" and r.get("label") is not None and r.get("dT_ll") is not None]
        assert edits, "the fixture's loop has resolved accepted edits"
        acc = [float(accept[(spec.loop_id, r["a"])]) for r in edits]
        fpr_off = sum(x * (1 - bool(r["label"])) for x, r in zip(acc, edits)) / sum(acc)
        fpr_on = GATED_COUNTS[n][0] / GATED_COUNTS[n][1]
        assert res["FPR_offline"] == pytest.approx(fpr_off, abs=1e-15)
        assert res["FPR_online"] == pytest.approx(fpr_on, abs=1e-15)
        assert res["D"] == pytest.approx(fpr_on - fpr_off, abs=1e-15)
        assert res["counts"]["offline_matched_edits"] == len(edits) and res["counts"]["offline_accepts"] == sum(acc)
        assert res["counts"]["cells_used"] == 1
        assert res["counts"]["resolved_accepted_edits_online"] == GATED_COUNTS[n][1]
        # one instance, one cell: every replicate draws it once
        assert np.all(res["_reps"] == res["D"]) and res["ci95"] == pytest.approx([res["D"], res["D"]], abs=1e-15)
        assert res["seed_string"] == f"20261016/inference/offline-online/scm/fresh-seed/n{n}"
        # the loop sample without this loop: its sampled-gate points are refused
        with pytest.raises(oo.Refused, match="outside the loop sample"):
            oo.comparison([gated], [greedy], pts, [x for x in sample if x != spec.loop_id], seed_namespace="scm",
                          gate="fresh-seed", n=n, B=B)
        # the same records under seed namespace "real" are refused (the fixture's loops are SCM pilot loops)
        with pytest.raises(oo.Refused, match="under seed namespace 'real'"):
            oo.comparison([gated], [greedy], pts, sample, seed_namespace="real", gate="fresh-seed", n=n, B=B)


# the command end to end on g3_synth's small profile ---------------------------------------------------------------
B_SYN = 60
SYN_ARMS = {"gated-x": "fresh-seed", "gated-y": "train-cv"}  # g3_synth's made-up gated arm names
SYN_REAL_CONFIG = "configs/m3-real-greedy.json"  # g3_synth's small profile: the real config under its root


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    from analysis import g3_synth as gs

    root = tmp_path_factory.mktemp("oo-synth") / "root"
    gs.generate(root, profile="small", B=B_SYN)
    return root


@pytest.fixture
def syn_env(synth, monkeypatch):
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", B_SYN)  # the synthetic exports' B counts as the primary count
    monkeypatch.setattr(oo, "ARM_GATES", dict(SYN_ARMS))
    monkeypatch.setattr(oo, "CONFIG_ROOTS", (synth,))
    monkeypatch.setattr(oo, "REAL_DESIGN_CONFIG", SYN_REAL_CONFIG)
    return synth


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _args(root: Path, out: Path, **over) -> list[str]:
    a = {"--run-id": "m4-offline-online-test", "--prereg-version": gr.AMENDED_PREREG,
         "--runlist": str(root / "runlist.json"), "--runlist-sha256": _sha(root / "runlist.json"),
         "--real-eval": str(root / "real_eval.json"), "--real-eval-sha256": _sha(root / "real_eval.json"),
         "--scm-eval-out": str(root / "eval-scm" / "out"), "--scm-replicates": str(root / "eval-scm" / "replicates"),
         "--real-eval-out": str(root / "eval-real" / "out"),
         "--real-replicates": str(root / "eval-real" / "replicates"), "--raw-root": str(root / "raw"),
         "--committed-root": str(root / "committed"), "--copies-root": str(root / "copies"), "--out": str(out)}
    a.update(over)
    return [x for k, v in a.items() if v is not None for x in (k, v)]


def _raw(root: Path, run: str) -> list[tuple[str, dict, dict, list[dict]]]:
    """Each loop of a run's raw folder: its folder name (its loop id), spec.json, loop.json and records."""
    out = []
    for d in sorted((root / "raw" / run / "loops").iterdir()):
        spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
        info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
        recs = [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        out.append((d.name, spec, info, recs))
    return out


def _online(recs) -> tuple[int, int]:
    """(n_false, n_resolved) of a loop's accepted edits by the read at K = 100, from its records."""
    e = [r for r in recs if r["a"] > 0 and r["k"] <= 100 and r["status"] == "valid" and r.get("accepted") is True
         and r.get("label_status") == "resolved" and isinstance(r.get("label"), bool)]
    return sum(r["label"] is False for r in e), len(e)


def _reference(root: Path, arm: str, gate: str, ns: str, n: int) -> dict:
    """A second implementation of one comparison from the raw files: the loops' records, the copies' result rows and
    the design grid's loop sample (gates.common.loop_sample on the design config)."""
    from gates import common
    from gates import evaluate as gev

    online_run, greedy_run, cfg, rows_file, seed = (
        ("m3-online-confirmation", "m2-f1-grid", "configs/m2-f1-grid.json", f"m2-{gate}/results.jsonl",
         common.LOOP_SAMPLE_SEED) if ns == "scm" else
        ("m3-real-online", "m3-real-greedy", "configs/m3-real-greedy.json", f"m3-real-{gate}/results.jsonl",
         common.REAL_LOOP_SAMPLE_SEED))
    grid, _ = common.design_grid([root / cfg], **common.loop_filter(gev.EvalSettings(seed_namespace=ns)))
    sample = set(common.loop_sample(grid, seed))
    ev_gate = {"fresh-seed": "fresh_seed", "train-cv": "train_cv"}[gate]
    accept = {(r["loop_id"], r["a"]): bool(r["accept"]) for r in
              (json.loads(x) for x in (root / "copies" / rows_file).read_text(encoding="utf-8").splitlines() if x)
              if r["gate"] == ev_gate}

    def cell(spec):
        return spec["namespace"], spec["instance_id"], int(spec["draw"])

    gated = {cell(s): _online(recs) for _, s, info, recs in _raw(root, online_run)
             if s["arm"] == arm and int(s["n_val"]) == n and info.get("done")}
    greedy = {cell(s): (lid, recs) for lid, s, info, recs in _raw(root, greedy_run)
              if s["arm"] == "F1" and int(s["n_val"]) == n and info.get("done")}
    shared = sorted(set(gated) & set(greedy), key=lambda c: (c[1], c[0], c[2]))
    used = [c for c in shared if greedy[c][0] in sample]
    f_on, r_on, f_off, a_off, n_edits = [], [], [], [], 0
    for c in used:
        lid, recs = greedy[c]
        f_on.append(gated[c][0])
        r_on.append(gated[c][1])
        af = ac = 0
        for r in recs:
            if (r["a"] > 0 and r["status"] == "valid" and r.get("accepted") is True
                    and r.get("label_status") == "resolved" and r.get("label") is not None
                    and r.get("dT_ll") is not None and (lid, r["a"]) in accept):
                n_edits += 1
                ac += int(accept[(lid, r["a"])])
                af += int(accept[(lid, r["a"])]) * (1 - int(bool(r["label"])))
        f_off.append(af)
        a_off.append(ac)
    W = ref_W([c[1] for c in used], B, parts_of(ns, gate, n))
    reps = ref_D(W, f_on, r_on, f_off, a_off)
    ok = np.array([float(x) for x in reps if x is not None])
    fo = Fraction(sum(f_on), sum(r_on)) if sum(r_on) else None
    ff = Fraction(sum(f_off), sum(a_off)) if sum(a_off) else None
    all_f, all_r = sum(gated[c][0] for c in shared), sum(gated[c][1] for c in shared)
    return {"D": None if fo is None or ff is None else float(fo - ff), "FPR_online": None if fo is None else float(fo),
            "FPR_offline": None if ff is None else float(ff),
            "FPR_online_all_shared": all_f / all_r if all_r else None,
            "ci95": [ref_quantile(ok, 0.025), ref_quantile(ok, 0.975)] if ok.size else [None, None],
            "undefined": sum(x is None for x in reps) if used else B, "cells_used": len(used),
            "shared_cells": len(shared), "offline_matched_edits": n_edits, "offline_accepts": sum(a_off),
            "resolved_accepted_edits_online": sum(r_on)}


def test_the_command_end_to_end_against_a_second_implementation(syn_env, tmp_path, capsys):
    root = syn_env
    out = tmp_path / "m4-offline-online-test"
    code = oo.main(_args(root, out))
    printed = capsys.readouterr()
    assert code == 0, (out / "errors.txt").read_text(encoding="utf-8") if (out / "errors.txt").exists() else ""
    from harness.runner import scrub

    assert printed.out == f"wrote {scrub(out.as_posix())}\n" and printed.err == ""  # one fixed line, no outcome
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json", "summary.md"]
    body = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert body["format"] == "bottomless-offline-online-v1" and body["reading"] == "R26"
    assert body["role"] == "descriptive; outside Holm and BH; no p-value" and body["B"] == 2000
    assert body["statistic"]["source"].startswith("results/decisions.md:9439-9448")
    assert "E2" in body["not_computed"] and "pooling" in body["not_computed"]
    got = [(c["arm"], c["place"], c["n"]) for c in body["comparisons"]]
    assert got == [("gated-x", "scm", 200), ("gated-x", "scm", 2000), ("gated-x", "real", 200),
                   ("gated-y", "scm", 200), ("gated-y", "scm", 2000), ("gated-y", "real", 200)]
    used_any = defined_any = False
    for c in body["comparisons"]:
        ref = _reference(root, c["arm"], SYN_ARMS[c["arm"]], c["place"], c["n"])
        for k in ("D", "FPR_online", "FPR_offline", "FPR_online_all_shared"):
            assert (c[k] is None) == (ref[k] is None), (c["arm"], c["place"], c["n"], k)
            if ref[k] is not None:
                assert c[k] == pytest.approx(ref[k], abs=1e-12), (c["arm"], c["place"], c["n"], k)
        assert [x is None for x in c["ci95"]] == [x is None for x in ref["ci95"]]
        if ref["ci95"][0] is not None:
            assert c["ci95"] == pytest.approx(ref["ci95"], abs=1e-12)
        assert c["undefined"] == ref["undefined"] and c["undefined_share"] == ref["undefined"] / 2000
        for k in ("cells_used", "shared_cells", "offline_matched_edits", "offline_accepts",
                  "resolved_accepted_edits_online"):
            assert c["counts"][k] == ref[k], (c["arm"], c["place"], c["n"], k)
        assert c["seed_string"] == f"20261016/inference/offline-online/{c['place']}/{SYN_ARMS[c['arm']]}/n{c['n']}"
        assert c["role"] == body["role"] and c["partner"] == ("luna" if c["place"] == "scm" else "real_greedy")
        used_any |= c["counts"]["cells_used"] > 0
        defined_any |= c["D"] is not None
    assert used_any and defined_any  # the fixture exercises the statistic, not only its undefined case
    # meta.json: the inputs' sha256, relative or outside paths, the run's fields
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "done" and meta["run_id"] == "m4-offline-online-test" and meta["paid_calls"] == 0
    assert meta["inputs"]["runlist"]["sha256"] == _sha(root / "runlist.json")
    assert meta["inputs"]["real_eval"]["sha256"] == _sha(root / "real_eval.json")
    assert meta["prereg_version"] == gr.AMENDED_PREREG and meta["prereg_sha256"] == _sha(REPO / "PREREG.md")
    assert meta["prereg_path"] == "PREREG.md" and meta["script"] == "analysis/offline_online.py"
    assert meta["script_sha256"] == _sha(REPO / "analysis" / "offline_online.py")
    for side, folder in (("scm", "eval-scm"), ("real", "eval-real")):
        e = meta["inputs"]["exports"][side]
        assert e["meta_sha256"] == _sha(root / folder / "out" / "meta.json")
        assert e["replicates_json_sha256"] == _sha(root / folder / "replicates" / "replicates.json")
        assert all(v["sha256"] == v["recorded_sha256"] == _sha(root / "copies" / k) for k, v in e["copies"].items())
    assert set(meta["inputs"]["exports"]["scm"]["copies"]) == {"m2-judge/results.jsonl", "m2-occam/results.jsonl",
                                                               "m2-fresh-seed/results.jsonl",
                                                               "m2-train-cv/results.jsonl"}
    assert meta["inputs"]["design_configs"]["scm"]["sha256"] == _sha(root / "configs" / "m2-f1-grid.json")
    assert meta["outputs_sha256"] == {"summary.json": _sha(out / "summary.json"),
                                      "summary.md": _sha(out / "summary.md")}
    assert meta["seed_strings"] == [c["seed_string"] for c in body["comparisons"]]
    assert {"python", "numpy", "scipy", "threadpoolctl"} <= set(meta["packages"])
    assert set(meta["git"]) >= {"commit", "dirty_tracked"}
    # the loop records read, per selection: their count and the sha256 of their keys and lines
    sels = meta["inputs"]["selections"]
    assert sorted(sels) == sorted(oo.NEEDED)
    assert all(v["loops"] > 0 and all(len(v[k]) == 64 and set(v[k]) <= set("0123456789abcdef")
                                      for k in ("keys_sha256", "lines_sha256")) for v in sels.values())
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "descriptive; outside Holm and BH; no p-value" in md and "What this does not show" in md
    # the privacy screen's five lines (analysis/g3_screen.py) on every output: no absolute path, user name, e-mail,
    # key or long random string
    from analysis import g3_screen

    screen = g3_screen.Screen(["zzqxuserzz"], ())
    for f in ("summary.json", "summary.md", "meta.json"):
        assert screen.group(g3_screen.file_pieces(out / f)) == [False] * 5, f
    # the user-name line exercised with a term that is in every input path given (the synthetic root's folder, which
    # stands for a user's folder): no output holds it but meta.json's recorded command (scrubbed, as the G3 runner's)
    named = g3_screen.Screen([root.parent.name], ())
    for f in ("summary.json", "summary.md"):
        assert named.group(g3_screen.file_pieces(out / f)) == [False] * 5, f
    no_cmd = tmp_path / "meta-without-command.json"
    no_cmd.write_text(json.dumps({k: v for k, v in meta.items() if k != "command"}), encoding="utf-8")
    assert named.group(g3_screen.file_pieces(no_cmd)) == [False] * 5
    assert named.group(g3_screen.file_pieces(out / "meta.json"))[1] is True  # the line fires on the command
    assert "(outside the repository)/" in json.dumps(meta["inputs"])  # the test's folders lie outside the repository
    # the same run again gives the same summary, bit for bit
    out2 = tmp_path / "again"
    assert oo.main(_args(root, out2)) == 0
    capsys.readouterr()
    assert (out2 / "summary.json").read_bytes() == (out / "summary.json").read_bytes()
    assert json.loads((out2 / "meta.json").read_text(encoding="utf-8"))["inputs"]["selections"] == sels


def _refused_folders(out: Path) -> list[Path]:
    return sorted(out.parent.glob(f"{out.name}.refused-*"))


def test_the_commands_refusals_before_any_record(syn_env, tmp_path, capsys, monkeypatch):
    root = syn_env
    cases = [
        ({"--runlist-sha256": "0" * 64}, "refused: runlist-sha256"),
        ({"--real-eval-sha256": "0" * 64}, "refused: real-eval-sha256"),
        ({"--prereg-version": "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"}, "refused: prereg"),
        ({"--run-id": "bad id"}, "refused: run-id"),
        ({"--real-eval": None, "--real-eval-sha256": None}, "refused: arguments"),
    ]
    for i, (over, line) in enumerate(cases):
        out = tmp_path / f"case{i}"
        assert oo.main(_args(root, out, **over)) == 2, line
        assert capsys.readouterr().out == line + "\n"
        assert not out.exists()
    # a real-evaluation file whose design config is not the one the spec names (here: the repository's, which the
    # synthetic file does not name)
    monkeypatch.setattr(oo, "REAL_DESIGN_CONFIG", "harness/configs/m3-real-greedy.json")
    out = tmp_path / "real-config"
    assert oo.main(_args(root, out)) == 2 and capsys.readouterr().out == "refused: real-eval\n"
    assert not out.exists()
    monkeypatch.setattr(oo, "REAL_DESIGN_CONFIG", SYN_REAL_CONFIG)
    # an existing output folder: refused, its errors beside it, the folder untouched
    out = tmp_path / "exists"
    out.mkdir()
    assert oo.main(_args(root, out)) == 2 and capsys.readouterr().out == "refused: output-exists\n"
    assert list(out.iterdir()) == [] and len(_refused_folders(out)) == 1
    assert (_refused_folders(out)[0] / "errors.txt").is_file()


def test_the_gated_arms_refusal_without_the_synthetic_arm_map(synth, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(oo, "CONFIG_ROOTS", (synth,))  # ARM_GATES left as harness/rules.py's gated arms
    monkeypatch.setattr(oo, "REAL_DESIGN_CONFIG", SYN_REAL_CONFIG)
    out = tmp_path / "arms"
    assert oo.main(_args(synth, out)) == 2 and capsys.readouterr().out == "refused: gated-arms\n"
    assert not out.exists()


def test_a_copy_whose_bytes_changed_is_a_stop_and_ask(syn_env, tmp_path, capsys):
    root = syn_env
    copies = tmp_path / "copies"
    shutil.copytree(root / "copies", copies)
    f = copies / "m3-real-train-cv" / "results.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    out = tmp_path / "stopped"
    assert oo.main(_args(root, out, **{"--copies-root": str(copies)})) == 3
    assert capsys.readouterr().out == "stop and ask: copies\n"
    assert sorted(p.name for p in out.iterdir()) == ["errors.txt", "meta.json"]  # no summary
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "stop and ask: copies" and meta["outputs_sha256"] == {}


def test_points_off_the_exports_edit_set_are_a_stop_and_ask(syn_env, tmp_path, capsys, monkeypatch):
    """The rebuilt table's per-edit points must be the export's edit set (Claude's choice 3): points whose
    edit_set_sha256 differs from the export's stop the run before any comparison is written."""
    from gates import evaluate as gev

    real = gev.matched_points

    def shifted(*a, **kw):
        return {**real(*a, **kw), "edit_set_sha256": "0" * 64}

    monkeypatch.setattr(gev, "matched_points", shifted)
    out = tmp_path / "edit-set"
    assert oo.main(_args(syn_env, out)) == 3
    assert capsys.readouterr().out == "stop and ask: edit-set\n"
    assert not (out / "summary.json").exists() and (out / "errors.txt").is_file()
