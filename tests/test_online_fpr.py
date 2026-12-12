"""analysis/online_fpr.py: the secondary family's online FPR contrast (PREREG section 3.1, members 12-17), on
hand-built rows and records only (no loop record of a real run is read):

- a loop's online FPR from its accepted edits (resolved labels, ΔT ≤ δ as the label false), and its accepted edits
  from its records;
- the point on a hand-built member with a known answer, with every kind of left-out cell, and against a second
  implementation written here from PREREG's text on random fixtures;
- the two-stage bootstrap against an explicit per-replicate loop on the same stream, unusable cells drawn as empty
  units, a replicate with no usable cell undefined and counted against the claim;
- no usable cell, no shared cell, determinism, order invariance, the seed strings and the joint draw across members;
- the refusals;
- that the four hash-frozen analysis files have the sha256 PREREG section 8 records, and that importing the new module
  rebinds no frozen name and changes no frozen function's or method's code or defaults.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import online_fpr as of

REPO = Path(__file__).resolve().parents[1]
B_TEST = 400

# PREREG section 8 (PREREG.md line 1155): the freeze commit's sha256 of the four hash-frozen analysis files
FROZEN_SHA256 = {
    "analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
    "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
    "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
    "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0",
}


# the frozen files are untouched (PREREG section 8) ---------------------------------------------------------------------
def test_the_four_frozen_analysis_files_have_the_sha256_prereg_records():
    """Each hash-frozen file's bytes have the sha256 PREREG section 8 records, and PREREG's text names that sha256 for
    that file, so the new module leaves every existing function's code as frozen."""
    prereg = (REPO / "PREREG.md").read_text(encoding="utf-8")
    for path, sha in FROZEN_SHA256.items():
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha, path
        assert f"`{path}` `{sha}`" in prereg, path


SNAPSHOT = r"""
import hashlib, importlib, inspect, json, marshal, types
mods = ["analysis.inference", "analysis.mixed_model", "analysis.loop_summary", "analysis.loop_replay"]
def fn(v):
    if isinstance(v, (classmethod, staticmethod)):
        v = v.__func__
    if not isinstance(v, types.FunctionType):
        return None
    return [id(v), hashlib.sha256(marshal.dumps(v.__code__)).hexdigest(), repr(v.__defaults__),
            repr(v.__kwdefaults__)]
def snap():
    out = {}
    for name in mods:
        m = importlib.import_module(name)
        for k, v in sorted(vars(m).items()):
            if k.startswith("__") or inspect.ismodule(v):
                continue
            key = f"{name}.{k}"
            if inspect.isclass(v):
                out[key] = ["class", id(v)]
                for a, w in sorted(vars(v).items()):
                    got = ([(f"{a}.fget", w.fget), (f"{a}.fset", w.fset), (f"{a}.fdel", w.fdel)]
                           if isinstance(w, property) else [(a, w)])
                    for attr, f in got:
                        rec = fn(f)
                        if rec is not None:
                            out[f"{key}.{attr}"] = ["method", *rec]
            elif fn(v) is not None:
                out[key] = ["function", *fn(v)]
            elif callable(v):
                out[key] = ["callable", id(v)]
            else:
                try:
                    out[key] = ["value", repr(v)]
                except Exception:
                    out[key] = ["unrepr", type(v).__name__]
    return out
before = snap()
import analysis.online_fpr
after = snap()
print(json.dumps(sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))))
"""


def test_importing_the_new_module_changes_no_frozen_name():
    """In a fresh process, before and after ``import analysis.online_fpr``: every name of the four frozen modules is
    the same object (values by repr), and every function of theirs, module-level or in ``vars()`` of one of their
    classes (``classmethod``, ``staticmethod`` and ``property`` unwrapped), keeps its id, the sha256 of
    ``marshal.dumps(__code__)`` and the repr of ``__defaults__`` and ``__kwdefaults__``. So the import rebinds no
    frozen name and changes no frozen function's or method's code or defaults."""
    p = subprocess.run([sys.executable, "-c", SNAPSHOT], cwd=REPO, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == []


# hand-built rows ------------------------------------------------------------------------------------------------------
GATED = {"arm": "G-split", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}
GREEDY = {"arm": "F1", "disclosure": "D1", "loop_K": 100, "proposer_label": "luna-flex"}


def row(setting: dict, inst: str, draw: int, counts: tuple[int, int, int], *, n: int = 200, ns: str = "main",
        **extra) -> dict:
    """A per-loop row: its cell and setting, and (n_accepted, n_resolved, n_false)."""
    acc, res, false = counts
    return {**setting, "namespace": ns, "instance_id": inst, "draw": draw, "n_val": n, "K": 100,
            "loop_id": f"{setting['arm']}-{inst}-{draw}-{n}", "n_accepted": acc, "n_resolved": res,
            "n_false": false, **extra}


def known_member(n: int = 200, ns: str = "main") -> tuple[list[dict], list[dict]]:
    """Five shared cells (three usable, one left out for the gated loop, one for both), one gated-only cell and one
    greedy-only cell. The point is mean(1/4 − 1/2, 0 − 1/3, 1/2 − 0) = −1/36."""
    g = [row(GATED, "i1", 0, (4, 4, 1), n=n, ns=ns), row(GATED, "i1", 1, (2, 2, 0), n=n, ns=ns),
         row(GATED, "i1", 2, (0, 0, 0), n=n, ns=ns), row(GATED, "i2", 0, (3, 2, 1), n=n, ns=ns),
         row(GATED, "i2", 1, (1, 0, 0), n=n, ns=ns), row(GATED, "i2", 2, (2, 2, 1), n=n, ns=ns)]
    r = [row(GREEDY, "i1", 0, (5, 4, 2), n=n, ns=ns), row(GREEDY, "i1", 1, (3, 3, 1), n=n, ns=ns),
         row(GREEDY, "i1", 2, (2, 2, 1), n=n, ns=ns), row(GREEDY, "i2", 0, (1, 1, 0), n=n, ns=ns),
         row(GREEDY, "i2", 1, (0, 0, 0), n=n, ns=ns), row(GREEDY, "i3", 0, (2, 2, 0), n=n, ns=ns)]
    return g, r


def explicit_reps(cells: list[dict], B: int, parts: tuple) -> np.ndarray:
    """The bootstrap written out: ``loop_summary.cluster_indices`` on the stream of seed 20261016 and ``parts``, over
    every shared cell in the result's order; each replicate's statistic is the mean of the drawn usable cells'
    differences, repeats counted; NaN when it draws none."""
    idx = ls.cluster_indices([c["instance_id"] for c in cells], ls._rng(*parts), B)
    out = []
    for ii in idx:
        ds = [cells[j]["d"] for j in ii if cells[j]["usable"]]
        out.append(sum(ds) / len(ds) if ds else math.nan)
    return np.array(out)


# a loop's online FPR ---------------------------------------------------------------------------------------------------
def test_fpr_counts_reads_resolved_labels_and_delta_as_the_label():
    edits = [{"label": True, "label_status": "resolved"}, {"label": False, "label_status": "resolved"},
             {"label": np.bool_(False), "label_status": "resolved"}, {"label": False, "label_status": "unresolved"},
             {"label": None, "label_status": "resolved"}, {"label": True, "label_status": None}, {}]
    assert of.fpr_counts(edits) == {"n_accepted": 7, "n_resolved": 3, "n_unresolved": 4, "n_false": 2,
                                    "fpr": 2 / 3}
    assert of.fpr_counts([]) == {"n_accepted": 0, "n_resolved": 0, "n_unresolved": 0, "n_false": 0, "fpr": None}
    assert of.fpr_counts([{"label": False, "label_status": "unresolved"}])["fpr"] is None
    with pytest.raises(ValueError, match="is a bool"):
        of.fpr_counts([{"label": 0, "label_status": "resolved"}])


def test_label_false_is_delta_t_at_or_below_delta():
    """The harness's label is 1[ΔT > δ] (``harness.rules.label``), so the edits counted false are those with
    ΔT ≤ δ, ΔT = δ included."""
    from harness import rules

    dts, delta = [-0.01, 0.0, 0.002, 0.0021, 0.05], 0.002
    edits = [{"label": rules.label(dt, delta), "label_status": "resolved"} for dt in dts]
    assert of.fpr_counts(edits)["n_false"] == sum(dt <= delta for dt in dts) == 3


def rec(a: int, k: int, *, status: str = "valid", accepted: bool = False, label=None, label_status=None) -> dict:
    return {"a": a, "k": k, "status": status, "accepted": accepted, "label": label, "label_status": label_status}


def test_accepted_edits_are_the_valid_accepted_records_by_the_read_at_k():
    recs = [rec(0, 0, accepted=True), rec(1, 1, accepted=True, label=True, label_status="resolved"),
            rec(2, 1, status="train_error"), rec(3, 2, label=False, label_status="resolved"),
            rec(4, 3, accepted=True, label=False, label_status="resolved"),
            rec(5, 4, accepted=True, label=False, label_status="resolved"),
            rec(6, 5, status="failed", accepted=True, label=False, label_status="resolved")]
    assert [r["a"] for r in of.accepted_edits(recs, K=100)] == [1, 4, 5]
    assert [r["a"] for r in of.accepted_edits(recs, K=3)] == [1, 4]  # the read at K = 3 stops at k = 3
    assert of.accepted_edits([], K=100) == []
    with pytest.raises(ValueError, match="index 0"):
        of.accepted_edits(recs[1:])
    base = {**GATED, "namespace": "main", "instance_id": "i1", "draw": 0, "n_val": 200, "K": 100}
    assert of.loop_row(base, recs) == {**base, "n_accepted": 3, "n_resolved": 3, "n_unresolved": 0, "n_false": 2,
                                       "fpr": 2 / 3}
    with pytest.raises(ValueError, match="read at K = 30"):
        of.loop_row({**base, "K": 30}, recs)


# the point -------------------------------------------------------------------------------------------------------------
def test_the_point_and_counts_on_a_hand_built_member():
    g, r = known_member()
    res = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    assert res["contrast"].point == pytest.approx(-1 / 36, abs=1e-15)
    assert (res["shared_cells"], res["usable_cells"], res["only_gated"], res["only_greedy"]) == (5, 3, 1, 1)
    assert res["left_out"] == {"total": 2, "gated_none": 1, "greedy_none": 0, "both_none": 1}
    assert (res["instances"], res["instances_usable"]) == (2, 2)
    assert res["unresolved"] == {"gated": 2, "greedy": 1}
    assert res["mean_fpr"]["gated"] == pytest.approx(0.25)
    assert res["mean_fpr"]["greedy"] == pytest.approx(5 / 18)
    assert [(c["instance_id"], c["draw"], c["usable"]) for c in res["cells"]] == [
        ("i1", 0, True), ("i1", 1, True), ("i1", 2, False), ("i2", 0, True), ("i2", 1, False)]
    assert [c["d"] for c in res["cells"]] == pytest.approx([-0.25, -1 / 3, None, 0.5, None])
    assert res["role"] == inf.SECONDARY and res["claim"] == inf.nonzero() and res["n_val"] == 200
    assert res["B"] == B_TEST and res["contrast"].B == B_TEST
    assert res["seed_string"] == "20261016/inference/online-fpr/scm"


def naive(gated: list[dict], greedy: list[dict]) -> dict:
    """A second implementation from PREREG section 3.1's words, on loops given as their accepted edits: a loop's
    online FPR is the share of its accepted edits with a resolved label whose ΔT ≤ δ; the mean over the shared cells
    where both loops have at least one such edit of gated minus greedy; the shared cells left out counted."""
    def fpr(edits):
        lab = [e["dT"] <= e["delta"] for e in edits if e["label_status"] == "resolved"]
        return sum(lab) / len(lab) if lab else None

    key = lambda lp: (lp["namespace"], lp["instance_id"], lp["draw"], lp["n_val"])  # noqa: E731
    a, b = {key(lp): fpr(lp["edits"]) for lp in gated}, {key(lp): fpr(lp["edits"]) for lp in greedy}
    shared = [k for k in a if k in b]
    used = [a[k] - b[k] for k in shared if a[k] is not None and b[k] is not None]
    return {"point": sum(used) / len(used) if used else None, "usable": len(used),
            "left_out": len(shared) - len(used), "only_gated": len(a) - len(shared), "only_greedy": len(b) - len(shared)}


def random_loops(rng, setting: dict, cells: list[tuple], p_fp: float) -> list[dict]:
    out = []
    for inst, draw in cells:
        edits = []
        for _ in range(int(rng.integers(0, 6))):
            delta = float(rng.uniform(0.001, 0.01))
            dT = delta if rng.random() < 0.05 else float(rng.normal(delta, 0.01))  # some ΔT = δ exactly
            false = rng.random() < p_fp
            dT = min(dT, delta) if false else max(dT, delta + 1e-6)
            status = "unresolved" if rng.random() < 0.15 else "resolved"
            edits.append({"dT": dT, "delta": delta, "label": dT > delta, "label_status": status})
        out.append({**setting, "namespace": "main", "instance_id": inst, "draw": draw, "n_val": 2000, "K": 100,
                    "loop_id": f"{setting['arm']}-{inst}-{draw}", "edits": edits})
    return out


@pytest.mark.parametrize("seed", range(40))
def test_the_point_matches_a_second_implementation_on_random_members(seed):
    rng = np.random.default_rng(seed)
    cells = [(f"i{i}", d) for i in range(int(rng.integers(1, 7))) for d in range(int(rng.integers(1, 11)))]
    keep = lambda: [c for c in cells if rng.random() < 0.9]  # noqa: E731  (some cells on one side only)
    gated = random_loops(rng, GATED, keep(), float(rng.uniform(0.0, 0.6)))
    greedy = random_loops(rng, GREEDY, keep(), float(rng.uniform(0.0, 0.6)))
    rows = lambda lps: [{k: v for k, v in lp.items() if k != "edits"} | of.fpr_counts(lp["edits"]) for lp in lps]  # noqa: E731,E501
    res = of.contrast(rows(gated), rows(greedy), seed_namespace="scm", B=50)
    want = naive(gated, greedy)
    if want["point"] is None:
        assert res["contrast"].point is None
    else:
        assert res["contrast"].point == pytest.approx(want["point"], abs=1e-12)
    assert (res["usable_cells"], res["left_out"]["total"], res["only_gated"], res["only_greedy"]) == (
        want["usable"], want["left_out"], want["only_gated"], want["only_greedy"])


# the bootstrap ---------------------------------------------------------------------------------------------------------
def test_the_replicates_match_an_explicit_per_replicate_loop():
    g, r = known_member()
    res = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    want = explicit_reps(res["cells"], B_TEST, ("inference", "online-fpr", "scm"))
    got = res["contrast"].reps
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=0, atol=1e-12)
    # every shared cell is a unit, the unusable ones drawn with no weight (reading 1)
    assert res["_W"].shape == (B_TEST, 5)
    assert res["_W"][:, [2, 4]].sum() > 0


def test_a_replicate_with_no_usable_cell_is_undefined_and_counts_against():
    """Instance a holds only an unusable cell, instance b one usable cell: a replicate that draws a twice draws no
    usable cell (about a quarter of them), has no value and counts against the claim in both tails."""
    g = [row(GATED, "a", 0, (2, 2, 1)), row(GATED, "b", 0, (4, 4, 0))]
    r = [row(GREEDY, "a", 0, (0, 0, 0)), row(GREEDY, "b", 0, (4, 4, 4))]
    res = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    ev = res["contrast"]
    want = explicit_reps(res["cells"], B_TEST, ("inference", "online-fpr", "scm"))
    nan = int(np.isnan(want).sum())
    assert 0.15 * B_TEST < nan < 0.35 * B_TEST
    assert ev.point == -1.0 and ev.n_undefined == nan and ev.undefined == "against"
    assert np.all(ev.reps[~np.isnan(ev.reps)] == -1.0)
    s = of.summary(res)["contrast"]
    assert s["undefined"] == nan and s["undefined_share"] == nan / B_TEST and s["undefined_rule"] == "against"
    # every defined replicate is −1 < 0, so only the undefined ones are counted on the "≥ 0" side
    assert ev.p_less(0.0) == pytest.approx((1 + nan) / (B_TEST + 1))
    assert ev.p(inf.nonzero()) == pytest.approx(min(1.0, 2 * (1 + nan) / (B_TEST + 1)))
    assert ev.interval(0.95)[0] == -math.inf  # an undefined replicate sits at both ends


def test_no_usable_cell_gives_no_point_p_one_and_stays_in_bh():
    g = [row(GATED, "a", 0, (2, 0, 0)), row(GATED, "b", 0, (0, 0, 0))]
    r = [row(GREEDY, "a", 0, (3, 3, 1)), row(GREEDY, "b", 0, (0, 0, 0))]
    res = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    ev = res["contrast"]
    assert ev.point is None and ev.n_undefined == B_TEST and ev.p(inf.nonzero()) == 1.0
    assert ev.interval(0.95) == (-math.inf, math.inf)
    assert res["usable_cells"] == 0 and res["left_out"] == {"total": 2, "gated_none": 1, "greedy_none": 0,
                                                             "both_none": 1}
    assert res["mean_fpr"] == {"gated": None, "greedy": None}
    other = inf.Boot(-0.2, np.full(B_TEST, -0.2))
    out = inf.bh_decide([("member 12", res["claim"], ev), ("other", inf.nonzero(), other)])
    assert out[0]["p"] == 1.0 and not out[0]["passed"] and out[1]["passed"]


def test_no_shared_cell():
    res = of.contrast([row(GATED, "a", 0, (1, 1, 0))], [row(GREEDY, "b", 0, (1, 1, 1))], seed_namespace="scm",
                      B=B_TEST)
    assert res["shared_cells"] == 0 and res["only_gated"] == 1 and res["only_greedy"] == 1
    assert res["contrast"].point is None and res["contrast"].n_undefined == B_TEST and res["instances"] == 0
    empty = of.contrast([], [], seed_namespace="real", B=B_TEST)
    assert empty["contrast"].point is None and empty["n_val"] is None and empty["_W"].shape == (B_TEST, 0)


def test_a_clear_difference_is_nonzero_two_sided():
    rng = np.random.default_rng(3)
    g, r = [], []
    for i in range(6):
        for d in range(10):
            res_g, res_r = int(rng.integers(1, 6)), int(rng.integers(1, 6))
            g.append(row(GATED, f"i{i}", d, (res_g, res_g, 0), n=2000))
            r.append(row(GREEDY, f"i{i}", d, (res_r, res_r, res_r), n=2000))
    res = of.contrast(g, r, seed_namespace="scm")
    ev = res["contrast"]
    assert res["B"] == inf.BOOTSTRAP == 2000 and ev.point == -1.0 and ev.n_undefined == 0
    assert ev.p(inf.nonzero()) == pytest.approx(2 / (inf.BOOTSTRAP + 1))
    assert ev.passes(res["claim"], 0.05) and ev.interval(0.95)[1] < 0


# determinism and seeds -------------------------------------------------------------------------------------------------
def test_determinism_order_invariance_and_seed_strings():
    g, r = known_member()
    a = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    b = of.contrast(g, r, seed_namespace="scm", B=B_TEST)
    rng = np.random.default_rng(0)
    c = of.contrast([g[i] for i in rng.permutation(len(g))], [r[i] for i in rng.permutation(len(r))],
                    seed_namespace="scm", B=B_TEST)
    for x in (b, c):
        assert np.array_equal(a["contrast"].reps, x["contrast"].reps, equal_nan=True)
        assert x["cells"] == a["cells"]
    d = of.contrast(g, r, seed_namespace="scm", B=B_TEST, parts=("rank1", "n200"))
    assert d["seed_string"] == "20261016/inference/online-fpr/scm/rank1/n200"
    assert not np.array_equal(a["contrast"].reps, d["contrast"].reps, equal_nan=True)
    assert np.allclose(d["contrast"].reps, explicit_reps(d["cells"], B_TEST, tuple(d["seed_string"].split("/")[1:])),
                       rtol=0, atol=1e-12, equal_nan=True)
    assert d["contrast"].point == a["contrast"].point
    gr, rr = known_member(ns="real")
    e = of.contrast(gr, rr, seed_namespace="real", B=B_TEST)
    assert e["seed_string"] == "20261016/inference/online-fpr/real"
    assert e["contrast"].point == a["contrast"].point
    assert not np.array_equal(a["_W"], e["_W"])
    want = explicit_reps(e["cells"], B_TEST, ("inference", "online-fpr", "real"))
    assert np.allclose(e["contrast"].reps, want, rtol=0, atol=1e-12, equal_nan=True)


def test_members_on_the_same_cells_share_one_joint_draw():
    """Reading 8: with no member-specific parts, the n = 200 and n = 2,000 members on the same cells draw the same
    instances and cells in every replicate."""
    g2, r2 = known_member(n=200)
    g3, r3 = known_member(n=2000)
    a = of.contrast(g2, r2, seed_namespace="scm", B=B_TEST)
    b = of.contrast(g3, r3, seed_namespace="scm", B=B_TEST)
    assert np.array_equal(a["_W"], b["_W"])


def test_summary_is_json_safe():
    g, r = known_member()
    s = of.summary(of.contrast(g, r, seed_namespace="scm", B=B_TEST))
    back = json.loads(json.dumps(s, allow_nan=False))
    assert back["claim"]["kind"] == "nonzero" and back["contrast"]["B"] == B_TEST and "_W" not in back
    assert back["contrast"]["point"] == pytest.approx(-1 / 36)
    # rows carrying numpy scalars: contrast stores them as plain Python values
    def numpy_rows(rs):
        return [{**x, "namespace": np.str_(x["namespace"]), "instance_id": np.int64(int(x["instance_id"][1:])),
                 "draw": np.int64(x["draw"]), "n_val": np.int64(x["n_val"]), "loop_id": np.int64(j),
                 **{k: np.int64(x[k]) for k in of.COUNT_KEYS}} for j, x in enumerate(rs)]
    res = of.contrast(numpy_rows(g), numpy_rows(r), seed_namespace="scm", B=B_TEST)
    back = json.loads(json.dumps(of.summary(res), allow_nan=False))
    assert back["n_val"] == 200 and back["contrast"]["point"] == pytest.approx(-1 / 36)
    assert type(res["n_val"]) is int
    for c in res["cells"]:
        assert (type(c["namespace"]), type(c["instance_id"]), type(c["n_val"]), type(c["gated"]["loop_id"]),
                type(c["greedy"]["loop_id"])) == (str, int, int, int, int)


# refusals --------------------------------------------------------------------------------------------------------------
def test_refusals():
    g, r = known_member()
    with pytest.raises(ValueError, match="seed_namespace"):
        of.contrast(g, r, seed_namespace="joint")
    with pytest.raises(ValueError, match="one n"):
        of.contrast(g, [*r, row(GREEDY, "i4", 0, (1, 1, 0), n=2000)], seed_namespace="scm")
    with pytest.raises(ValueError, match="one data namespace"):
        of.contrast(g, [*r, row(GREEDY, "i4", 0, (1, 1, 0), ns="pilot")], seed_namespace="scm")
    with pytest.raises(ValueError, match="under seed namespace"):
        of.contrast(g, r, seed_namespace="real")
    gr, rr = known_member(ns="real")
    with pytest.raises(ValueError, match="under seed namespace"):
        of.contrast(gr, rr, seed_namespace="scm")
    with pytest.raises(ValueError, match="same setting"):
        of.contrast(g, [{**x, **GATED} for x in r], seed_namespace="scm")
    with pytest.raises(ValueError, match="two loops of side a"):
        of.contrast([*g, g[0]], r, seed_namespace="scm")
    with pytest.raises(ValueError, match="one arm"):
        of.contrast([*g, row({**GATED, "arm": "G-replay"}, "i9", 0, (1, 1, 0))], r, seed_namespace="scm")
    for bad in ({"n_false": 5}, {"n_resolved": 9}, {"n_accepted": -1}, {"n_false": True}, {"n_false": 1.0},
                {"n_resolved": None}):
        with pytest.raises(ValueError, match="count|n_false <= n_resolved"):
            of.contrast([{**g[0], **bad}, *g[1:]], r, seed_namespace="scm")
    with pytest.raises(ValueError, match="not done"):
        of.contrast(g, [{**r[0], "done": False}, *r[1:]], seed_namespace="scm")


def test_rows_read_at_another_k_are_refused():
    """Both sides' rows must be reads at K = 100 (``inference.require_setting``)."""
    g, r = known_member()
    at = lambda rs, K: [{**x, "K": K} for x in rs]  # noqa: E731
    with pytest.raises(ValueError, match=r"\(gated side\) takes reads at n = any, K = 100"):
        of.contrast(at(g, 30), at(r, 30), seed_namespace="scm")
    with pytest.raises(ValueError, match=r"\(greedy side\) takes reads at n = any, K = 100"):
        of.contrast(at(g, 100), at(r, 30), seed_namespace="scm")
    with pytest.raises(ValueError, match=r"\(greedy side\) takes reads at n = any, K = 100"):
        of.contrast(g, [{k: v for k, v in r[0].items() if k != "K"}, *r[1:]], seed_namespace="scm")
