"""The offline evaluator (gates/evaluate.py) on synthetic fixtures with known answers, the refusal before PREREG,
the record loader on synthetic loop logs, and the structural dry run. No real loop record is read."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from gates import evaluate as ev
from gates.evaluate import EvalSettings, Truth
from gates.scores import EditData, GateSettings, LoopContext

FAST = EvalSettings(bootstrap=60, chunk=25)
# The synthetic loop logs' loops (``synthetic_logs.make_spec``: scripted, D1, K = 20, no proposer model): the
# evaluator's default filter takes the luna F1 grid only (open-items item 14), so the loader tests name these.
SYN_SCOPE = {"proposer_kinds": ("scripted",), "Ks": (20,), "proposer_models": None}
SYN = EvalSettings(**SYN_SCOPE)


# weighted metrics against independent implementations --------------------------------------------------------------
def brute_auc(score, y, w=None) -> float:
    w = np.ones(len(score)) if w is None else w
    num = den = 0.0
    for i, j in itertools.product(range(len(score)), repeat=2):
        if y[i] and not y[j]:
            den += w[i] * w[j]
            num += w[i] * w[j] * (1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0)
    return num / den


def test_auc_matches_pairwise_and_loop_summary():
    from analysis.loop_summary import auc as summary_auc

    rng = np.random.default_rng(1)
    for _ in range(20):
        s = np.round(rng.normal(size=25), 1)  # ties
        s[:2] = [math.inf, -math.inf]
        y = rng.random(25) < 0.4
        w = rng.integers(0, 3, 25).astype(float)
        got = ev.auc_w(ev.Ranked(s), y, np.vstack([np.ones(25), w]))
        assert got[0] == pytest.approx(brute_auc(s, y))
        assert got[0] == pytest.approx(summary_auc(list(zip(s.tolist(), y.tolist()))))
        if (w * y).sum() and (w * ~y).sum():
            assert got[1] == pytest.approx(brute_auc(s, y, w))


def test_gate_equal_to_label_has_auc_one():
    y = np.array([1, 0, 1, 1, 0, 0, 1], bool)
    W = np.ones((1, 7))
    assert ev.auc_w(ev.Ranked(y.astype(float)), y, W)[0] == 1.0
    assert ev.auc_w(ev.Ranked(-y.astype(float)), y, W)[0] == 0.0
    assert ev.auc_w(ev.Ranked(np.zeros(7)), y, W)[0] == 0.5
    assert math.isnan(ev.auc_w(ev.Ranked(np.zeros(3)), np.ones(3, bool), np.ones((1, 3)))[0])


def test_matched_weights_ties():
    s = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
    assert ev.matched_weights(s, 2).tolist() == pytest.approx([1, 1 / 3, 1 / 3, 1 / 3, 0])
    assert ev.matched_weights(s, 4).tolist() == pytest.approx([1, 1, 1, 1, 0])
    assert ev.matched_weights(s, 0).tolist() == [0] * 5
    assert ev.matched_weights(s, 5).tolist() == [1] * 5
    assert ev.matched_weights(s, 1.5).tolist() == pytest.approx([1, 1 / 6, 1 / 6, 1 / 6, 0])
    for m in range(6):
        assert ev.matched_weights(s, m).sum() == pytest.approx(m)


def test_matched_w_agrees_with_weights_and_duplication():
    rng = np.random.default_rng(2)
    for _ in range(30):
        N = 15
        s = np.round(rng.normal(size=N), 0)
        y = rng.random(N) < 0.5
        dT = rng.normal(size=N)
        m = int(rng.integers(0, N + 1))
        w = ev.matched_weights(s, m)
        got = ev.matched_w(ev.Ranked(s), y, dT, np.ones((1, N)), np.array([float(m)]))
        assert got["fp"][0] == pytest.approx((w * ~y).sum())
        assert got["gain"][0] == pytest.approx((w * dT).sum())
        # integer weights = edits repeated
        mult = rng.integers(0, 3, N)
        if mult.sum() == 0:
            continue
        rep = np.repeat(np.arange(N), mult)
        M = int(rng.integers(0, mult.sum() + 1))
        wr = ev.matched_weights(s[rep], M)
        gw = ev.matched_w(ev.Ranked(s), y, dT, mult[None, :].astype(float), np.array([float(M)]))
        assert gw["fp"][0] == pytest.approx((wr * ~y[rep]).sum())
        assert gw["gain"][0] == pytest.approx((wr * dT[rep]).sum())


# the two-stage bootstrap ---------------------------------------------------------------------------------------------
def test_cluster_multiplicities_two_stage():
    inst = ["i0"] * 3 + ["i1"] * 2 + ["i2"] * 4
    W = ev.cluster_multiplicities(inst, 300, ev._rng(1, "t"))
    assert W.shape == (300, 9)
    groups = {"i0": [0, 1, 2], "i1": [3, 4], "i2": [5, 6, 7, 8]}
    for row in W:
        # each draw of an instance brings exactly its own number of loops, so per instance the total is a multiple
        for g in groups.values():
            assert row[g].sum() % len(g) == 0
        assert sum(row[g].sum() / len(g) for g in groups.values()) == 3  # three instance draws
    # instances are resampled (some drawn twice or not at all), not each kept once: P(all once) = 2/9 per row
    assert any(row[g].sum() != len(g) for row in W for g in groups.values())
    one = ev.cluster_multiplicities(["i"] * 5, 50, ev._rng(1, "t"))
    assert (one.sum(axis=1) == 5).all()  # one instance: the one-stage bootstrap over its units
    assert np.array_equal(W, ev.cluster_multiplicities(inst, 300, ev._rng(1, "t")))


# known-answer edit sets --------------------------------------------------------------------------------------------------
def loop_of(lid: str, inst: str, n: int, dvs, labels, dTs=None, sd=1.0, draw: int | None = None) -> ev.LoopInput:
    props, truth = [], {}
    rng = np.random.default_rng(zlib.crc32(lid.encode()))
    for i, (dv, lab) in enumerate(zip(dvs, labels)):
        a = i + 1
        d = dv + sd * rng.standard_normal(n)
        d = d - d.mean() + dv
        props.append(EditData(a=a, t=a, dV=float(dv), sd_dV=float(d.std(ddof=1)), v_diff=d,
                              err_diff=np.sign(d).astype(np.int8) * (rng.random(n) < 0.1),
                              tr_diff=dv + 0.01 * rng.standard_normal(300), prior_accepts=i))
        truth[a] = Truth(bool(lab), float(dTs[i] if dTs is not None else (0.01 if lab else -0.001)))
    return ev.LoopInput(inst, LoopContext(lid, n, 100, 0.5, starter_sd=0.5), props, truth, draw=draw)


def known_loops() -> list[ev.LoopInput]:
    """Three instances, two draws each, at n = 100 and 400: loop L<i><n><j> is draw j of inst<i>, so a cell (instance,
    draw) holds one loop per n, as in the luna F1 grid."""
    rng = np.random.default_rng(3)
    out = []
    for i in range(3):
        for n in (100, 400):
            for j in range(2):
                lab = rng.random(8) < 0.5
                dv = np.where(lab, 0.2, 0.1) + 0.2 * rng.random(8)  # informative, not separating
                out.append(loop_of(f"L{i}{n}{j}", f"inst{i}", n, dv, lab, sd=3.0, draw=j))  # k = 1 accepts part
    return out


def external_rows(loops, gate: str, fn, keep=lambda a: True) -> list[dict]:
    return [{"gate": gate, "loop_id": lp.ctx.loop_id, "a": a, "score": fn(lp.truth[a]), "accept": bool(fn(lp.truth[a]) > 0),
             "extra_fits": 3, "extra_llm_calls": 0} for lp in loops for a in lp.truth if keep(a)]


def test_oracle_gate_at_matched_acceptance():
    loops = known_loops()
    ext = external_rows(loops, "oracle", lambda tr: 1.0 if tr.label else -1.0)
    tab = ev.build_table(loops, GateSettings(), ext)
    res = ev.evaluate(tab, FAST)
    for name, st in res["strata"].items():
        o = st["gates"]["oracle"]
        assert o["auc"] == 1.0 and o["edit_set"] == "all"
        ref = st["gates"]["effect_size_k1"]
        assert o["matched_rate"] == pytest.approx(ref["native_rate"])  # matched to k = 1's own share
        positives = st["positive_share"]
        if o["matched_rate"] <= positives:
            assert o["matched_fpr"] == 0.0
        assert o["cost"]["extra_fits"] == 3.0 and o["cost"]["extra_usd"] is None
        assert ref["matched_dfpr"] == 0.0 and ref["dauc"] == 0.0  # the reference against itself
        assert ref["cost"] == {"extra_fits": 0.0, "extra_llm_calls": 0.0, "extra_usd": 0.0,
                               "extra_cpu_seconds": None}


def test_matched_share_is_the_reference_rate_for_every_gate():
    tab = ev.build_table(known_loops())
    res = ev.evaluate(tab, EvalSettings(bootstrap=0, extra_rates=(0.25,)))
    for st in res["strata"].values():
        r = st["gates"]["effect_size_k1"]["native_rate"]
        for g, e in st["gates"].items():
            assert e["matched_rate"] == pytest.approx(r)
            assert e["rate0.25_rate"] == pytest.approx(0.25)
            assert 0.0 <= e["matched_fpr"] <= 1.0
        # the same score gives the same matched answers
        k = [st["gates"][g] for g in ("effect_size_k0.5", "effect_size_k2", "bonferroni")]
        assert all(e["matched_fpr"] == st["gates"]["effect_size_k1"]["matched_fpr"] for e in k)


def test_matched_fpr_by_hand():
    """Four edits, one loop: scores 4, 3, 3, 1 with labels 1, 0, 1, 0; the reference accepts 2."""
    lp = loop_of("L", "i", 50, [0.4, 0.3, 0.2, 0.1], [1, 0, 1, 0], dTs=[0.05, -0.01, 0.02, 0.0])
    ext = [{"gate": "g", "loop_id": "L", "a": a, "score": s, "accept": False}
           for a, s in zip((1, 2, 3, 4), (4.0, 3.0, 3.0, 1.0))]
    tab = ev.build_table([lp], GateSettings(), ext)
    tab.accepts["effect_size_k1"][:] = [True, True, False, False]
    e = ev.evaluate(tab, EvalSettings(bootstrap=0))["strata"]["pooled"]["gates"]["g"]
    assert e["matched_rate"] == 0.5
    # accepted: edit 1 fully, edits 2 and 3 at weight 1/2 each -> FP weight 1/2 over 2
    assert e["matched_fpr"] == pytest.approx(0.25)
    assert e["matched_gain"] == pytest.approx((0.05 + 0.5 * (-0.01) + 0.5 * 0.02) / 0.06)
    assert e["auc"] == pytest.approx(brute_auc([4, 3, 3, 1], [1, 0, 1, 0]))


def test_subset_gate_is_compared_on_its_own_edits():
    loops = known_loops()
    ext = external_rows(loops, "half", lambda tr: tr.dT, keep=lambda a: a % 2 == 0)
    tab = ev.build_table(loops, GateSettings(), ext)
    res = ev.evaluate(tab, EvalSettings(bootstrap=0))
    st = res["strata"]["pooled"]
    h, ref = st["gates"]["half"], st["gates"]["effect_size_k1"]
    assert h["edit_set"] == "subset" and h["n_edits"] == st["n_resolved"] // 2
    sub = tab.has("half") & tab.resolved
    assert h["matched_rate"] == pytest.approx(tab.accepts["effect_size_k1"][sub].mean())
    assert h["matched_fpr_ref"] is not None and ref["edit_set"] == "all"


def test_unresolved_edits_are_counted_and_left_out():
    lp = loop_of("L", "i", 50, [0.4, 0.3, 0.2], [1, 0, 1])
    lp.truth[2] = Truth(None, None, "unresolved")
    st = ev.evaluate(ev.build_table([lp]), EvalSettings(bootstrap=0))["strata"]["pooled"]
    assert st["n_edits"] == 3 and st["n_resolved"] == 2 and st["n_unresolved"] == 1
    assert st["gates"]["greedy"]["n_edits"] == 2


def test_external_rows_checked():
    loops = known_loops()
    ext = external_rows(loops, "x", lambda tr: 1.0)
    with pytest.raises(ev.EvalRefused):
        ev.build_table(loops, GateSettings(), ext + ext[:1])  # a duplicate
    with pytest.raises(ev.EvalRefused):
        ev.build_table(loops, GateSettings(), [{**ext[0], "gate": "greedy"}])  # a score-only gate's name
    tab = ev.build_table(loops, GateSettings(), ext + [{**ext[0], "loop_id": "nowhere"}])
    assert tab.flags["external_rows_unmatched"] == 1


def test_bootstrap_reproducible_and_seeded():
    tab = ev.build_table(known_loops())
    a = ev.evaluate(tab, FAST)
    b = ev.evaluate(tab, FAST)
    c = ev.evaluate(tab, EvalSettings(bootstrap=60, chunk=25, seed=99))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    ga, gc = a["strata"]["pooled"]["gates"]["greedy"], c["strata"]["pooled"]["gates"]["greedy"]
    assert ga["auc"] == gc["auc"] and ga["auc_ci"] != gc["auc_ci"]
    lo, hi = ga["auc_ci"]["lo"], ga["auc_ci"]["hi"]
    assert lo <= hi and ga["auc_ci"]["undefined"] >= 0
    # chunking does not change the replicates
    d = ev.evaluate(tab, EvalSettings(bootstrap=60, chunk=7))
    assert json.dumps(a, sort_keys=True) == json.dumps(d, sort_keys=True)


def test_strata_per_n_and_pooled():
    res = ev.evaluate(ev.build_table(known_loops()), EvalSettings(bootstrap=0))
    assert list(res["strata"]) == ["n=100", "n=400", "pooled"]
    s = res["strata"]
    assert s["pooled"]["n_resolved"] == s["n=100"]["n_resolved"] + s["n=400"]["n_resolved"]
    assert s["n=100"]["n_instances"] == 3 and s["n=100"]["n_loops"] == 6


def test_the_n_at_least_2k_stratum_pools_the_large_n():
    """PLAN §10's contrast 3 reads 'at n = 200 and at n >= 2k': with n = 200, 2,000 and 20,000 the evaluator adds a
    stratum pooling the two large n, with its own matched target (the reference's share on those edits)."""
    tab = ev.build_table(ev.synthetic_loops(instances=2, loops_per_instance=2, ns=(200, 2000, 20000),
                                            proposals_per_loop=12))
    res = ev.evaluate(tab, EvalSettings(bootstrap=0))
    assert list(res["strata"]) == ["n=200", "n=2000", "n=20000", "n>=2000", "pooled"]
    s = res["strata"]
    assert s["n>=2000"]["n_resolved"] == s["n=2000"]["n_resolved"] + s["n=20000"]["n_resolved"]
    big = tab.n >= 2000
    ref = tab.accepts["effect_size_k1"][big & tab.resolved]
    assert s["n>=2000"]["gates"]["greedy"]["matched_rate"] == pytest.approx(ref.mean())
    # one large n only (the synthetic CLI's 200 and 2,000): no extra stratum
    assert "n>=2000" not in ev.evaluate(ev.build_table(ev.synthetic_loops(proposals_per_loop=12)),
                                        EvalSettings(bootstrap=0))["strata"]
    with pytest.raises(ValueError):
        EvalSettings(pooled_from=(0,))
    with pytest.raises(ev.EvalRefused):  # synthetic edits never take gate results from a file
        ev.run("x", synthetic=True, gate_results=[Path("any.jsonl")])


# the synthetic run and the CLI ------------------------------------------------------------------------------------
def test_synthetic_cli_writes_the_three_files(tmp_path):
    out = tmp_path / "g"
    assert ev.main(["--run-id", "syn-test", "--synthetic", "--bootstrap", "20", "--out", str(out)]) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert meta["synthetic"] is True and meta["prereg_version"] is None and meta["input_runs"] == []
    assert {u["setting"] for u in meta["unfrozen"]} >= {"split", "thresholdout_threshold", "edit_flag"}
    assert "SYNTHETIC" in (out / "summary.md").read_text(encoding="utf-8")
    assert set(summ["strata"]) == {"n=200", "n=2000", "pooled"}
    assert ev.main(["--run-id", "syn-test", "--synthetic", "--out", str(out)]) == 2  # never overwrites


def test_the_unfrozen_list_prints_on_a_cp1252_console():
    """``python -m gates.unfrozen`` writes UTF-8 whatever the console's encoding: on a Windows cp1252 console the
    notes' Δ and δ raised UnicodeEncodeError before (2026-10-15)."""
    import os
    import subprocess
    import sys

    from gates import unfrozen

    out = subprocess.run([sys.executable, "-m", "gates.unfrozen"], capture_output=True, timeout=300,
                         env={**os.environ, "PYTHONIOENCODING": "cp1252"}, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")[-500:]
    text = out.stdout.decode("utf-8").replace("\r\n", "\n")
    assert text == unfrozen.render() and "Δ" in text and "δ" in text


# the refusal before PREREG -------------------------------------------------------------------------------------------
def frozen(tmp_path: Path, text: str = "# PREREG: Bottomless\n\nFrozen text.\n") -> tuple[Path, str]:
    p = tmp_path / "PREREG.md"
    p.write_text(text, encoding="utf-8", newline="\n")
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_prereg_guard(tmp_path):
    p, sha = frozen(tmp_path)
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg(None, p, check_git=False)
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg(sha, tmp_path / "missing.md", check_git=False)
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg("0" * 64, p, check_git=False)
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg(sha[:8], p, check_git=False)  # too short a prefix
    assert ev.require_frozen_prereg(sha[:12], p, check_git=False)["prereg_sha256"] == sha
    (tmp_path / "d").mkdir()
    d, dsha = frozen(tmp_path / "d", "# PREREG: Bottomless (DRAFT)\n\n**DRAFT. Not frozen, not approved.**\n")
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg(dsha, d, check_git=False)
    with pytest.raises(ev.PreregRefused):  # outside a git work tree, or not committed: not frozen
        ev.require_frozen_prereg(sha, p, check_git=True)


def test_repository_prereg_is_not_frozen_today():
    """Today the repository has no frozen PREREG, so no real record can be scored."""
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg("0" * 64)


def test_loader_refuses_before_opening_any_record(tmp_path):
    with pytest.raises(ev.PreregRefused):
        ev.load_loops(["any-run"], tmp_path / "nowhere", prereg_version=None)
    with pytest.raises(ev.PreregRefused):
        ev.run("x", synthetic=False, input_runs=["any-run"], raw_root=tmp_path / "nowhere", prereg_version=None)
    assert ev.main(["--run-id", "x", "--input-run", "any-run", "--raw-root", str(tmp_path / "nowhere"),
                    "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


# the record loader on synthetic loop logs ---------------------------------------------------------------------------
def synthetic_run(tmp_path: Path, headroom: float | None = None) -> tuple[Path, list]:
    from dataclasses import replace

    from synthetic_logs import EDIT, make_spec, simulate, write_run

    loops = []
    for d, seed in ((0, 1), (1, 2)):
        rule = {} if headroom is None else {"accept_predict_headroom": headroom}
        spec = make_spec(None, draws=[d], K=20, max_attempts=40, shadow_R=4, prefix_rows=2000, **rule)
        model = EDIT if headroom is None else replace(EDIT, p_slow=0.3)
        recs, arrays, info = simulate(model, spec, np.random.default_rng(seed))
        loops.append((spec, recs, arrays, info))
    write_run(tmp_path, "syn-run", loops)
    return tmp_path / "raw", loops


def test_loader_reads_the_record_format(tmp_path):
    from gates import is_edit

    raw, loops = synthetic_run(tmp_path)
    p, sha = frozen(tmp_path)
    rep: dict = {}
    got = list(ev.load_loops(["syn-run"], raw, prereg_version=sha, prereg_path=p, check_git=False,
                             exploratory=False, report=rep, settings=SYN))
    assert rep["loops"] == 2 and rep["prereg"]["prereg_sha256"] == sha
    for lp, (spec, recs, arrays, info) in zip(got, sorted(loops, key=lambda x: x[1][0]["loop_id"])):
        edits = [r for r in recs if is_edit(r, spec["arm"])]
        assert sorted(lp.truth) == [r["a"] for r in edits] and [e.a for e in lp.proposals] == [r["a"] for r in edits]
        by_a = {r["a"]: r for r in recs}
        for e in lp.proposals:
            r = by_a[e.a]
            par = arrays[r["parent_attempt"]]
            assert e.dV == r["dV"] and np.allclose(e.v_diff, par["v_ll"] - arrays[e.a]["v_ll"])
            assert np.allclose(e.tr_diff, par["tr_ll"] - arrays[e.a]["tr_ll"])
            assert lp.truth[e.a].label == r["label"] and lp.truth[e.a].dT == r["dT_ll"]
            assert e.prior_accepts == sum(1 for x in recs if 0 < x["a"] < e.a and x["accepted"])
        assert lp.ctx.sigma0 == info["sigma0_ll"] and lp.ctx.K == spec["K"]
        assert lp.draw == spec["draw"] and isinstance(lp.draw, int)  # the joint draw's cell (item 1)
        n = spec["n_val"]  # Thresholdout's default unit: the starter's (index 0) per-row V losses on the n rows
        assert lp.ctx.starter_sd == pytest.approx(float(np.asarray(arrays[0]["v_ll"][:n]).std(ddof=1)))
    tab = ev.build_table(got)
    assert tab.n.size == sum(len(lp.truth) for lp in got)


def test_loader_edit_flag_under_the_headroom_rule(tmp_path):
    raw, loops = synthetic_run(tmp_path, headroom=0.8)
    p, sha = frozen(tmp_path)
    blocked = sum(1 for _, recs, _, _ in loops for r in recs if r.get("accept_blocked") and r["would_accept"])
    counts = {}
    for flag in ("accepted", "would_accept"):
        got = list(ev.load_loops(["syn-run"], raw, prereg_version=sha, prereg_path=p, check_git=False,
                                 settings=EvalSettings(edit_flag=flag, **SYN_SCOPE)))
        counts[flag] = sum(len(lp.truth) for lp in got)
    assert blocked > 0 and counts["would_accept"] == counts["accepted"] + blocked


def test_loader_refuses_mismatched_arrays(tmp_path):
    raw, loops = synthetic_run(tmp_path)
    p, sha = frozen(tmp_path)
    d = next((raw / "syn-run" / "loops").iterdir())
    lines = (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(x) for x in lines]
    i = next(i for i, r in enumerate(recs) if r["a"] > 0 and r["accepted"])
    recs[i]["dV"] += 0.01
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    with pytest.raises(ev.EvalRefused):
        list(ev.load_loops(["syn-run"], raw, prereg_version=sha, prereg_path=p, check_git=False, settings=SYN))


def test_structure_counts_only(tmp_path):
    from gates import is_edit

    raw, loops = synthetic_run(tmp_path, headroom=0.8)
    res = ev.structure("syn-run", raw)
    c = res["per_n"]["200"]
    assert c["loops"] == 2 and c["loops_done"] == 2 and c["loops_with_sigma0"] == 2
    assert c["loops_with_starter_v_ll"] == 2
    acc = sum(1 for spec, recs, _, _ in loops for r in recs if is_edit(r, spec["arm"], "accepted"))
    would = sum(1 for spec, recs, _, _ in loops for r in recs if is_edit(r, spec["arm"], "would_accept"))
    assert c["edits_accepted"] == acc and c["edits_would_accept"] == would
    assert c["edits_blocked_by_headroom"] == would - acc
    for k in ("field_dV", "field_sd_dV", "field_label", "child_array_v_ll", "child_array_v_err",
              "child_array_tr_ll", "parent_array_v_ll", "child_v_rows_equal_n", "parent_v_rows_equal_n",
              "child_parent_tr_rows_equal"):
        assert c[k] == would, k
    text = json.dumps(res)
    assert "auc" not in text.lower() and "fpr" not in text.lower() and "label_true" not in text


# added by the adversarial review (2026-10-12): rules the tests above did not pin --------------------------------------
def test_subset_matched_target_is_the_reference_share_on_the_gate_edits():
    """The matched target of a gate scored on part of the edits is the reference's share on those edits (S_g), not
    on all of the stratum's edits: here 1/4 on S_g against 1/2 on all six."""
    lp = loop_of("L", "i", 50, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], [1, 0, 1, 0, 1, 0],
                 dTs=[0.03, -0.01, 0.02, -0.02, 0.05, 0.0])
    ext = [{"gate": "half", "loop_id": "L", "a": a, "score": s, "accept": False}
           for a, s in zip((1, 4, 5, 6), (1.0, 4.0, 3.0, 2.0))]
    tab = ev.build_table([lp], GateSettings(), ext)
    tab.accepts["effect_size_k1"][:] = [True, True, True, False, False, False]
    e = ev.evaluate(tab, EvalSettings(bootstrap=0))["strata"]["pooled"]["gates"]["half"]
    assert e["edit_set"] == "subset" and e["n_edits"] == 4
    assert e["matched_rate"] == pytest.approx(0.25)
    # one of four accepted: edit 4 (score 4, label 0, dT -0.02); gain over S_g's total dT 0.06
    assert e["matched_fpr"] == pytest.approx(1.0)
    assert e["matched_gain"] == pytest.approx(-0.02 / 0.06)
    # the reference on the same four edits accepts edit 1 only (label 1)
    assert e["matched_fpr_ref"] == pytest.approx(0.0) and e["matched_gain_ref"] == pytest.approx(0.03 / 0.06)


def test_bootstrap_recomputes_the_matched_target_in_each_replicate():
    """In every replicate the target is the reference's own share on the resampled edits, so the reference at the
    matched rate is the reference at its own rule (its score has no ties at its threshold), replicate by replicate;
    the share itself moves with the resample."""
    loops = known_loops()
    tab = ev.build_table(loops)
    rng = np.random.default_rng(11)
    tab.accepts["effect_size_k1"][:] = rng.random(tab.n.size) < 0.5  # a reference with a share well inside (0, 1)
    tab.scores["effect_size_k1"][:] = np.where(tab.accepts["effect_size_k1"], 1.0, -1.0) + rng.random(tab.n.size)
    res = ev.evaluate(tab, EvalSettings(bootstrap=200, chunk=50))
    for st in res["strata"].values():
        ref = st["gates"]["effect_size_k1"]
        assert ref["matched_rate_ci"]["lo"] < ref["matched_rate_ci"]["hi"]
        assert ref["matched_rate_ci"] == pytest.approx(ref["native_rate_ci"])
        for k in ("fpr", "gain"):
            assert ref[f"matched_{k}_ci"] == pytest.approx(ref[f"native_{k}_ci"])


def test_bootstrap_resamples_whole_loops_within_resampled_instances(monkeypatch):
    """Edits are clustered by loop and loops by (instance, draw) cell: in every replicate all edits of a loop carry
    the same weight, and each drawn instance brings as many cell draws as it has cells (instances first, then cells
    within them; here every cell has one loop per n, so in the all-n stratum each instance draw brings its loops'
    count in loop weight)."""
    tab = ev.build_table(known_loops())
    seen = []
    real = ev._gate_metrics

    def spy(rk, rk_ref, y, dT, acc, acc_ref, W, rates):
        if W.shape[0] > 1:
            seen.append(W.copy())
        return real(rk, rk_ref, y, dT, acc, acc_ref, W, rates)

    monkeypatch.setattr(ev, "_gate_metrics", spy)
    ev.evaluate_stratum(tab, np.ones(tab.n.size, bool), "pooled", EvalSettings(bootstrap=200, chunk=200))
    W = seen[0]  # the first gate (greedy) is scored on every edit, in table order
    assert W.shape == (200, tab.n.size)
    loops = sorted(set(tab.loop.tolist()))
    mult = np.stack([W[:, tab.loop == lid][:, 0] for lid in loops], axis=1)
    for j, lid in enumerate(loops):
        assert (W[:, tab.loop == lid] == mult[:, [j]]).all()  # a loop's edits are never split
    insts = sorted(set(tab.instance.tolist()))
    of = {lid: tab.instance[tab.loop == lid][0] for lid in loops}
    draws = np.stack([mult[:, [j for j, lid in enumerate(loops) if of[lid] == i]].sum(axis=1)
                      / sum(1 for lid in loops if of[lid] == i) for i in insts], axis=1)
    assert np.array_equal(draws, np.round(draws))  # whole instances are drawn
    assert (draws.sum(axis=1) == len(insts)).all()
    assert (draws != 1).any()  # and resampled, not kept once each


def test_null_external_score_ranks_below_every_scored_edit():
    lp = loop_of("L", "i", 50, [0.4, 0.3, 0.2, 0.1], [0, 1, 0, 1])
    ext = [{"gate": "g", "loop_id": "L", "a": a, "score": s, "accept": False}
           for a, s in zip((1, 2, 3, 4), (None, -1.0, -2.0, 5.0))]
    tab = ev.build_table([lp], GateSettings(), ext)
    assert tab.scores["g"].tolist() == [-math.inf, -1.0, -2.0, 5.0]
    e = ev.evaluate(tab, EvalSettings(bootstrap=0))["strata"]["pooled"]["gates"]["g"]
    assert e["n_edits"] == 4 and e["edit_set"] == "all"
    assert e["auc"] == pytest.approx(1.0)


def test_prereg_guard_reads_the_title_line(tmp_path):
    p, sha = frozen(tmp_path, "# PREREG: Bottomless (DRAFT)\n\nFrozen text otherwise.\n")
    with pytest.raises(ev.PreregRefused):
        ev.require_frozen_prereg(sha, p, check_git=False)


def test_prereg_guard_needs_a_committed_unchanged_file(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    (tmp_path / "other.txt").write_text("x\n", encoding="utf-8")
    git("add", "other.txt")
    git("commit", "-q", "-m", "first")
    p, sha = frozen(tmp_path)
    with pytest.raises(ev.PreregRefused):  # untracked
        ev.require_frozen_prereg(sha, p, check_git=True)
    git("add", "PREREG.md")
    git("commit", "-q", "-m", "freeze")
    assert ev.require_frozen_prereg(sha, p, check_git=True)["prereg_sha256"] == sha
    p2, sha2 = frozen(tmp_path, "# PREREG: Bottomless\n\nFrozen text, edited after the commit.\n")
    with pytest.raises(ev.PreregRefused):  # changed after the commit
        ev.require_frozen_prereg(sha2, p2, check_git=True)
    git("add", "PREREG.md")
    with pytest.raises(ev.PreregRefused):  # staged, not committed
        ev.require_frozen_prereg(sha2, p2, check_git=True)


def test_loader_opens_no_record_of_an_existing_run_before_the_guard(tmp_path, monkeypatch):
    raw, _ = synthetic_run(tmp_path)
    (tmp_path / "d").mkdir()
    d, dsha = frozen(tmp_path / "d", "# PREREG: Bottomless (DRAFT)\n\n**DRAFT. Not frozen, not approved.**\n")
    opened = []
    for name in ("_loop_dirs", "_read_json", "_records", "_arrays"):
        real = getattr(ev, name)
        monkeypatch.setattr(ev, name, lambda *a, _r=real, _n=name, **k: (opened.append(_n), _r(*a, **k))[1])
    for version, path in ((None, d), (dsha, d)):
        with pytest.raises(ev.PreregRefused):
            ev.load_loops(["syn-run"], raw, prereg_version=version, prereg_path=path, check_git=False)
        with pytest.raises(ev.PreregRefused):
            ev.run("x", synthetic=False, input_runs=["syn-run"], raw_root=raw, prereg_version=version,
                   prereg_path=path, check_git=False)
    assert opened == []


def test_structure_reads_no_value(tmp_path):
    """The dry run's output is the same when every label, loss difference and true gain in the records changes."""
    raw, _ = synthetic_run(tmp_path, headroom=0.8)
    before = ev.structure("syn-run", raw)
    for d in (raw / "syn-run" / "loops").iterdir():
        f = d / "proposals.jsonl"
        recs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in recs:
            if isinstance(r.get("label"), bool):
                r["label"] = not r["label"]
            for k in ("dV", "sd_dV", "dT_ll", "dT_full", "delta"):
                if isinstance(r.get(k), float):
                    r[k] = -r[k] - 1.0
        f.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert ev.structure("syn-run", raw) == before


# the luna F1 grid only (open-items item 14, decided 2026-10-15) -------------------------------------------------------
LUNA = {"label": "luna-flex", "kind": "llm", "provider": "openai", "model": "gpt-6-luna", "reasoning_effort": "medium",
        "max_tokens": 16000, "tier": "flex", "temperature": None}


def _respec(d: Path, **over) -> None:
    """Rewrite one synthetic loop's spec.json (its records unchanged): a stand-in for a loop of another design."""
    p = d / "spec.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **over}), encoding="utf-8")


def test_the_evaluator_reads_only_the_luna_grid_by_default(tmp_path):
    """The evaluator's default filter is the runners' (``gates.common.in_scope`` on the luna F1 grid: F1, llm, D1,
    K = 100, proposer model exactly gpt-6-luna): a loop of that design is evaluated, and a loop that differs in any
    one field is skipped and counted by that field; the dry run's ``loops_in_scope`` counts the same loops."""
    from gates import common
    from harness.config import LoopSpec

    raw, _ = synthetic_run(tmp_path)
    p, sha = frozen(tmp_path)
    d0, d1 = sorted((raw / "syn-run" / "loops").iterdir())
    scripted = json.loads((d1 / "spec.json").read_text(encoding="utf-8"))["proposer"]
    luna = {"proposer": LUNA, "K": 100, "disclosure": "D1", "arm": "F1"}
    _respec(d0, **luna)
    cases = {"disclosure D2": {"disclosure": "D2"}, "K 300": {"K": 300},
             "proposer_model gpt-6-luna-mini": {"proposer": {**LUNA, "model": "gpt-6-luna-mini"}},
             "proposer_kind scripted": {"proposer": scripted}, "arm F0": {"arm": "F0"}}
    for why, over in cases.items():
        _respec(d1, **{**luna, **over})
        rep: dict = {}
        got = list(ev.load_loops(["syn-run"], raw, prereg_version=sha, prereg_path=p, check_git=False, report=rep))
        assert [lp.ctx.loop_id for lp in got] == [d0.name] and dict(rep["skipped"]) == {why: 1}, why
        assert rep["scope"] == common.loop_filter(EvalSettings())
        sp = LoopSpec.from_json(json.loads((d1 / "spec.json").read_text(encoding="utf-8")))
        assert common.scope_miss(sp, **EvalSettings().scope) == why and not common.in_scope(sp, **EvalSettings().scope)
        assert sum(c["loops_in_scope"] for c in ev.structure("syn-run", raw)["per_n"].values()) == 1
    _respec(d1, **luna)
    got = list(ev.load_loops(["syn-run"], raw, prereg_version=sha, prereg_path=p, check_git=False))
    assert sorted(lp.ctx.loop_id for lp in got) == [d0.name, d1.name]
    assert EvalSettings().scope == {"arms": ("F1",), "kinds": ("llm",), "disclosures": ("D1",), "Ks": (100,),
                                    "models": ("gpt-6-luna",)}
    for bad in (dict(disclosures=()), dict(arms=None), dict(Ks=[100])):
        with pytest.raises(ValueError):
            EvalSettings(**bad)


# the replicates' export (open-items items 2, 6, 7 and 12's condition 3) -----------------------------------------------
def subset_table() -> ev.EditTable:
    """The known loops with one external gate on every edit and one on about half (a subset gate, as Occam's)."""
    loops = known_loops()
    ext = external_rows(loops, "every", lambda tr: tr.dT) + \
        external_rows(loops, "half", lambda tr: -tr.dT, keep=lambda a: a % 2 == 0)
    return ev.build_table(loops, GateSettings(), ext)


def test_the_exported_replicates_reproduce_the_evaluators_intervals():
    tab = subset_table()
    s = EvalSettings(bootstrap=120, chunk=50)
    summ, rep = ev.evaluate_replicates(tab, s)
    assert json.dumps(summ, sort_keys=True) == json.dumps(ev.evaluate(tab, s), sort_keys=True)  # the sink adds nothing
    assert rep.strata() == list(summ["strata"]) and rep.index["B"] == 120 and rep.index["primary"] is False
    n = 0
    for st, sv in summ["strata"].items():
        assert "seed" not in rep.index["strata"][st] and rep.index["seed"] == ev.bootstrap_seed(s)
        assert rep.gates(st) == [g for g, e in sv["gates"].items() if e.get("n_edits")]
        for g in rep.gates(st):
            e = sv["gates"][g]
            info = rep.index["strata"][st]["gates"][g]
            assert (info["n_edits"], info["n_loops"], info["edit_set"]) == (e["n_edits"], e["n_loops"], e["edit_set"])
            for m in ev.REPLICATE_METRICS:
                reps = rep.reps(st, g, m)
                assert reps.shape == (120,) and rep.point(st, g, m) == e[m]
                assert ev._interval(reps, s.ci) == e[f"{m}_ci"], (st, g, m)
                ok = reps[~np.isnan(reps)]  # a reader's percentile interval (inference.Boot, undefined "drop")
                if ok.size:
                    assert [np.quantile(ok, 0.025), np.quantile(ok, 0.975)] == \
                        pytest.approx([e[f"{m}_ci"]["lo"], e[f"{m}_ci"]["hi"]], abs=1e-12)
                n += 1
        assert rep.same_edits(st, "greedy", "every") and not rep.same_edits(st, "every", "half")
        assert rep.index["strata"][st]["gates"]["half"]["edit_set"] == "subset"
    assert n == len(rep.arrays) > 0
    # a paired contrast between two gates of one stratum: replicate by replicate, on the same resample
    d = rep.reps("pooled", "every", "matched_dfpr") - rep.reps("pooled", "split_validation", "matched_dfpr")
    assert d.shape == (120,) and np.isfinite(d).any()


def test_the_resamples_can_be_rebuilt_from_the_index():
    """``Replicates``' step 5: the index's cells, the strata's cells and the one seed rebuild the multiplicities, and
    with them every exported array of a gate (here the subset gate, on its own edits)."""
    tab = subset_table()
    s = EvalSettings(bootstrap=80, chunk=30)
    _, rep = ev.evaluate_replicates(tab, s)
    st = rep.index["strata"]["n=100"]
    Wc = ev.cluster_multiplicities([c["instance"] for c in rep.index["cells"]], rep.index["B"],
                                   ev.bootstrap_rng(rep.index["seed"]))
    W = Wc[:, st["cells"]]
    assert np.array_equal(W, rep.multiplicities("n=100")) and np.array_equal(Wc, rep.multiplicities())
    mask = (tab.n == 100) & tab.resolved & tab.has("half") & tab.has("effect_size_k1")
    lp = np.searchsorted(np.array(st["loops"]), tab.loop[mask])
    got = ev._gate_metrics(ev.Ranked(tab.scores["half"][mask]), ev.Ranked(tab.scores["effect_size_k1"][mask]),
                           tab.label[mask], tab.dT[mask], tab.accepts["half"][mask],
                           tab.accepts["effect_size_k1"][mask], W[:, lp], [("matched", None)])
    for m in ev.REPLICATE_METRICS:
        assert np.array_equal(np.where(np.isfinite(got[m]), got[m], np.nan), rep.reps("n=100", "half", m),
                              equal_nan=True), m
    assert ev.edit_set_sha256(tab.loop[mask], tab.a[mask]) == st["gates"]["half"]["edit_set_sha256"]


def test_seed_namespaces_give_distinct_streams_and_each_reproduces():
    """Open-items item 12 (the A3 review): the SCM and real-data evaluations take different documented seed strings,
    so their resamples differ; the same namespace gives the same replicates (whatever the chunking); a larger B
    extends a smaller one."""
    tab = ev.build_table(known_loops())
    a = ev.evaluate_replicates(tab, EvalSettings(bootstrap=60, chunk=25))[1]
    b = ev.evaluate_replicates(tab, EvalSettings(bootstrap=60, chunk=7))[1]
    r = ev.evaluate_replicates(tab, EvalSettings(bootstrap=60, chunk=25, seed_namespace="real"))[1]
    big = ev.evaluate_replicates(tab, EvalSettings(bootstrap=150, chunk=25))[1]
    assert a.index["seed"]["string"] == "20261016/bootstrap/scm/joint"
    assert r.index["seed"]["string"] == "20261016/bootstrap/real/joint"
    assert ev.bootstrap_seed(EvalSettings())["parts"] == ["bootstrap", "scm", "joint"]
    assert set(a.arrays) == set(b.arrays) == set(r.arrays) == set(big.arrays)
    for k in a.arrays:
        assert np.array_equal(a.arrays[k], b.arrays[k], equal_nan=True), k
        assert np.array_equal(a.arrays[k], big.arrays[k][:60], equal_nan=True), k
    differ = [k for k in a.arrays if not np.array_equal(a.arrays[k], r.arrays[k], equal_nan=True)]
    assert len(differ) > len(a.arrays) // 2
    assert a.index["cells"] == r.index["cells"] and a.index["seed"] != r.index["seed"]
    for st in a.strata():
        sa, sr = a.index["strata"][st], r.index["strata"][st]
        assert sa["loops"] == sr["loops"] and sa["cells"] == sr["cells"]
        assert not np.array_equal(a.multiplicities(st), r.multiplicities(st))
        assert np.array_equal(a.multiplicities(st), big.multiplicities(st)[:60])
    assert tuple(ev.SEED_NAMESPACES) == ("scm", "real") and EvalSettings().seed_namespace == "scm"
    with pytest.raises(ValueError):
        EvalSettings(seed_namespace="pilot")


def test_replicates_round_trip_and_refusals(tmp_path, monkeypatch):
    tab = subset_table()
    small = EvalSettings(bootstrap=40, chunk=40, primary_bootstrap=40)
    _, rep = ev.evaluate_replicates(tab, small)
    # "primary" compares B with the module's fixed 20,000, not with the settable primary_bootstrap (review finding)
    assert rep.index["primary"] is False and rep.index["primary_minimum"] == 20_000
    with monkeypatch.context() as m:
        m.setattr(ev, "PRIMARY_BOOTSTRAP", 40)  # only a test can lower the fixed count
        assert ev.evaluate_replicates(tab, small)[1].index["primary"] is True
    w = ev.write_replicates(tmp_path / "r", rep)
    back = ev.read_replicates(tmp_path / "r")
    assert back.index["strata"] == json.loads(json.dumps(ev._clean(rep.index["strata"])))
    assert set(back.arrays) == set(rep.arrays) and all(
        np.array_equal(back.arrays[k], rep.arrays[k], equal_nan=True) for k in rep.arrays)
    assert w["npz_sha256"] == hashlib.sha256((tmp_path / "r" / "replicates.npz").read_bytes()).hexdigest()
    with pytest.raises(ev.EvalRefused, match="already holds"):
        ev.write_replicates(tmp_path / "r", rep)
    f = tmp_path / "r" / "replicates.npz"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ev.EvalRefused, match="sha256"):
        ev.read_replicates(tmp_path / "r")
    with pytest.raises(ev.EvalRefused):
        ev.evaluate_replicates(tab, EvalSettings(bootstrap=0))
    with pytest.raises(KeyError):
        rep.reps("pooled", "greedy", "matched_gain")  # only REPLICATE_METRICS are exported


def test_the_primary_replicate_count_and_the_cli(tmp_path, monkeypatch):
    """Row 2 (ii): 20,000 replicates for the primary contrasts, as a setting; --primary uses it, --replicates writes
    the export (here a synthetic run at a small B), and the meta records the files' sha256 and the seed strings."""
    assert EvalSettings().primary_bootstrap == ev.PRIMARY_BOOTSTRAP == 20_000 and EvalSettings().bootstrap == 2000
    seen: dict = {}
    with monkeypatch.context() as m:
        m.setattr(ev, "run", lambda *a, **k: seen.update(k))
        assert ev.main(["--run-id", "p", "--synthetic", "--primary", "--out", str(tmp_path / "p")]) == 0
        assert seen["settings"].bootstrap == 20_000 and seen["replicates_dir"] is None
        assert ev.main(["--run-id", "p", "--synthetic", "--primary", "--bootstrap", "50",
                        "--out", str(tmp_path / "q")]) == 2
        assert ev.main(["--run-id", "p", "--synthetic", "--replicates", "--seed-namespace", "real",
                        "--out", str(tmp_path / "p")]) == 0
        assert seen["settings"].seed_namespace == "real" and seen["replicates_dir"] == ev.REPLICATES_ROOT / "p"
        assert seen["settings"].bootstrap == 2000
    out, rdir = tmp_path / "o", tmp_path / "reps"
    assert ev.main(["--run-id", "syn-r", "--synthetic", "--bootstrap", "20", "--replicates", "--replicates-dir",
                    str(rdir), "--out", str(out)]) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    rp = ev.read_replicates(rdir)
    assert meta["replicates"]["npz_sha256"] == rp.index["npz_sha256"] and meta["replicates"]["B"] == 20
    assert meta["bootstrap_seed"] == "20261016/bootstrap/scm/joint" and rp.index["run_id"] == "syn-r"
    assert "seeds" not in meta and meta["resampling"] == ev.RESAMPLING
    assert meta["settings"]["proposer_models"] == ["gpt-6-luna"] and meta["settings"]["seed_namespace"] == "scm"
    assert ev.main(["--run-id", "syn-r", "--synthetic", "--bootstrap", "20", "--replicates", "--replicates-dir",
                    str(rdir), "--out", str(tmp_path / "o2")]) == 2  # never overwrites an export


# the review of 2026-10-15: pairs on the edits both gates carry, the mixed models' per-edit inputs, the namespaces ----
def pair_table() -> tuple[list, ev.EditTable]:
    """The known loops with Occam B = 32 and fresh-seed replay as external gates on overlapping, different edits."""
    loops = known_loops()
    ext = external_rows(loops, "occam_B32", lambda tr: tr.dT + (0.004 if tr.label else 0.0),
                        keep=lambda a: a % 2 == 0) + \
        external_rows(loops, "fresh_seed", lambda tr: -abs(tr.dT - 0.004), keep=lambda a: a % 3 != 0)
    return ext, ev.build_table(loops, GateSettings(), ext)


def test_the_default_pair_names_are_the_result_rows_names():
    from gates import occam, replay

    assert EvalSettings().pairs == (ev.OCCAM_FRESH_SEED,)
    assert ev.OCCAM_FRESH_SEED == (occam.result_gate(32), replay.RESULT_GATE["fresh-seed"])
    for bad in (("a",), ("a", "a"), ("a/b", "c"), ("a&b", "c")):
        with pytest.raises(ValueError):
            EvalSettings(pairs=(bad,))
    with pytest.raises(ValueError):
        EvalSettings(pairs=(("a", "b"), ("a", "b")))
    assert EvalSettings(pairs=()).to_json()["pairs"] == []
    assert EvalSettings().to_json()["pairs"] == [list(ev.OCCAM_FRESH_SEED)]


def test_a_pair_is_evaluated_on_the_edits_both_gates_carry(tmp_path):
    """Rows 3 and 43: H3's Occam statement on the edits that carry both gates. The pair's numbers and replicates are
    those of an evaluation in which both gates carry exactly those edits (the stratum's loops, and so its resamples,
    are the same), and they are readable when the two gates scored different edits."""
    ext, tab = pair_table()
    s = EvalSettings(bootstrap=90, chunk=40)
    summ, rep = ev.evaluate_replicates(tab, s)
    both = {(r["loop_id"], r["a"]) for r in ext if r["gate"] == "occam_B32"} & \
        {(r["loop_id"], r["a"]) for r in ext if r["gate"] == "fresh_seed"}
    tab2 = ev.build_table(known_loops(), GateSettings(), [r for r in ext if (r["loop_id"], r["a"]) in both])
    summ2, rep2 = ev.evaluate_replicates(tab2, s)
    name = ev.pair_name(*ev.OCCAM_FRESH_SEED)
    assert name == "occam_B32&fresh_seed"
    for st, sv in summ["strata"].items():
        p, sv2 = sv["pairs"][name], summ2["strata"][st]
        assert not rep.same_edits(st, "occam_B32", "fresh_seed") and rep.pairs(st) == [name]
        assert rep2.same_edits(st, "occam_B32", "fresh_seed")
        assert rep.index["strata"][st]["loops"] == rep2.index["strata"][st]["loops"]
        assert p["n_edits"] == sv2["gates"]["occam_B32"]["n_edits"] > 0
        assert p["n_edits"] < min(sv["gates"][g]["n_edits"] for g in ev.OCCAM_FRESH_SEED)
        info = rep.index["strata"][st]["pairs"][name]
        assert info["edit_set_sha256"] == rep2.index["strata"][st]["gates"]["occam_B32"]["edit_set_sha256"]
        for g in ev.OCCAM_FRESH_SEED:
            e2 = sv2["gates"][g]
            for m in ev.REPLICATE_METRICS:
                assert p["per_gate"][g][m] == e2[m] == rep.pair_point(st, ev.OCCAM_FRESH_SEED, g, m), (st, g, m)
                assert np.array_equal(rep.pair_reps(st, name, g, m), rep2.reps(st, g, m), equal_nan=True), (st, g, m)
                assert p["per_gate"][g][f"{m}_ci"] == e2[f"{m}_ci"]
        d = rep.pair_reps(st, name, "occam_B32", "auc") - rep.pair_reps(st, name, "fresh_seed", "auc")
        assert p["auc_diff"] == pytest.approx(sv2["gates"]["occam_B32"]["auc"] - sv2["gates"]["fresh_seed"]["auc"])
        assert p["auc_diff_ci"] == ev._interval(d, s.ci)
    # the export round trip carries the pairs, and the reader checks their arrays as the gates'
    ev.write_replicates(tmp_path / "r", rep)
    back = ev.read_replicates(tmp_path / "r")
    assert back.pairs("pooled") == [name] and np.array_equal(
        back.pair_reps("pooled", name, "fresh_seed", "auc"), rep.pair_reps("pooled", name, "fresh_seed", "auc"),
        equal_nan=True)
    with pytest.raises(KeyError):
        rep.pair_reps("pooled", name, "fresh_seed", "matched_gain")
    # a pair whose gate was not computed is reported, not exported; with no bootstrap, points only
    summ3, rep3 = ev.evaluate_replicates(subset_table(), s)
    assert summ3["strata"]["pooled"]["pairs"][name] == {"gates": list(ev.OCCAM_FRESH_SEED), "n_edits": 0,
                                                         "missing": list(ev.OCCAM_FRESH_SEED)}
    assert rep3.pairs("pooled") == []
    p0 = ev.evaluate(tab, EvalSettings(bootstrap=0))["strata"]["pooled"]["pairs"][name]
    assert "auc_diff_ci" not in p0 and p0["auc_diff"] == summ["strata"]["pooled"]["pairs"][name]["auc_diff"]
    md = ev.render(ev._committed(summ), {"run_id": "x", "settings": s.to_json(), "unfrozen": []})
    assert "Pair `occam_B32&fresh_seed` on the" in md


def test_greedys_exported_fpr_is_h4s_comparator_on_the_same_resamples():
    """``Replicates``' step 3 (H4): greedy is exported, accepts every greedy-accepted edit, and its native_fpr in each
    replicate is the weighted share of edits with dT <= delta on the stratum's resamples, paired with any gate that
    scores every edit."""
    tab = subset_table()
    s = EvalSettings(bootstrap=70, chunk=30)
    _, rep = ev.evaluate_replicates(tab, s)
    for st in rep.strata():
        sd = rep.index["strata"][st]
        W = rep.multiplicities(st)
        mask = ev.strata_masks(tab, s)[st] & tab.resolved
        assert tab.accepts["greedy"][mask].all()
        lp = np.searchsorted(np.array(sd["loops"]), tab.loop[mask])
        Wm = W[:, lp]
        want = (Wm * ~tab.label[mask]).sum(axis=1) / Wm.sum(axis=1)
        assert np.allclose(rep.reps(st, "greedy", "native_fpr"), want, rtol=0, atol=1e-12)
        assert rep.same_edits(st, "greedy", "every") and rep.index["strata"][st]["gates"]["greedy"]["edit_set"] == "all"


def test_matched_points_reproduce_the_evaluators_points():
    """Row 49 (2) and item 6's per-edit inputs (``matched_points``): the matched weights at the stratum's
    full-sample target give matched_fpr and matched_dfpr (summed per loop, then over the loops), the own-rule
    acceptances give native_fpr, and the edit set is the gate's own (the replicates index's sha256)."""
    tab = subset_table()
    s = EvalSettings(bootstrap=20, chunk=20)
    summ, rep = ev.evaluate_replicates(tab, s)
    masks = ev.strata_masks(tab, s)
    checked = 0
    for st, sv in summ["strata"].items():
        for g in rep.gates(st):
            e, mp = sv["gates"][g], ev.matched_points(tab, masks[st], g, s)
            assert mp["edit_set_sha256"] == rep.index["strata"][st]["gates"][g]["edit_set_sha256"]
            assert mp["w_gate"].sum() == pytest.approx(mp["m"]) and mp["w_ref"].sum() == pytest.approx(mp["m"])
            neg = ~mp["label"]
            assert mp["m"] / mp["label"].size == pytest.approx(e["matched_rate"])
            if mp["m"] > 0:
                per_loop = {lid: float(((mp["w_gate"] - mp["w_ref"]) * neg)[mp["loop"] == lid].sum())
                            for lid in dict.fromkeys(mp["loop"].tolist())}
                assert sum(per_loop.values()) / mp["m"] == pytest.approx(e["matched_dfpr"], abs=1e-12)
                assert float((mp["w_gate"] * neg).sum()) / mp["m"] == pytest.approx(e["matched_fpr"], abs=1e-12)
            if mp["accept_gate"].any():
                assert float((mp["accept_gate"] & neg).sum() / mp["accept_gate"].sum()) == \
                    pytest.approx(e["native_fpr"], abs=1e-12)
            checked += 1
    assert checked == sum(len(rep.gates(st)) for st in rep.strata()) > 0
    with pytest.raises(ev.EvalRefused):
        ev.matched_points(tab, masks["pooled"], "no-such-gate", s)


def test_the_seed_namespace_must_match_the_loops_data_namespace(tmp_path):
    """The review of 2026-10-15: 'scm' takes only the SCM data namespaces (main, pilot), 'real' refuses them, and
    the replicates index records the loops' data namespaces."""
    raw, _ = synthetic_run(tmp_path)
    p, sha = frozen(tmp_path)
    kw = dict(prereg_version=sha, prereg_path=p, check_git=False)
    assert len(list(ev.load_loops(["syn-run"], raw, settings=SYN, **kw))) == 2  # the fixture's pilot namespace
    real = EvalSettings(**SYN_SCOPE, seed_namespace="real")
    with pytest.raises(ev.EvalRefused, match="seed namespace 'real'"):
        list(ev.load_loops(["syn-run"], raw, settings=real, **kw))
    d0, d1 = sorted((raw / "syn-run" / "loops").iterdir())
    for d in (d0, d1):
        _respec(d, namespace="real-openml")  # a stand-in for a real-data namespace (none exists yet)
    assert len(list(ev.load_loops(["syn-run"], raw, settings=real, **kw))) == 2
    with pytest.raises(ev.EvalRefused, match="seed namespace 'scm'"):
        list(ev.load_loops(["syn-run"], raw, settings=SYN, **kw))
    for d in (d0, d1):
        _respec(d, namespace="pilot")
    ev.run("ns", synthetic=False, input_runs=["syn-run"], raw_root=raw,
           settings=EvalSettings(**SYN_SCOPE, bootstrap=10, chunk=10), replicates_dir=tmp_path / "reps", **kw)
    rp = ev.read_replicates(tmp_path / "reps")
    assert rp.index["loop_namespaces"] == ["pilot"] and rp.index["seed_namespace"] == "scm"
    ev.check_seed_namespace("scm", "main")
    with pytest.raises(ev.EvalRefused):
        ev.check_seed_namespace("real", "main")


# the joint draw (docs/prereg-open-items-2.md item 1, decided 2026-10-15) ------------------------------------------------
def test_the_joint_draw_at_one_n_is_the_former_per_stratum_draw():
    """At a single n, where every evaluated cell has one done F1 loop with at least one resolved edit there (as in
    these loops), the joint draw's loop multiplicities are the former two-stage draw over that stratum's loops
    (instances, then loops), given the same generator: the same scheme, so the same distribution. Only then: a cell
    whose loop at that n has no resolved edit, or an instance with no edit there, is drawn with no weight, where the
    former draw left it out (``test_an_edit_less_cell_departs_from_the_former_draw``). The cells are the (instance,
    draw) pairs, each loop gets its cell's multiplicity, and the index records one loop per cell and n."""
    tab = ev.build_table(known_loops())
    s = EvalSettings(bootstrap=300, chunk=100)
    joint = ev.joint_draw(tab, s)
    assert joint.cells == [{"instance": f"inst{i}", "namespace": "synthetic", "draw": j} for i in range(3)
                           for j in range(2)]
    assert ev.max_loops_per_cell_and_n(tab) == 1
    for n in (100, 400):
        idx = np.flatnonzero((tab.n == n) & tab.resolved)
        loops, _, cell = joint.loops(idx, tab)
        inst = [tab.instance[tab.loop == lid][0] for lid in loops]
        old = ev.cluster_multiplicities(inst, s.bootstrap, ev.bootstrap_rng(ev.bootstrap_seed(s)))
        assert sorted(cell.tolist()) == list(range(6))  # one loop per cell at this n
        assert np.array_equal(joint.W[:, cell], old)
        # and so the stratum's intervals are those of the former per-stratum scheme on that generator
        res = ev.evaluate_stratum(tab, tab.n == n, f"n={n}", s, joint=joint)
        assert res["n_cells"] == 6 and res["n_loops"] == 6


def test_the_strata_share_the_cell_draw_and_are_correlated():
    """Every stratum takes its loops of one cell draw: in each replicate a draw's loops at n = 100 and 400 carry its
    cell's multiplicity, the pooled stratum's loops too; so a quantity whose level is set per cell moves together in
    the two strata, replicate by replicate (independent per-stratum streams would give a correlation near 0)."""
    rng = np.random.default_rng(5)
    loops = []
    for i in range(6):
        for j in range(4):
            p = rng.choice([0.1, 0.9])  # the cell's share of true improvements, shared by its loops at both n
            for n in (100, 400):
                lab = rng.random(12) < p
                dv = np.where(lab, 0.2, 0.1) + 0.2 * rng.random(12)
                loops.append(loop_of(f"C{i}-{j}-{n}", f"inst{i}", n, dv, lab, sd=1.5, draw=j))
    tab = ev.build_table(loops)
    s = EvalSettings(bootstrap=600, chunk=200, pairs=())
    summ, rep = ev.evaluate_replicates(tab, s)
    W100, W400, Wp = rep.multiplicities("n=100"), rep.multiplicities("n=400"), rep.multiplicities("pooled")
    cells = rep.index["cells"]
    for st, W in (("n=100", W100), ("n=400", W400), ("pooled", Wp)):
        sd = rep.index["strata"][st]
        for k, (lid, c) in enumerate(zip(sd["loops"], sd["cells"])):
            assert cells[c]["instance"] == sd["instances"][k] == tab.instance[tab.loop == lid][0]
            assert cells[c]["draw"] == int(lid.split("-")[1])
    by_cell = {}
    for st, W in (("n=100", W100), ("n=400", W400), ("pooled", Wp)):
        for k, c in enumerate(rep.index["strata"][st]["cells"]):
            by_cell.setdefault(c, []).append(W[:, k])
    for c, cols in by_cell.items():
        assert len(cols) == 4 and all(np.array_equal(cols[0], x) for x in cols)  # n=100, n=400 and pooled (2 loops)
    a, b = rep.reps("n=100", "greedy", "native_fpr"), rep.reps("n=400", "greedy", "native_fpr")
    assert np.corrcoef(a, b)[0, 1] > 0.5
    perm = np.random.default_rng(0).permutation(a.size)  # what independent strata would give
    assert abs(np.corrcoef(a, b[perm])[0, 1]) < 0.2


def test_a_statistic_across_strata_is_read_replicate_by_replicate():
    """``Replicates``' step 4: a mean over two strata is formed column by column, and its interval comes from those B
    values; with strata that share cells it is wider than the interval of independently paired replicates (the
    former per-stratum streams), which understated it."""
    rng = np.random.default_rng(8)
    loops = []
    for i in range(5):
        for j in range(4):
            p = rng.choice([0.15, 0.85])
            for n in (100, 400):
                lab = rng.random(10) < p
                loops.append(loop_of(f"M{i}-{j}-{n}", f"inst{i}", n, np.where(lab, 0.3, 0.1) + 0.2 * rng.random(10),
                                     lab, sd=1.5, draw=j))
    _, rep = ev.evaluate_replicates(ev.build_table(loops), EvalSettings(bootstrap=1000, chunk=250, pairs=()))
    a, b = rep.reps("n=100", "greedy", "native_fpr"), rep.reps("n=400", "greedy", "native_fpr")
    joint = (a + b) / 2
    indep = (a + b[np.random.default_rng(1).permutation(b.size)]) / 2
    assert joint.std() > 1.2 * indep.std()
    point = (rep.point("n=100", "greedy", "native_fpr") + rep.point("n=400", "greedy", "native_fpr")) / 2
    lo, hi = np.quantile(joint, [0.025, 0.975])
    assert lo < point < hi


def test_the_joint_draw_reproduces_and_its_index_is_checked(tmp_path):
    """The same seed string gives the same draw; a loop without a draw index is a cell of its own; the reader
    refuses a v1 file and an index whose strata do not map onto the cells; a bad draw index is refused."""
    tab = ev.build_table(known_loops())
    s = EvalSettings(bootstrap=50, chunk=50)
    j1, j2 = ev.joint_draw(tab, s), ev.joint_draw(tab, s)
    assert j1.seed["string"] == "20261016/bootstrap/scm/joint" and np.array_equal(j1.W, j2.W)
    assert not np.array_equal(j1.W, ev.joint_draw(tab, EvalSettings(bootstrap=50, seed_namespace="real")).W)
    assert ev.joint_draw(tab, EvalSettings(bootstrap=0)) is None
    # loops without a draw index: each its own cell, after the instance's draws
    lone = known_loops()[:3] + [loop_of("Z", "inst0", 100, [0.3, 0.2], [1, 0])]
    cells, row_cell = ev.joint_cells(ev.build_table(lone))
    assert cells[-1] == {"instance": "inst0", "namespace": "synthetic", "draw": None, "loop": "Z"}
    assert cells[0] == {"instance": "inst0", "namespace": "synthetic", "draw": 0}
    assert (row_cell >= 0).all()
    for bad in (-1, 1.5, True, "0"):
        with pytest.raises(ev.EvalRefused):
            loop_of("B", "i", 50, [0.3], [1], draw=bad)
    _, rep = ev.evaluate_replicates(tab, s)
    assert rep.index["format"] == "bottomless-gate-replicates-v2" and rep.index["max_loops_per_cell_and_n"] == 1
    ev.write_replicates(tmp_path / "r", rep)
    js = tmp_path / "r" / "replicates.json"
    good = json.loads(js.read_text(encoding="utf-8"))
    for mutate, match in ((lambda d: d.update(format="bottomless-gate-replicates-v1"), "not a"),
                          (lambda d: d["strata"]["n=100"]["cells"].pop(), "map onto"),
                          (lambda d: d["strata"]["n=100"]["cells"].__setitem__(0, 99), "map onto"),
                          (lambda d: d["strata"]["n=100"]["cells"].__setitem__(0, 5), "map onto"),  # another instance
                          (lambda d: d.update(cells=None), "cells or its seed")):
        d = json.loads(json.dumps(good))
        mutate(d)
        js.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ev.EvalRefused, match=match):
            ev.read_replicates(tmp_path / "r")
    js.write_text(json.dumps(good), encoding="utf-8")
    assert ev.read_replicates(tmp_path / "r").index["cells"] == good["cells"]


def test_undefined_replicates_stay_nan_in_the_export(tmp_path):
    """docs/prereg-open-items-2.md item 5: a replicate where a quantity has no value is NaN in the export (a reader
    counts it against the claim and reports its share); here a stratum with one instance among three is not drawn in
    some replicates, so its quantities are undefined there, and the evaluator's descriptive interval counts them."""
    loops = [lp for lp in known_loops() if not (lp.ctx.n == 400 and lp.instance_id != "inst0")]
    tab = ev.build_table(loops)
    summ, rep = ev.evaluate_replicates(tab, EvalSettings(bootstrap=200, chunk=100))
    x = rep.reps("n=400", "greedy", "native_fpr")
    undefined = int(np.isnan(x).sum())
    assert 0 < undefined < x.size  # P(inst0 not drawn) = (2/3)^3
    assert summ["strata"]["n=400"]["gates"]["greedy"]["native_fpr_ci"]["undefined"] == undefined
    ev.write_replicates(tmp_path / "r", rep)
    assert np.isnan(ev.read_replicates(tmp_path / "r").reps("n=400", "greedy", "native_fpr")).sum() == undefined


# the review of 2026-10-16 (the joint draw's cells, the reader, the joint draw passed in) ------------------------------
def test_the_cells_are_every_evaluated_loops_cell_and_keyed_by_namespace():
    """A loop with no edit still makes its cell a unit (its cell is drawn, contributing nothing), so an n's draw does
    not depend on whether a cell has edits at another n; the data namespace is part of the key (pilot draw d and main
    draw d are different data), and more than one loop per cell and n is counted."""
    loops = known_loops()
    empty = loop_of("E", "inst3", 100, [], [], draw=0)  # a done loop with no greedy-accepted edit
    tab = ev.build_table(loops + [empty])
    cells, row_cell = ev.joint_cells(tab)
    assert {"instance": "inst3", "namespace": "synthetic", "draw": 0} in cells and len(cells) == 7
    assert (row_cell >= 0).all() and tab.loops[-1]["loop"] == "E"
    s = EvalSettings(bootstrap=40, chunk=40)
    summ, rep = ev.evaluate_replicates(tab, s)
    assert rep.index["cells"] == cells and summ["n_cells"] == 7
    assert "E" not in rep.index["strata"]["n=100"]["loops"]  # no edit, no column; its cell is still drawn
    other = [ev.LoopInput("inst0", lp.ctx.__class__(lp.ctx.loop_id + "-p", lp.ctx.n, lp.ctx.K, lp.ctx.sigma0,
                                                      starter_sd=lp.ctx.starter_sd), lp.proposals, lp.truth,
                          namespace="pilot", draw=lp.draw) for lp in loops if lp.instance_id == "inst0"]
    both = ev.build_table(loops + other)
    c2, _ = ev.joint_cells(both)
    assert len(c2) == 8 and {"instance": "inst0", "namespace": "pilot", "draw": 1} in c2
    assert ev.max_loops_per_cell_and_n(both) == 1
    same_ns = [ev.LoopInput("inst0", lp.ctx.__class__(lp.ctx.loop_id + "-x", lp.ctx.n, lp.ctx.K, lp.ctx.sigma0,
                                                        starter_sd=lp.ctx.starter_sd), lp.proposals, lp.truth,
                            draw=lp.draw) for lp in loops if lp.instance_id == "inst0"]
    assert ev.max_loops_per_cell_and_n(ev.build_table(loops + same_ns)) == 2


def test_run_refuses_two_loops_in_a_cell_and_n_unless_exploratory(tmp_path, monkeypatch):
    loops = known_loops()
    dup = [ev.LoopInput(lp.instance_id, lp.ctx.__class__(lp.ctx.loop_id + "-x", lp.ctx.n, lp.ctx.K, lp.ctx.sigma0,
                                                           starter_sd=lp.ctx.starter_sd), lp.proposals, lp.truth,
                        draw=lp.draw) for lp in loops[:2]]
    monkeypatch.setattr(ev, "synthetic_loops", lambda: loops + dup)
    with pytest.raises(ev.EvalRefused, match="cell holds 2 loops"):
        ev.run("x", synthetic=True, settings=EvalSettings(bootstrap=10, chunk=10))
    summ, _ = ev.run("x", synthetic=True, exploratory=True, settings=EvalSettings(bootstrap=10, chunk=10))
    assert summ["strata"]["pooled"]["n_loops"] == len(loops) + 2


def test_a_joint_draw_of_another_evaluation_is_refused():
    tab = ev.build_table(known_loops())
    s = EvalSettings(bootstrap=30, chunk=30)
    mask = np.ones(tab.n.size, bool)
    for other in (EvalSettings(bootstrap=60, chunk=30), EvalSettings(bootstrap=30, chunk=30, seed_namespace="real")):
        with pytest.raises(ev.EvalRefused, match="not this evaluation's"):
            ev.evaluate_stratum(tab, mask, "pooled", s, joint=ev.joint_draw(tab, other))
    small = ev.build_table(known_loops()[:4])
    with pytest.raises(ev.EvalRefused, match="not this evaluation's"):
        ev.evaluate_stratum(tab, mask, "pooled", s, joint=ev.joint_draw(small, s))
    assert ev.evaluate_stratum(tab, mask, "pooled", s, joint=ev.joint_draw(tab, s)) == \
        ev.evaluate(tab, s)["strata"]["pooled"]


def test_the_reader_checks_the_seed_the_cells_the_draws_and_the_index_sha256(tmp_path):
    """The review's edited indexes are refused: the seed's parts, integer or string out of step with the namespace
    and settings; a duplicate or reordered cell; a stratum loop remapped to a sibling cell of its instance (its
    recorded draw no longer matches); empty parts; and an index whose sha256 is not the meta's."""
    tab = ev.build_table(known_loops())
    _, rep = ev.evaluate_replicates(tab, EvalSettings(bootstrap=20, chunk=20))
    w = ev.write_replicates(tmp_path / "r", rep)
    js = tmp_path / "r" / "replicates.json"
    good = json.loads(js.read_text(encoding="utf-8"))
    assert ev.read_replicates(tmp_path / "r", json_sha256=w["json_sha256"]).index["cells"] == good["cells"]
    with pytest.raises(ev.EvalRefused, match="sha256 given"):
        ev.read_replicates(tmp_path / "r", json_sha256="0" * 64)

    def seed_part(d, i, v):
        d["seed"]["parts"][i] = v

    mutations = (lambda d: seed_part(d, 1, "real"),
                 lambda d: d["seed"].update(seed=1),
                 lambda d: d["seed"].update(string="20261016/bootstrap/real/joint"),
                 lambda d: d["seed"].update(parts=[]),
                 lambda d: d["cells"].append(dict(d["cells"][0])),
                 lambda d: d["cells"].reverse(),
                 lambda d: d["strata"]["n=100"]["cells"].__setitem__(0, d["strata"]["n=100"]["cells"][1]),
                 lambda d: d["strata"]["n=100"].pop("draws"))
    for mutate in mutations:
        d = json.loads(json.dumps(good))
        mutate(d)
        js.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ev.EvalRefused):
            ev.read_replicates(tmp_path / "r")


def test_matched_points_carry_each_edits_draw_and_namespace():
    tab = ev.build_table(known_loops())
    mp = ev.matched_points(tab, tab.n == 100, "greedy", EvalSettings(bootstrap=0))
    for lid, d, ns in zip(mp["loop"], mp["draw"], mp["namespace"]):
        assert d == int(lid[-1]) and ns == "synthetic"


# the review of 2026-10-16 (later): the single-n equivalence's qualifier; a confirmatory reader refuses exploratory --
def test_an_edit_less_cell_departs_from_the_former_draw():
    """The qualifier on the single-n equivalence: with a done loop that has no edit at n = 100 (instance inst3's only
    cell), the joint draw resamples 4 instances at n = 100 where the former per-stratum draw resampled 3, so some
    replicates draw none of the stratum's loops (undefined there), which the former draw never did."""
    empty = loop_of("E", "inst3", 100, [], [], draw=0)
    tab = ev.build_table(known_loops() + [empty])
    s = EvalSettings(bootstrap=1500, chunk=500, pairs=())
    joint = ev.joint_draw(tab, s)
    idx = np.flatnonzero((tab.n == 100) & tab.resolved)
    loops, _, cell = joint.loops(idx, tab)
    assert len({c["instance"] for c in joint.cells}) == 4 and len({tab.instance[i] for i in idx}) == 3
    joint_total = joint.W[:, cell].sum(axis=1)
    inst = [tab.instance[tab.loop == lid][0] for lid in loops]
    former_total = ev.cluster_multiplicities(inst, s.bootstrap, ev.bootstrap_rng(ev.bootstrap_seed(s))).sum(axis=1)
    assert (former_total > 0).all() and (joint_total == 0).any()  # P(only inst3 drawn) = (1/4)^4 per replicate
    res = ev.evaluate_stratum(tab, tab.n == 100, "n=100", s, joint=joint)
    assert res["gates"]["greedy"]["native_fpr_ci"]["undefined"] == int((joint_total == 0).sum())


def test_a_confirmatory_reader_refuses_an_exploratory_export_or_two_loops_per_cell(tmp_path, monkeypatch):
    """An --exploratory export (here one holding a rerun of two (instance, draw, n) cells, so two loops of one cell and
    n) is recorded as such and refused by a confirmatory read (the default); confirmatory=False reads it. A
    confirmatory read also refuses an index without the flag, with more than one loop per cell and n, or without
    the count, and the cross-check refuses a single-n stratum with two loops in one cell when the index records one."""
    loops = known_loops()
    dup = [ev.LoopInput(lp.instance_id, lp.ctx.__class__(lp.ctx.loop_id + "-x", lp.ctx.n, lp.ctx.K, lp.ctx.sigma0,
                                                           starter_sd=lp.ctx.starter_sd), lp.proposals, lp.truth,
                        draw=lp.draw) for lp in loops[:2]]
    monkeypatch.setattr(ev, "synthetic_loops", lambda: loops + dup)
    s = EvalSettings(bootstrap=10, chunk=10)
    _, meta = ev.run("x", synthetic=True, exploratory=True, settings=s, replicates_dir=tmp_path / "x")
    rp = ev.read_replicates(tmp_path / "x", json_sha256=meta["replicates"]["json_sha256"], confirmatory=False)
    assert rp.index["exploratory"] is True and rp.index["max_loops_per_cell_and_n"] == 2
    with pytest.raises(ev.EvalRefused, match="exploratory export"):
        ev.read_replicates(tmp_path / "x", json_sha256=meta["replicates"]["json_sha256"])
    monkeypatch.setattr(ev, "synthetic_loops", lambda: loops)
    ev.run("y", synthetic=True, exploratory=True, settings=s, replicates_dir=tmp_path / "y")
    with pytest.raises(ev.EvalRefused, match="exploratory export"):  # exploratory, though one loop per cell and n
        ev.read_replicates(tmp_path / "y")
    _, meta = ev.run("z", synthetic=True, settings=s, replicates_dir=tmp_path / "z")
    good_rp = ev.read_replicates(tmp_path / "z", json_sha256=meta["replicates"]["json_sha256"])
    assert good_rp.index["exploratory"] is False and good_rp.index["max_loops_per_cell_and_n"] == 1
    js = tmp_path / "z" / "replicates.json"
    good = json.loads(js.read_text(encoding="utf-8"))

    def twin(d):  # n=100's second loop moved into the first loop's cell, consistently (instance, cell and draw)
        sd = d["strata"]["n=100"]
        for k in ("cells", "instances", "draws"):
            sd[k][1] = sd[k][0]

    for mutate, match in ((lambda d: d.pop("exploratory"), "exploratory export"),
                          (lambda d: d.update(exploratory=None), "exploratory export"),
                          (lambda d: d.update(max_loops_per_cell_and_n=2), "loops per"),
                          (lambda d: d.pop("max_loops_per_cell_and_n"), "loops per"),
                          (lambda d: d.update(max_loops_per_cell_and_n=True), "loops per"),
                          (twin, "two loops in one cell")):
        d = json.loads(json.dumps(good))
        mutate(d)
        js.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ev.EvalRefused, match=match):
            ev.read_replicates(tmp_path / "z")
    d = json.loads(json.dumps(good))
    twin(d)
    js.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ev.EvalRefused, match="two loops in one cell"):  # the cross-check holds when not confirmatory
        ev.read_replicates(tmp_path / "z", confirmatory=False)
    js.write_text(json.dumps(good), encoding="utf-8")
    assert ev.read_replicates(tmp_path / "z").index["cells"] == good["cells"]
    with pytest.raises(ev.EvalRefused):
        ev.Replicates.start(s, exploratory="no")
