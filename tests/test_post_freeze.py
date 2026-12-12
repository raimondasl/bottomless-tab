"""analysis/post_freeze.py: the five pieces PREREG section 1 lets follow the freeze, to the amendments B1-B12 of
2026-10-23, each checked against a second implementation written here from the amendment's text, on synthetic data
only (generated edits, hand-built exports, and the harness's own records on the fake sandbox; no loop record of a real
run is read):

- that the frozen files are untouched and the new module changes no frozen function's behaviour (PREREG section 8);
- B7: the evaluation's PREREG version against section 11's chain and that version's frozen evaluator and gate
  settings;
- B1: the designed edit sets from records and result-row keys, the check before the evaluator, the check on the export
  (sets, not counts), and both halves agreeing on an evaluation of harness records;
- piece 1: H3's best gate in every replicate (B3, B4), against a per-replicate loop; the mixed-model side's
  full-sample choice from the same export's points (B3, B4, B6);
- piece 2: τ against an explicit τ-b formula, its membership, B1's route and undefined cases, and H4's gate (B1, B2,
  B4);
- piece 3: the top-2 rule against an iterative refinement of tie groups, "the tied gates" being the gates still tied
  (B2, B4, B5; Claude's reading, approved 2026-10-29), and the command that writes its record;
- piece 4: the clock-reading scan against a hand-written boundary scan, the count per arm (B8) and B9's filtered
  inputs and reading;
- piece 5: the projection's scores and reading against an explicit bootstrap loop (B10-B12), and on a real Occam
  decide output of the fake sandbox;
- B6's copy helper.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import mixed_model as mm
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parents[1]
B_TEST = 400  # the tests' "primary" count of replicates (inference.PRIMARY_BOOTSTRAP is set to it)
FROZEN = pf.FROZEN_PREREG_SHA256
SCM_SAMPLED_DRAWS = (0, 1)  # in the generated SCM evaluation, the "shared loop sample" is draws 0 and 1


@pytest.fixture(autouse=True)
def _primary_count(monkeypatch):
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", B_TEST)


# the frozen version after the before-M3 amendment ---------------------------------------------------------------------
# Section 11's chain now holds the before-M3 amendment (pf.PREREG_CHAIN[1], whose entry 33 changes the gates' real-data
# path), so B7 refuses a "real" export recorded under the frozen version, as designed, and PREREG.md is the amended
# text. The tests of a real export recorded under the frozen version through readers that take no chain (tau, H4's cut)
# take B7's chain as it stood at the freeze (``frozen_chain``); the evaluator run on harness records under the frozen
# version reads PREREG.md's frozen bytes from the freeze commit (``frozen_prereg``).
FREEZE_COMMIT = "57e84515a7630780bbf390c5478e24b87bd20c49"  # "m1: PREREG frozen (2026-10-18)"


def _have_freeze_commit() -> bool:
    p = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{FREEZE_COMMIT}:PREREG.md"], capture_output=True)
    return p.returncode == 0


needs_freeze = pytest.mark.skipif(not _have_freeze_commit(), reason=f"{FREEZE_COMMIT[:12]} is not in this clone")


@pytest.fixture(scope="module")
def frozen_prereg(tmp_path_factory) -> Path:
    """PREREG.md's frozen bytes (sha256 ``FROZEN``), read from the freeze commit into a file of their own."""
    raw = subprocess.run(["git", "-C", str(REPO), "show", f"{FREEZE_COMMIT}:PREREG.md"], capture_output=True,
                         check=True).stdout
    assert hashlib.sha256(raw).hexdigest() == FROZEN
    p = tmp_path_factory.mktemp("frozen-prereg") / "PREREG.md"
    p.write_bytes(raw)
    return p


@pytest.fixture
def frozen_chain(monkeypatch):
    """B7 with section 11's chain as it stood at the freeze (its first entry) for every reader of this module (``tau``
    and ``h4_cut`` take no chain): a real export recorded under the frozen version is read as before the before-M3
    amendment. ``test_b7_accepts_the_frozen_version_with_its_frozen_settings`` checks the full chain."""
    monkeypatch.setattr(pf, "check_export_version",
                        functools.partial(pf.check_export_version, chain=pf.PREREG_CHAIN[:1]))


# the frozen files and functions are untouched (PREREG section 8) ------------------------------------------------------
FREEZE_RECORD = REPO / "results" / "prereg-freeze" / "prereg-freeze-record-20261018" / "record.json"
# gates/ files a dated amendment changed after the freeze (B13 and C, decisions 2026-10-27; the before-M3 amendment's
# real-data path), as tests/test_prereg_freeze_record.py's AMENDED_GATES lists them: compared at the code commit, as
# that test does
AMENDED_GATES = ("gates/common.py", "gates/judge.py", "gates/occam.py", "gates/paid.py", "gates/evaluate.py",
                 "gates/replay.py")


def test_the_frozen_analysis_files_and_gates_are_byte_identical_to_the_freeze():
    """The four hash-frozen analysis files and every gates/*.py file have the sha256 the freeze record (and PREREG
    sections 7.2 and 8) records: the new pieces are in a new module, so every existing function's output is
    unchanged. A gates/ file a dated amendment has changed (``AMENDED_GATES``) is compared at the code commit, where
    the record's hash is its bytes."""
    from analysis import prereg_freeze_record as pfr

    rec = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
    for path, sha in rec["analysis"]["sha256"].items():
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha, path
    assert rec["analysis"]["sha256"]["analysis/inference.py"].startswith("a9924eb831ae98e7")
    missing = []
    for path, sha in rec["gates"]["files_sha256"].items():
        if path in AMENDED_GATES:
            if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{pfr.CODE_COMMIT}:{path}"],
                              capture_output=True).returncode != 0:
                missing.append(path)
                continue
            data = subprocess.run(["git", "-C", str(REPO), "show", f"{pfr.CODE_COMMIT}:{path}"], capture_output=True,
                                  check=True).stdout
        else:
            data = (REPO / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha, path
    assert sorted(rec["gates"]["files_sha256"]) == sorted(f"gates/{p.name}" for p in (REPO / "gates").glob("*.py"))
    if missing:
        pytest.skip(f"{pfr.CODE_COMMIT[:12]} is not in this clone: not compared: {missing}")


SNAPSHOT = r"""
import hashlib, importlib, inspect, json
mods = ["analysis.inference", "analysis.mixed_model", "analysis.loop_summary", "analysis.loop_replay",
        "gates.evaluate", "gates.common", "gates.occam", "gates.scores"]
def snap():
    out = {}
    for name in mods:
        m = importlib.import_module(name)
        for k, v in sorted(vars(m).items()):
            if k.startswith("__") or inspect.ismodule(v):
                continue
            if callable(v):
                code = getattr(v, "__code__", None)
                out[f"{name}.{k}"] = ["callable", id(v), None if code is None else
                                      hashlib.sha256(code.co_code).hexdigest()]
            else:
                try:
                    out[f"{name}.{k}"] = ["value", repr(v)]
                except Exception:
                    out[f"{name}.{k}"] = ["unrepr", type(v).__name__]
    return out
before = snap()
import analysis.post_freeze
after = snap()
print(json.dumps(sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))))
"""


def test_importing_the_new_module_changes_no_frozen_name():
    """In a fresh process: every name of the frozen analysis modules and the gates modules this one uses (functions by
    identity and bytecode, values by repr) is the same before and after ``import analysis.post_freeze``, so it patches
    nothing they hold."""
    p = subprocess.run([sys.executable, "-c", SNAPSHOT], cwd=REPO, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == []


def test_the_frozen_modules_own_tests_pass_with_the_new_module_loaded_first():
    """The frozen analysis modules' own test files (their outputs on the committed synthetic fixtures), run in a fresh
    process that imports ``analysis.post_freeze`` before anything else: every existing function's output is as its
    tests pin it. (``test_loop_summary`` and ``test_loop_replay`` each fail one output-scrub test in the Linux cloud
    container on ``main`` too, so they are left to the default suite.)"""
    code = ("import analysis.post_freeze, sys, pytest; sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', "
            "'tests/test_inference.py', 'tests/test_mixed_model.py', 'tests/test_starter_excess.py', "
            "'tests/test_vprime_placebo.py']))")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=1200,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stdout[-3000:]
    assert " passed" in p.stdout and " failed" not in p.stdout


# hand-built exports ------------------------------------------------------------------------------------------------------
def frozen_cmd(namespace: str) -> dict:
    return pf.frozen_command(pf.PREREG_CHAIN[0], namespace)


def export(namespace: str, values: dict, *, B: int = B_TEST, prereg: str = FROZEN, settings: dict | None = None,
           loop_ns: list | None = None):
    """A ``gates.evaluate.Replicates`` built by hand, with the confirmatory index fields: ``values`` maps
    (stratum, gate) to {"matched_dfpr": (point, reps), "auc": (point, reps), "edit_set": "all"|"subset",
    "sha": str}; metrics not given are undefined (None and NaN)."""
    from gates import evaluate as ev

    strata: dict = {}
    arrays = {}
    for (st, g), v in values.items():
        point = {m: None for m in ev.REPLICATE_METRICS}
        for m in ev.REPLICATE_METRICS:
            p, r = v.get(m, (None, np.full(B, np.nan)))
            point[m] = p
            arrays[ev.Replicates.key(st, g, m)] = np.asarray(r, np.float64)
        sd = strata.setdefault(st, {"loops": [], "instances": [], "cells": [], "draws": [], "gates": {}, "pairs": {}})
        sd["gates"][g] = {"n_edits": 10, "n_loops": 2, "edit_set": v.get("edit_set", "all"),
                          "edit_set_sha256": v.get("sha", "0" * 64), "point": point}
    index = {"format": ev.REPLICATES_FORMAT, "settings": settings or frozen_cmd(namespace)["settings"],
             "seed_namespace": namespace, "exploratory": False, "B": B, "primary_bootstrap": B_TEST,
             "primary_minimum": B_TEST, "primary": True, "ci": 0.95, "metrics": list(ev.REPLICATE_METRICS),
             "seed": {"seed": 20261016, "parts": ["bootstrap", namespace, "joint"],
                      "string": f"20261016/bootstrap/{namespace}/joint"},
             "cells": [], "max_loops_per_cell_and_n": 1, "strata": strata, "run_id": f"hand-{namespace}",
             "synthetic": False, "input_runs": ["grid"],
             "loop_namespaces": loop_ns or (["main"] if namespace == "scm" else ["real-test"]),
             "prereg_version": prereg[:12], "prereg_sha256": prereg}
    return ev.Replicates(index, arrays)


def as_eval(rp, summary: dict | None = None, gate_settings: dict | None = None) -> pf.Evaluation:
    """The evaluation as one run: a stand-in meta with the export's run id and the frozen gate settings."""
    ns = rp.index["seed_namespace"]
    return pf.Evaluation(summary if summary is not None else {"flags": {"external_rows_unmatched": 0}},
                         {"run_id": rp.index["run_id"],
                          "gate_settings": gate_settings if gate_settings is not None else frozen_cmd(ns)[
                              "gate_settings"]}, rp)


def complete(ev_or_rp, gates=pf.RANKED) -> pf.Completeness:
    """A stand-in for B1's passed check on a hand-built export (``check_export_complete`` has its own tests)."""
    rp = ev_or_rp.rp if isinstance(ev_or_rp, pf.Evaluation) else ev_or_rp
    return pf.Completeness(pf.export_fingerprint(rp), tuple(gates), tuple(rp.index["strata"]))


def col(rng, B=B_TEST, mu=0.0, sd=0.02):
    return mu + sd * rng.standard_normal(B)


# B7 --------------------------------------------------------------------------------------------------------------------
def test_b7_accepts_the_frozen_version_with_its_frozen_settings():
    rng = np.random.default_rng(1)
    ev = as_eval(export("scm", {("n=200", g): {"matched_dfpr": (0.0, col(rng))} for g in pf.RANKED}))
    v = pf.check_export_version(ev, seed_namespace="scm", primary=True)
    assert v["prereg_sha256"] == FROZEN and v["chain_position"] == 0
    assert v["expected_settings"] == frozen_cmd("scm")["settings"] and v["expected_settings"]["edit_flag"] == "accepted"
    raw = (pf.FREEZE_RECORD / "settings.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == pf.FREEZE_SETTINGS_SHA256  # PREREG section 7.2's value
    from gates.scores import GateSettings

    assert v["gate_settings"] == GateSettings().to_json()  # the evaluator's defaults are the frozen gate settings
    rvals = {("n=200", g): {"matched_dfpr": (0.0, col(rng))} for g in pf.TAU_GATES}
    rr = as_eval(export("real", rvals))
    assert pf.check_export_version(rr, seed_namespace="real", primary=True, chain=pf.PREREG_CHAIN[:1])[
        "expected_settings"]["seed_namespace"] == "real"
    # the before-M3 amendment (chain position 1) changes the real path only: a real export recorded under the frozen
    # version is refused with the full chain, the same export recorded under the amended version is accepted, and the
    # SCM export recorded under the frozen version stays accepted (``v`` above, with the full chain)
    amended = pf.PREREG_CHAIN[1]["sha256"]
    with pytest.raises(pf.Refused, match="later PREREG version changes"):
        pf.check_export_version(rr, seed_namespace="real", primary=True)
    va = pf.check_export_version(as_eval(export("real", rvals, prereg=amended)), seed_namespace="real", primary=True)
    assert va["prereg_sha256"] == amended and va["chain_position"] == 1
    assert va["expected_settings"] == frozen_cmd("real")["settings"]  # entry 33: the freeze record's settings
    # M3's SCM evaluations take the amended version too: accepted at chain position 1 with the frozen settings
    vs = pf.check_export_version(as_eval(export("scm", {("n=200", g): {"matched_dfpr": (0.0, col(rng))}
                                                         for g in pf.RANKED}, prereg=amended)),
                                 seed_namespace="scm", primary=True)
    assert vs["chain_position"] == 1 and vs["expected_settings"] == frozen_cmd("scm")["settings"]
    # the chain's last version is this checkout's PREREG.md (a later edit of it must append its own version)
    from gates.prereg import PREREG_PATH

    assert pf.PREREG_CHAIN[-1]["sha256"] == hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()


def test_b7_refuses_an_unknown_version_a_changing_amendment_and_other_settings():
    rng = np.random.default_rng(2)
    vals = {("n=200", g): {"matched_dfpr": (0.0, col(rng))} for g in pf.RANKED}
    with pytest.raises(pf.Refused, match="not in section 11's chain"):
        pf.check_export_version(as_eval(export("scm", vals, prereg="a" * 64)), seed_namespace="scm", primary=True)
    later = {"sha256": "b" * 64, "frozen": "later", "settings_file": pf.PREREG_CHAIN[0]["settings_file"],
             "settings_sha256": pf.FREEZE_SETTINGS_SHA256, "changes_evaluator": {"scm": False, "real": True}}
    chain = (pf.PREREG_CHAIN[0], later)
    assert pf.check_export_version(as_eval(export("scm", vals)), seed_namespace="scm", primary=True, chain=chain)
    with pytest.raises(pf.Refused, match="later PREREG version changes"):
        pf.check_export_version(as_eval(export("real", vals)), seed_namespace="real", primary=True, chain=chain)
    unstated = dict(later, changes_evaluator={})  # an amendment that does not say: refused, conservatively
    with pytest.raises(pf.Refused, match="later PREREG version"):
        pf.check_export_version(as_eval(export("scm", vals)), seed_namespace="scm", primary=True,
                                chain=(pf.PREREG_CHAIN[0], unstated))
    other = dict(frozen_cmd("scm")["settings"], edit_flag="would_accept")
    with pytest.raises(pf.Refused, match="edit_flag"):
        pf.check_export_version(as_eval(export("scm", vals, settings=other)), seed_namespace="scm", primary=True)
    bad_file = dict(pf.PREREG_CHAIN[0], settings_sha256="c" * 64)
    with pytest.raises(pf.Refused, match="not the settings file"):
        pf.check_export_version(as_eval(export("scm", vals)), seed_namespace="scm", primary=True, chain=(bad_file,))
    with pytest.raises(pf.Refused, match="primary count"):
        pf.check_export_version(as_eval(export("scm", vals, B=B_TEST - 1)), seed_namespace="scm", primary=True)
    gs = dict(frozen_cmd("scm")["gate_settings"], thresholdout_threshold=1.0)  # the evaluator scored other gates
    with pytest.raises(pf.Refused, match="gate settings are not the frozen"):
        pf.check_export_version(as_eval(export("scm", vals), gate_settings=gs), seed_namespace="scm", primary=True)
    ev = as_eval(export("scm", vals))
    ev.meta.pop("gate_settings")
    with pytest.raises(pf.Refused, match="none recorded"):
        pf.check_export_version(ev, seed_namespace="scm", primary=True)


def test_readers_take_the_evaluation_as_one_run():
    rng = np.random.default_rng(3)
    rp = export("scm", {("n=200", g): {"matched_dfpr": (0.0, col(rng))} for g in pf.RANKED})
    with pytest.raises(pf.Refused, match="Evaluation"):
        pf.h3_bootstrap(rp, "n=200", completeness=complete(rp))
    ev = as_eval(rp)
    ev.meta["run_id"] = "another"
    with pytest.raises(pf.Refused, match="meta's run id"):
        pf.h3_bootstrap(ev, "n=200", completeness=complete(rp))
    with pytest.raises(pf.Refused, match="not the confirmatory evaluation"):
        pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp), run_id="m2-scm-eval")
    out = pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp), run_id="hand-scm")
    assert out["run_id"] == "hand-scm" and out["export"] == pf.export_fingerprint(rp)


# a generated SCM evaluation with all ten ranked gates -------------------------------------------------------------------
def _external_rows(loops, rng, *, sampled_draws=SCM_SAMPLED_DRAWS, gates=pf.EXTERNAL):
    rows = []
    for lp in loops:
        for a, tr in lp.truth.items():
            for g in gates:
                if g != pf.JUDGE and lp.draw not in sampled_draws:
                    continue
                s = float(tr.dT) + 0.004 * rng.standard_normal()
                cost = {"extra_fits": 0.0 if g == pf.JUDGE else 6.0, "extra_llm_calls": 1.0 if g == pf.JUDGE else 0.0,
                        "extra_usd": 0.01 if g == pf.JUDGE else 0.0,
                        "extra_cpu_seconds": None if g == pf.JUDGE else 12.0}
                rows.append({"gate": g, "loop_id": lp.ctx.loop_id, "a": int(a), "score": s, "accept": s > 0, **cost})
    return rows


def _designed_from_table(tab, s, sampled_draws=SCM_SAMPLED_DRAWS, run_ids=("grid",)) -> dict:
    """The designed sets of a generated table, built here from the table itself (the records route is tested on
    harness records below)."""
    from gates import evaluate as ev

    draw_of = {x["loop"]: x["draw"] for x in tab.loops}
    strata = {}
    for st, mask in ev.strata_masks(tab, s).items():
        idx = np.flatnonzero(mask & tab.resolved)
        all_ = sorted((str(tab.loop[i]), int(tab.a[i])) for i in idx)
        samp = [k for k in all_ if draw_of[k[0]] in sampled_draws]
        strata[st] = {"all": all_, "sample": samp, "loops": sorted({k[0] for k in all_}),
                      "all_sha256": ev.edit_set_sha256([k[0] for k in all_], [k[1] for k in all_]),
                      "sample_sha256": ev.edit_set_sha256([k[0] for k in samp], [k[1] for k in samp])}
    return {"strata": strata, "run_ids": list(run_ids),
            "edit_keys": sorted((str(lo), int(a)) for lo, a in zip(tab.loop, tab.a))}


def _evaluation(namespace="scm", ns=(200, 2000, 20000), seed=11, B=B_TEST):
    from gates import evaluate as ev
    from gates.scores import GateSettings

    loops = ev.synthetic_loops(seed=seed, instances=4, loops_per_instance=3, ns=ns, proposals_per_loop=12)
    rng = np.random.default_rng(seed)
    gates = pf.EXTERNAL if namespace == "scm" else (pf.JUDGE,)
    tab = ev.build_table(loops, GateSettings(), _external_rows(loops, rng, gates=gates))
    s = ev.EvalSettings(bootstrap=B, primary_bootstrap=B, chunk=200, seed_namespace=namespace)
    summary, rep = ev.evaluate_replicates(tab, s)
    # this test's stand-in for an evaluation of loop records under the frozen PREREG (gates.evaluate.run writes these)
    rep.index.update(synthetic=False, exploratory=False, primary=True, run_id=f"test-{namespace}", input_runs=["grid"],
                     loop_namespaces=["main"] if namespace == "scm" else ["real-test"], prereg_sha256=FROZEN)
    evaluation = pf.Evaluation(summary, {"run_id": f"test-{namespace}", "gate_settings": GateSettings().to_json()},
                               rep)
    return {"tab": tab, "s": s, "summary": summary, "rp": rep, "ev": evaluation, "loops": loops,
            "designed": _designed_from_table(tab, s)}


@pytest.fixture(scope="module")
def scm():
    return _evaluation("scm")


@pytest.fixture(scope="module")
def real():
    return _evaluation("real", ns=(200, 2000), seed=12)


# B1 on the export --------------------------------------------------------------------------------------------------------
def test_b1_on_the_export_passes_on_complete_sets_and_names_each_mismatch(scm):
    from gates import evaluate as ev

    e, designed = scm["ev"], scm["designed"]
    c = pf.check_export_complete(e, designed)
    assert c.export == pf.export_fingerprint(e.rp) and set(c.gates) == set(pf.RANKED)
    assert set(c.strata) == set(designed["strata"])
    assert all(c.table[st][g]["complete"] for st in c.table for g in pf.RANKED)
    assert e.rp.index["strata"]["pooled"]["gates"]["fresh_seed"]["edit_set"] == "subset"  # a sampled gate: by sha256
    # a sampled gate's designed set one edit different: its sha256 differs, though it holds the same count of edits
    d2 = copy.deepcopy(designed)
    extra = next(k for k in d2["strata"]["n=200"]["all"] if k not in d2["strata"]["n=200"]["sample"])
    sm = sorted(d2["strata"]["n=200"]["sample"][1:] + [extra])
    d2["strata"]["n=200"].update(sample=sm, sample_sha256=ev.edit_set_sha256([k[0] for k in sm], [k[1] for k in sm]))
    with pytest.raises(pf.Incomplete, match=r"n=200 train_cv: edit_set_sha256"):
        pf.check_export_complete(e, d2)
    assert pf.check_export_complete(e, d2, strata=("n=2000",)).strata == ("n=2000",)  # only the strata it checks
    # the every-edit gates against the designed set itself, not only the evaluator's 'all': one edit fewer designed
    d3 = copy.deepcopy(designed)
    al = d3["strata"]["n=2000"]["all"][1:]
    d3["strata"]["n=2000"].update(all=al, all_sha256=ev.edit_set_sha256([k[0] for k in al], [k[1] for k in al]))
    with pytest.raises(pf.Incomplete, match=r"n=2000 effect_size_k1: edit_set 'all' on \d+ edits, not 'all' on"):
        pf.check_export_complete(e, d3)
    bad = pf.Evaluation({**e.summary, "flags": {"external_rows_unmatched": 1}}, e.meta, e.rp)
    with pytest.raises(pf.Incomplete, match="external_rows_unmatched is 1"):
        pf.check_export_complete(bad, designed)
    with pytest.raises(pf.Incomplete, match="not the confirmatory list"):
        pf.check_export_complete(e, {**designed, "run_ids": ["grid", "replacement"]})
    rp2 = copy.deepcopy(e.rp)
    rp2.index["strata"]["n=2000"]["gates"][pf.JUDGE]["edit_set"] = "subset"
    with pytest.raises(pf.Incomplete, match="n=2000 llm_judge: edit_set 'subset'"):
        pf.check_export_complete(pf.Evaluation(e.summary, e.meta, rp2), designed)
    del rp2.index["strata"]["n=2000"]["gates"]["occam_B32"]
    with pytest.raises(pf.Incomplete, match="n=2000 occam_B32: absent"):
        pf.check_export_complete(pf.Evaluation(e.summary, e.meta, rp2), designed)


def test_readers_refuse_an_export_without_its_passed_check(scm):
    e = scm["ev"]
    fp = pf.export_fingerprint(e.rp)
    for f in (lambda c: pf.h3_bootstrap(e, "n=200", completeness=c),
              lambda c: pf.top2(e, completeness=c),
              lambda c: pf.occam_member7(e, completeness=c)):
        with pytest.raises(pf.Incomplete, match="B1's passed check"):
            f(None)
        with pytest.raises(pf.Incomplete, match="B1's passed check"):
            f(pf.Completeness("0" * 64, tuple(pf.RANKED), tuple(e.rp.index["strata"])))  # another export's
        with pytest.raises(pf.Incomplete, match="did not cover"):
            f(pf.Completeness(fp, tuple(pf.EVERY_EDIT), tuple(e.rp.index["strata"])))
        with pytest.raises(pf.Incomplete, match="did not cover"):
            f(pf.Completeness(fp, tuple(pf.RANKED), ("n=20000",)))
    # a check of n = 200 and n = 2,000 only is enough for no confirmatory reader, the top 2 included: it is read only
    # from B6's single evaluation, once every stratum is complete (reading 2, approved 2026-10-29)
    c2 = pf.check_export_complete(e, scm["designed"], strata=pf.TWO_STRATA)
    with pytest.raises(pf.Incomplete, match="did not cover"):
        pf.top2(e, completeness=c2)
    assert pf.top2(e, completeness=pf.check_export_complete(e, scm["designed"]))["ranked"] == 10
    for st in ("n>=2000", "n=200"):  # B1: every H3 statistic needs all ten ranked gates complete, in every stratum
        with pytest.raises(pf.Incomplete, match="did not cover"):
            pf.h3_bootstrap(e, st, completeness=c2)
    with pytest.raises(pf.Incomplete, match="did not cover"):
        pf.h3_mixed(e, "n=200", lambda g: {}, completeness=c2)
    with pytest.raises(pf.Incomplete, match="did not cover"):
        pf.occam_member7(e, completeness=c2)


# piece 1: H3's best gate -------------------------------------------------------------------------------------------------
def ref_h3(rp, stratum: str) -> tuple[float | None, np.ndarray, str | None]:
    """A second implementation from B3/B4 and section 3.1: per replicate, loop over the candidates in section 7.2's
    order, round each value to 12 decimals, skip NaN, keep the first strictly lowest; θ = −value, rounded."""
    key = {"n=200": "n=200"}.get(stratum, "n>=2000")
    cands = [g for g in mm.H3_RANKED if g != "effect_size_k1"] if key == "n>=2000" else ["split_validation",
                                                                                         "fresh_seed"]
    B = rp.index["B"]
    reps = np.full(B, np.nan)
    cols = {g: rp.reps(stratum, g, "matched_dfpr") for g in cands}
    for b in range(B):
        best = None
        for g in cands:
            v = float(np.round(cols[g][b], 12))
            if math.isnan(v):
                continue
            if best is None or v < best:
                best = v
        if best is not None:
            reps[b] = float(np.round(-best, 12))
    best, who = None, None
    for g in cands:
        p = rp.point(stratum, g, "matched_dfpr")
        if p is None:
            continue
        v = float(np.round(p, 12))
        if best is None or v < best:
            best, who = v, g
    return (None if best is None else float(np.round(-best, 12))), reps, who


@pytest.mark.parametrize("stratum", ["n=200", "n>=2000", "n=2000", "n=20000"])
def test_h3_bootstrap_matches_a_per_replicate_loop(scm, stratum):
    e = scm["ev"]
    out = pf.h3_bootstrap(e, stratum, completeness=complete(e))
    point, reps, who = ref_h3(e.rp, stratum)
    assert out["evidence"].point == point and out["chosen_at_point"] == who
    assert np.array_equal(out["evidence"].reps, reps, equal_nan=True)
    assert out["role"] == (inf.PRIMARY if stratum in ("n=200", "n>=2000") else inf.SECONDARY)
    assert out["claim"] == (inf.at_least(0.05) if stratum == "n=200" else inf.at_most(0.05))
    assert out["evidence"].undefined == "against" and out["B"] == B_TEST
    assert sum(out["selected_share"].values()) == pytest.approx(1 - out["undefined_share"])
    claim = out["claim"]
    assert out["evidence"].p(claim) == inf.Boot(point, reps).p(claim)


def test_h3_bootstrap_skips_an_undefined_candidate_breaks_ties_to_the_earlier_and_rounds():
    rng = np.random.default_rng(3)
    a = col(rng, sd=0.05)
    b = a + 1e-15  # equal at 12 decimals: a tie, to split-validation, the earlier gate
    b[:5] = a[:5] - 0.01  # fresh-seed clearly lower in the first five replicates
    a[5:10] = np.nan  # split-validation undefined there: fresh-seed is selected
    a[10:12] = np.nan
    b[10:12] = np.nan  # both undefined: the replicate is undefined
    vals = {("n=200", g): {"matched_dfpr": (0.0, col(rng))} for g in pf.RANKED}
    vals[("n=200", "split_validation")] = {"matched_dfpr": (-0.031, a)}
    vals[("n=200", "fresh_seed")] = {"matched_dfpr": (-0.031 + 1e-14, b)}
    rp = export("scm", vals)
    out = pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp))
    th = out["evidence"].reps
    assert np.isnan(th[10:12]).all() and out["undefined"] == 2
    assert np.allclose(th[:5], -np.round(b[:5], 12)) and np.allclose(th[5:10], -np.round(b[5:10], 12))
    assert np.array_equal(th[12:], np.round(-np.round(a[12:], 12), 12))  # the tie went to split-validation
    assert out["chosen_at_point"] == "split_validation" and out["ties_at_point"] == ["split_validation", "fresh_seed"]
    assert out["evidence"].point == 0.031
    _, ref, _ = ref_h3(rp, "n=200")
    assert np.array_equal(th, ref, equal_nan=True)
    # every candidate undefined on the full sample: no point (not testable for the bootstrap), replicates still read
    vals[("n=200", "split_validation")] = {"matched_dfpr": (None, a)}
    vals[("n=200", "fresh_seed")] = {"matched_dfpr": (None, b)}
    rp = export("scm", vals)
    out = pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp))
    assert out["evidence"].point is None and inf.not_testable(out["evidence"])
    # a best value of exactly 0 gives θ = 0.0, never −0.0
    vals[("n=200", "split_validation")] = {"matched_dfpr": (0.0, np.zeros(B_TEST))}
    vals[("n=200", "fresh_seed")] = {"matched_dfpr": (0.0, np.zeros(B_TEST))}
    rp = export("scm", vals)
    out = pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp))
    assert math.copysign(1, out["evidence"].point) == 1 and not np.signbit(out["evidence"].reps).any()


def test_h3_refuses_a_candidate_the_export_does_not_hold_and_an_infinite_replicate():
    rng = np.random.default_rng(4)
    vals = {(st, g): {"matched_dfpr": (0.0, col(rng))} for st in ("n=200", "n>=2000") for g in pf.RANKED}
    del vals[("n>=2000", "llm_judge")]
    rp = export("scm", vals)
    assert pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp))
    with pytest.raises(pf.Refused, match="llm_judge is not in n>=2000"):
        pf.h3_bootstrap(as_eval(rp), "n>=2000", completeness=complete(rp))
    with pytest.raises(pf.Refused, match="strata"):
        pf.h3_bootstrap(as_eval(rp), "pooled", completeness=complete(rp))
    rp.arrays["n=200/fresh_seed/matched_dfpr"][3] = np.inf
    with pytest.raises(pf.Refused, match="finite-or-NaN"):
        pf.h3_bootstrap(as_eval(rp), "n=200", completeness=complete(rp))
    with pytest.raises(pf.Refused, match="infinite"):
        pf.select_best(np.array([[np.nan, 0.01], [np.inf, np.nan]]))


@pytest.mark.parametrize("stratum", ["n=200", "n>=2000"])
def test_h3_mixed_takes_the_same_exports_rounded_points(scm, stratum):
    from gates import evaluate as ev

    e, tab, s = scm["ev"], scm["tab"], scm["s"]
    rp = e.rp
    mask = ev.strata_masks(tab, s)[stratum]
    out = pf.h3_mixed(e, stratum, lambda g: ev.matched_points(tab, mask, g, s), completeness=complete(e))
    cands = mm.H3_CANDIDATES[stratum]
    want = {g: float(np.round(rp.point(stratum, g, "matched_dfpr"), 12)) for g in cands}
    assert out["candidate_points"] == want
    direct = mm.h3_best_gate_contrast(stratum, want, lambda g: ev.matched_points(tab, mask, g, s))
    assert out["chosen"] == direct["chosen"] == pf.h3_bootstrap(e, stratum, completeness=complete(e))[
        "chosen_at_point"]
    assert isinstance(direct["evidence"], inf.Wald) and isinstance(out["evidence"], inf.Wald)  # the fit succeeded
    assert out["evidence"].point == -direct["evidence"].point and out["evidence"].se == direct["evidence"].se
    assert out["evidence"].multiplicity == mm.H3_MULTIPLICITY[stratum] == direct["evidence"].multiplicity
    assert out["claim"] == (inf.at_least(0.05) if stratum == "n=200" else inf.at_most(0.05))
    other = ev.strata_masks(tab, s)["n=2000" if stratum == "n=200" else "n=200"]  # another stratum's points
    with pytest.raises(pf.Refused, match="not on the export's edits"):
        pf.h3_mixed(e, stratum, lambda g: ev.matched_points(tab, other, g, s), completeness=complete(e))

    def moved(g):  # the same edits, one loop moved under another instance: not the export's cells
        p = ev.matched_points(tab, mask, g, s)
        p["instance"] = p["instance"].copy()
        p["instance"][p["loop"] == p["loop"][0]] = "elsewhere"
        return p
    with pytest.raises(pf.Refused, match="instance, draw"):
        pf.h3_mixed(e, stratum, moved, completeness=complete(e))


# piece 2: τ ---------------------------------------------------------------------------------------------------------------
def ref_tau_b(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Kendall's τ-b written out, column by column of (gates, B) arrays: (C − D) / sqrt((n0 − n1)(n0 − n2)) over the
    gate pairs, NaN where a denominator is 0 or any value is NaN."""
    k = X.shape[0]
    i, j = np.triu_indices(k, 1)
    sx, sy = np.sign(X[i] - X[j]), np.sign(Y[i] - Y[j])
    n0 = len(i)
    n1, n2 = (sx == 0).sum(axis=0), (sy == 0).sum(axis=0)
    s = (sx * sy).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = s / np.sqrt((n0 - n1) * (n0 - n2))
    t = np.where((n0 - n1) * (n0 - n2) == 0, np.nan, t)
    return np.where(np.isnan(X).any(axis=0) | np.isnan(Y).any(axis=0), np.nan, t)


def _comp2(s, r, gates=pf.TAU_GATES):
    return {"scm": complete(s, gates), "real": complete(r, gates)}


@pytest.mark.usefixtures("frozen_chain")
def test_tau_matches_an_explicit_tau_b_on_generated_evaluations(scm, real):
    out = pf.tau(scm["ev"], real["ev"], completeness=_comp2(scm["ev"], real["ev"]))
    assert out["tau_gates"] == list(pf.TAU_GATES) and out["claim"] == inf.at_least(0.5)
    per = []
    for st in pf.TWO_STRATA:
        X = np.vstack([np.round(scm["rp"].reps(st, g, "matched_dfpr"), 12) for g in pf.TAU_GATES])
        Y = np.vstack([np.round(real["rp"].reps(st, g, "matched_dfpr"), 12) for g in pf.TAU_GATES])
        per.append(ref_tau_b(X, Y))
        px = np.round([scm["rp"].point(st, g, "matched_dfpr") for g in pf.TAU_GATES], 12)
        py = np.round([real["rp"].point(st, g, "matched_dfpr") for g in pf.TAU_GATES], 12)
        assert out["per_stratum"][st] == pytest.approx(float(ref_tau_b(px[:, None], py[:, None])[0]), abs=1e-12)
    want = np.round((per[0] + per[1]) / 2, 12)
    assert np.allclose(out["reps"], want, rtol=0, atol=1e-12, equal_nan=True)
    assert out["evidence"].point == pytest.approx(np.round(sum(out["per_stratum"].values()) / 2, 12), abs=1e-15)
    assert out["evidence"].undefined == "against"
    assert out["export"]["scm"] == pf.export_fingerprint(scm["rp"]) and out["run_id"]["real"] == "test-real"


def _tau_export(namespace, rng, B=B_TEST, **edits):
    vals = {}
    for st in pf.TWO_STRATA:
        for j, g in enumerate(pf.TAU_GATES):
            mu = 0.01 * j
            vals[(st, g)] = {"matched_dfpr": (mu, col(rng, B=B, mu=mu, sd=0.004)),
                             "edit_set": edits.get(g, "all")}
    return as_eval(export(namespace, vals, B=B))


@pytest.mark.usefixtures("frozen_chain")
def test_tau_needs_b1s_check_on_each_side_and_takes_b1s_route_only_by_name():
    rng = np.random.default_rng(5)
    s, r = _tau_export("scm", rng), _tau_export("real", rng)
    out = pf.tau(s, r, completeness=_comp2(s, r))
    assert isinstance(out["evidence"], inf.Boot) and out["evidence"].point == 1.0  # the same ranking on both sides
    with pytest.raises(pf.Incomplete, match="B1's passed check"):
        pf.tau(s, r, completeness={"scm": complete(s)})
    # the judge scored on part of the real edits: B1's check refuses it, so without a decision tau refuses too
    rj = _tau_export("real", rng, llm_judge="subset")
    with pytest.raises(pf.Incomplete, match="did not cover"):
        pf.tau(s, rj, completeness=_comp2(s, rj, gates=pf.TAU_GATES[:-1]))
    # B1's route: a dated decision names the judge, so it is not one of tau's gates and tau on 5 is not testable
    out = pf.tau(s, rj, completeness=_comp2(s, rj, gates=pf.TAU_GATES[:-1]), not_complete=("llm_judge",))
    assert out["tau_gates"] == list(pf.TAU_GATES[:-1]) and isinstance(out["evidence"], inf.NotTestable)
    assert "llm_judge" in out["left_out"] and out["reps"] is None and out["undefined"] is None
    # absent from an export: refused, unless the decision names it, and then not one of tau's gates
    absent = _tau_export("real", rng)
    del absent.rp.index["strata"]["n=2000"]["gates"]["thresholdout"]
    with pytest.raises(pf.Refused, match="thresholdout is not in n=2000"):
        pf.tau(s, absent, completeness=_comp2(s, absent))
    out = pf.tau(s, absent, completeness=_comp2(s, absent), not_complete=("thresholdout",))
    assert "thresholdout" not in out["tau_gates"] and inf.not_testable(out["evidence"])
    # "every accepted edit": a stratum outside n = 200 and 2,000 counts too
    s3 = _tau_export("scm", rng)
    s3.rp.index["strata"]["n=20000"] = copy.deepcopy(s3.rp.index["strata"]["n=2000"])
    s3.rp.index["strata"]["n=20000"]["gates"]["llm_judge"]["edit_set"] = "subset"
    out = pf.tau(s3, r, completeness=_comp2(s3, r, gates=pf.TAU_GATES[:-1]), not_complete=("llm_judge",))
    assert "llm_judge" in out["left_out"] and "scm n=20000" in out["left_out"]["llm_judge"]


@pytest.mark.usefixtures("frozen_chain")
def test_tau_undefined_cases_and_b():
    rng = np.random.default_rng(5)
    s, r = _tau_export("scm", rng), _tau_export("real", rng)
    und = _tau_export("real", rng)  # an undefined point: fewer than 6 gates with a defined point: not testable
    und.rp.index["strata"]["n=200"]["gates"]["reuse_sign"]["point"]["matched_dfpr"] = None
    assert inf.not_testable(pf.tau(s, und, completeness=_comp2(s, und))["evidence"])
    nan = _tau_export("real", rng)  # a NaN in one replicate of one gate, or a replicate all tied on one side
    nan.rp.arrays["n=2000/split_validation/matched_dfpr"][7] = np.nan
    for g in pf.TAU_GATES:
        nan.rp.arrays[f"n=200/{g}/matched_dfpr"][9] = 0.25
    out = pf.tau(s, nan, completeness=_comp2(s, nan))
    assert np.isnan(out["reps"][[7, 9]]).all() and out["undefined"] == 2 and not np.isnan(out["reps"][8])
    long = _tau_export("real", np.random.default_rng(6), B=B_TEST + 50)  # read on its first B replicates
    out = pf.tau(s, long, completeness=_comp2(s, long))
    assert out["B"] == B_TEST and out["reps"].shape == (B_TEST,)
    tied = _tau_export("real", rng)  # τ-b with no value on the full sample (every real point tied): not testable
    for st in pf.TWO_STRATA:
        for g in pf.TAU_GATES:
            tied.rp.index["strata"][st]["gates"][g]["point"]["matched_dfpr"] = 0.1
    out = pf.tau(s, tied, completeness=_comp2(s, tied))
    assert inf.not_testable(out["evidence"]) and out["tied_rankings"] == ["real n=200", "real n=2000"]
    one = _tau_export("real", rng)  # one side tied in one stratum only: named, and the other stratum keeps its value
    for g in pf.TAU_GATES:
        one.rp.index["strata"]["n=2000"]["gates"][g]["point"]["matched_dfpr"] = 0.1
    out = pf.tau(s, one, completeness=_comp2(s, one))
    assert inf.not_testable(out["evidence"]) and out["tied_rankings"] == ["real n=2000"]
    assert "real n=2000" in out["undefined_reason"] and math.isnan(out["per_stratum"]["n=2000"])
    assert math.isfinite(out["per_stratum"]["n=200"])
    assert "tied_rankings" not in pf.tau(s, r, completeness=_comp2(s, r))


@pytest.mark.usefixtures("frozen_chain")
def test_b4_rounding_makes_near_equal_values_ties_in_tau():
    rng = np.random.default_rng(7)
    s, r = _tau_export("scm", rng), _tau_export("real", rng)
    for st in pf.TWO_STRATA:  # two gates 1e-15 apart on the real side: tied after rounding, so τ-b < 1
        r.rp.index["strata"][st]["gates"]["thresholdout"]["point"]["matched_dfpr"] = 0.03
        r.rp.index["strata"][st]["gates"]["reuse_sign"]["point"]["matched_dfpr"] = 0.03 + 1e-15
    out = pf.tau(s, r, completeness=_comp2(s, r))
    x = np.round([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], 12)
    y = np.round([0.0, 0.01, 0.03, 0.03, 0.04, 0.05], 12)
    assert out["per_stratum"]["n=200"] == pytest.approx(float(ref_tau_b(x[:, None], y[:, None])[0]))
    assert out["per_stratum"]["n=200"] < 1.0


def test_h4_gate_is_the_highest_ranked_of_taus_gates_from_the_same_export():
    order = [{"gate": "split_validation", "rank": 3}, {"gate": "fresh_seed", "rank": 1},
             {"gate": "occam_B32", "rank": 2}, {"gate": "effect_size_k1", "rank": 4},
             {"gate": "llm_judge", "rank": None}]  # read by rank, not by list order
    top = {"order": order, "export": "x"}
    tau_res = {"tau_gates": list(pf.TAU_GATES), "export": {"scm": "x"}}
    assert pf.h4_gate(top, tau_res)["gate"] == "split_validation"
    assert pf.h4_gate(top, {**tau_res, "tau_gates": ["llm_judge"]})["gate"] is None  # an unranked one never is
    none = pf.h4_gate({"order": order[1:3], "export": "x"}, tau_res)
    assert none["gate"] is None and isinstance(none["evidence"], inf.NotTestable)
    with pytest.raises(pf.Refused, match="not of one export"):
        pf.h4_gate(top, {**tau_res, "export": {"scm": "y"}})


@pytest.mark.usefixtures("frozen_chain")
def test_h4_cut_goes_through_the_frozen_reader_with_b7s_arguments(real):
    from gates import evaluate as ev

    e, tab, s = real["ev"], real["tab"], real["s"]
    gate = "split_validation"
    mp = ev.matched_points(tab, ev.strata_masks(tab, s)["pooled"], gate, s)
    c = inf.h4_loop_counts(mp["loop"].tolist(), mp["instance"].tolist(), mp["label"], mp["accept_gate"],
                           draw=mp["draw"].tolist())
    out = pf.h4_cut(e, gate, c, completeness=complete(e, pf.TAU_GATES))
    direct = inf.h4_cut_from_export(e.rp, gate, c, expected_settings=frozen_cmd("real")["settings"],
                                    prereg_sha256=FROZEN)
    assert np.array_equal(out["cut"].reps, direct["cut"].reps, equal_nan=True)
    assert out["version"]["prereg_sha256"] == FROZEN
    assert isinstance(pf.h4_cut(e, None, c, completeness=complete(e, pf.TAU_GATES))["cut"], inf.NotTestable)
    with pytest.raises(pf.Incomplete, match="B1's passed check"):
        pf.h4_cut(e, gate, c, completeness=None)


# piece 3: the top-2 ranking ----------------------------------------------------------------------------------------------
def ref_top2(rows: dict) -> list[str]:
    """A second implementation of section 7.5 with B2/B4/B5: a list of tie groups refined level by level; a level
    splits a group only when every member of "the tied gates" (the group, the gates still tied) has a defined value
    there, and each group is finally put in section 7.2's order. ``rows``: gate -> {"stat", "auc", "usd", "cpu"}
    (means over the two strata, None if undefined)."""
    pos = {g: i for i, g in enumerate(mm.H3_RANKED)}
    ranked = sorted((g for g, r in rows.items() if r["stat"] is not None), key=pos.get)
    groups = [sorted([g for g in ranked if rows[g]["stat"] == v], key=pos.get)
              for v in sorted({rows[g]["stat"] for g in ranked})]
    for key, lower in (("auc", False), ("usd", True), ("cpu", True)):
        new = []
        for grp in groups:
            if any(rows[g][key] is None for g in grp):
                new.append(grp)
                continue
            for v in sorted({rows[g][key] for g in grp}, reverse=not lower):
                new.append([g for g in grp if rows[g][key] == v])
        groups = new
    return [g for grp in groups for g in sorted(grp, key=pos.get)]


def _top2_case(stat, auc=None, usd=None, cpu=None):
    """A hand-built evaluation: per gate (n=200, n=2000) values of matched_dfpr, AUC, $ and CPU."""
    rng = np.random.default_rng(8)
    vals = {}
    summ = {"strata": {st: {"gates": {}} for st in pf.TWO_STRATA}, "flags": {"external_rows_unmatched": 0},
            "bootstrap_seed": "20261016/bootstrap/scm/joint"}
    for g in pf.RANKED:
        for j, st in enumerate(pf.TWO_STRATA):
            m = stat[g][j]
            a = (auc or {}).get(g, (0.6, 0.6))[j]
            vals[(st, g)] = {"matched_dfpr": (m, col(rng)), "auc": (a, col(rng, mu=0.6))}
            summ["strata"][st]["gates"][g] = {"matched_dfpr": m, "auc": a, "n_edits": 10, "cost": {
                "extra_fits": 0.0, "extra_llm_calls": 0.0,
                "extra_usd": (usd or {}).get(g, (0.0, 0.0))[j],
                "extra_cpu_seconds": (cpu or {}).get(g, (None, None) if g in pf.SCORE_ONLY else (5.0, 5.0))[j]}}
    return as_eval(export("scm", vals), summ)


def _ref_rows(e: pf.Evaluation):
    rp, summ = e.rp, e.summary
    out = {}
    for g in pf.RANKED:
        def mean(f):
            vs = [f(st) for st in pf.TWO_STRATA]
            return None if any(v is None for v in vs) else float(np.round(sum(vs) / 2, 12))
        cost = lambda st, k: summ["strata"][st]["gates"][g]["cost"][k]  # noqa: E731
        out[g] = {"stat": mean(lambda st: rp.point(st, g, "matched_dfpr")),
                  "auc": mean(lambda st: rp.point(st, g, "auc")),
                  "usd": mean(lambda st: cost(st, "extra_usd")),
                  "cpu": mean(lambda st: (0.0 if cost(st, "extra_cpu_seconds") is None and g in pf.SCORE_ONLY
                                          else cost(st, "extra_cpu_seconds")))}
    return out


def _check(e):
    out = pf.top2(e, completeness=complete(e))
    ranked = [r["gate"] for r in out["order"] if r["rank"] is not None]
    rows = _ref_rows(e)
    assert ranked == ref_top2(rows)
    assert [r["gate"] for r in out["order"]][:len(ranked)] == ranked and len(out["order"]) == 10
    assert sorted(r["gate"] for r in out["order"]) == sorted(pf.RANKED)
    assert out["top2"] == (ranked[:2] if len(ranked) >= 2 else None)
    return out


def test_top2_orders_by_the_mean_of_the_two_strata():
    stat = {g: (0.01 * i, -0.01 * i + 0.002 * i) for i, g in enumerate(pf.RANKED)}  # means 0.006 i: k = 1 first
    out = _check(_top2_case(stat))
    assert out["top2"] == ["effect_size_k1", "split_validation"] and out["order"][0]["separated_from_next_by"] == \
        "rank_statistic"
    stat = {g: (0.0, 0.0) for g in pf.RANKED}
    stat["occam_B32"] = (-0.04, 0.0)
    stat["fresh_seed"] = (0.0, -0.03)
    out = _check(_top2_case(stat))
    assert out["top2"] == ["occam_B32", "fresh_seed"] and out["paid_in_top2"] == ["occam_B32"]


def test_top2_ties_go_to_auc_then_dollars_then_cpu_then_the_order():
    stat = {g: (-0.02, -0.02) for g in pf.RANKED}
    auc = {"llm_judge": (0.7, 0.7), "fresh_seed": (0.7, 0.7), "train_cv": (0.7, 0.7)}  # three tied on AUC too
    usd = {"llm_judge": (0.01, 0.01)}  # the judge costs more: fresh-seed and training CV still tied
    cpu = {"fresh_seed": (10.0, 10.0), "train_cv": (12.0, 12.0)}  # fresh-seed is cheaper in CPU
    out = _check(_top2_case(stat, auc, usd, cpu))
    assert out["top2"] == ["fresh_seed", "train_cv"] and out["paid_in_top2"] == []
    by = {r["gate"]: r["separated_from_next_by"] for r in out["order"]}
    assert by["fresh_seed"] == "extra_cpu_seconds" and by["train_cv"] == "extra_usd" and by["llm_judge"] == "auc"
    # the rest tie on every level (score-only gates' null CPU counts 0; the sampled ones' 5.0): 7.2's order decides
    rest = [r["gate"] for r in out["order"][3:]]
    assert rest == ["effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar",
                    "fresh_agent_recovery", "occam_B32"]


def test_a_level_with_an_undefined_value_does_not_decide_and_rounding_makes_ties():
    stat = {g: (0.0, 0.01) for g in pf.RANKED}
    stat["occam_B32"] = (-0.05, -0.05)
    stat["llm_judge"] = (-0.05 + 1e-15, -0.05)  # tied with Occam B = 32 at 12 decimals (B4)
    auc = {"llm_judge": (0.9, None), "occam_B32": (0.6, 0.6)}  # the judge's AUC undefined at n = 2,000
    usd = {"llm_judge": (0.0, 0.0), "occam_B32": (0.02, 0.02)}  # so dollars decide: the judge first
    out = _check(_top2_case(stat, auc, usd))
    assert out["top2"] == ["llm_judge", "occam_B32"]
    assert out["skipped_levels"][0] == {"gates": ["llm_judge", "occam_B32"], "level": "auc", "undefined": ["llm_judge"]}
    usd["llm_judge"] = (None, 0.0)  # dollars undefined too: CPU decides (both 5.0), then section 7.2's order
    out = _check(_top2_case(stat, auc, usd))
    assert out["top2"] == ["llm_judge", "occam_B32"] and out["order"][0]["separated_from_next_by"] == \
        "section 7.2's order"
    cpu = {"llm_judge": (9.0, 9.0), "occam_B32": (1.0, 1.0)}
    out = _check(_top2_case(stat, auc, usd, cpu))
    assert out["top2"] == ["occam_B32", "llm_judge"]


def test_the_tied_gates_are_the_gates_still_tied_when_a_level_is_reached():
    """The reviewer's case, under Claude's reading (approved 2026-10-29): three gates tied on the rank statistic; AUC
    puts fresh-seed first; fresh-seed's dollars are undefined, but it is no longer tied, so dollars decide between the
    other two (the whole tie on the rank statistic would have let CPU decide instead), with no stop and ask."""
    stat = {g: (0.0, 0.0) for g in pf.RANKED}
    for g in ("fresh_seed", "fresh_agent_recovery", "occam_B32"):
        stat[g] = (-0.02, -0.02)
    auc = {"fresh_seed": (0.8, 0.8), "fresh_agent_recovery": (0.7, 0.7), "occam_B32": (0.7, 0.7)}
    usd = {"fresh_seed": (None, 0.0), "fresh_agent_recovery": (0.02, 0.02), "occam_B32": (0.01, 0.01)}
    cpu = {"fresh_seed": (5.0, 5.0), "fresh_agent_recovery": (1.0, 1.0), "occam_B32": (9.0, 9.0)}
    out = _check(_top2_case(stat, auc, usd, cpu))
    assert [r["gate"] for r in out["order"][:3]] == ["fresh_seed", "occam_B32", "fresh_agent_recovery"]
    assert out["top2"] == ["fresh_seed", "occam_B32"] and out["stop_and_ask"] is None
    assert out["skipped_levels"] == []  # dollars are skipped for no group: fresh-seed is no longer tied there
    assert "order_rank_tie" not in out and "readings_agree" not in out


def test_a_candidate_undefined_in_a_stratum_is_not_ranked_and_absent_is_refused():
    stat = {g: (0.0, 0.0) for g in pf.RANKED}
    stat["fresh_seed"] = (-0.2, None)  # best at n = 200, undefined at n = 2,000: never rank 1 or 2
    out = _check(_top2_case(stat))
    row = next(r for r in out["order"] if r["gate"] == "fresh_seed")
    assert row["rank"] is None and row["not_ranked_strata"] == ["n=2000"] and out["order"][-1]["gate"] == "fresh_seed"
    assert "fresh_seed" not in out["top2"] and out["ranked"] == 9
    stat = {g: (None, 0.0) for g in pf.RANKED}
    stat["split_validation"] = (0.0, 0.0)
    out = _check(_top2_case(stat))
    assert out["ranked"] == 1 and out["top2"] is None and "fewer than 2" in out["stop_and_ask"][0]
    e = _top2_case({g: (0.0, 0.0) for g in pf.RANKED})
    del e.rp.index["strata"]["n=2000"]["gates"]["train_cv"]
    with pytest.raises(pf.Refused, match="train_cv is not in n=2000"):
        pf.top2(e, completeness=complete(e))


def test_top2_on_a_generated_evaluation_reads_the_same_runs_summary(scm):
    e = scm["ev"]
    out = pf.top2(e, completeness=complete(e))
    assert [r["gate"] for r in out["order"] if r["rank"]] == ref_top2(_ref_rows(e))
    judge = next(r for r in out["order"] if r["gate"] == pf.JUDGE)
    assert judge["extra_cpu_seconds"]["mean"] is None  # not logged, and not a score-only gate (B5)
    k1 = next(r for r in out["order"] if r["gate"] == "effect_size_k1")
    assert k1["extra_cpu_seconds"]["mean"] == 0.0 and k1["rank_statistic"]["mean"] == 0.0
    assert out["export"] == pf.export_fingerprint(e.rp) and out["run_id"] == "test-scm"
    for change in (lambda s: s["strata"]["n=200"]["gates"]["thresholdout"].update(
                       auc=s["strata"]["n=200"]["gates"]["thresholdout"]["auc"] + 4e-13),
                   lambda s: s["strata"]["n=2000"]["gates"]["train_cv"].update(n_edits=1),
                   lambda s: s.update(bootstrap_seed="20261016/bootstrap/real/joint")):
        bad = copy.deepcopy(e.summary)
        change(bad)
        with pytest.raises(pf.Refused, match="not the same evaluator run|not the export"):
            pf.top2(pf.Evaluation(bad, e.meta, e.rp), completeness=complete(e))


def test_the_top2_command_writes_the_full_order(scm, tmp_path, monkeypatch):
    e = scm["ev"]
    e2 = pf.Evaluation(e.summary, {**e.meta, "replicates": {"json_sha256": "f" * 64}}, e.rp)
    seen = []

    def load(out, rep, *, copies=None):
        seen.append(copies)
        return e2

    monkeypatch.setattr(pf, "load_evaluation", load)
    designed = {**scm["designed"], "design_sha256": ["c" * 64], "loop_states": {"done": 36}}
    monkeypatch.setattr(pf, "designed_edit_sets", lambda raw, runs, cfgs: designed)
    base = ["top2", "--eval-out", str(tmp_path / "ev"), "--replicates-dir", str(tmp_path / "rep"), "--input-run",
            "grid", "--design-config", "cfg.json", "--out-root", str(tmp_path / "out")]
    pins = ["--expected-eval-run-id", "test-scm", "--copy-sha256", "a" * 64, "--copy-sha256", "b" * 64]
    argv = base + ["--run-id", "g2-top2-test"] + pins
    for unpinned in (pins[2:], pins[:2]):  # the evaluation's run id and the copies' sha256 are both required (B6)
        with pytest.raises(SystemExit):
            pf.main(base + ["--run-id", "g2-top2-unpinned"] + unpinned)
    assert pf.main(argv) == 0
    assert sorted(seen[-1].values()) == ["a" * 64, "b" * 64]  # the copies go to load_evaluation's B6 check
    d = tmp_path / "out" / "g2-top2-test"
    rec = json.loads((d / "top2.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    want = pf.top2(e, completeness=pf.check_export_complete(e, scm["designed"]))
    assert [r["gate"] for r in rec["order"]] == [r["gate"] for r in want["order"]] and len(rec["order"]) == 10
    assert rec["top2"] == want["top2"] and rec["prereg_sha256"] == FROZEN and rec["export"] == want["export"]
    assert meta["exit_reason"] in ("done", "stop and ask") and meta["evaluation_run_id"] == "test-scm"
    assert meta["inputs"]["copies_sha256"] == ["a" * 64, "b" * 64]
    assert meta["outputs_sha256"]["top2.json"] == hashlib.sha256((d / "top2.json").read_bytes()).hexdigest()
    assert "| Rank | Gate |" in (d / "summary.md").read_text(encoding="utf-8")
    assert pf.main(argv) == 2  # never rewritten
    other = base + ["--run-id", "other", "--expected-eval-run-id", "m2-scm-eval"] + pins[2:]
    assert pf.main(other) == 2  # another evaluation run id: refused
    # n = 20,000 not complete (its edit set is not the designed one): no top 2, though n <= 2,000 is (reading 2)
    partial = copy.deepcopy(designed)
    partial["strata"]["n=20000"]["all_sha256"] = "0" * 64
    monkeypatch.setattr(pf, "designed_edit_sets", lambda raw, runs, cfgs: partial)
    assert pf.main(base + ["--run-id", "g2-top2-partial"] + pins) == 2
    assert not (tmp_path / "out" / "g2-top2-partial").exists()
    monkeypatch.setattr(pf, "designed_edit_sets", lambda raw, runs, cfgs: designed)

    def refuse(*a, **k):
        from gates import common, evaluate

        raise (common.Refused("gates' refusal") if refuse.common else evaluate.EvalRefused("evaluator's refusal"))

    monkeypatch.setattr(pf, "load_evaluation", refuse)
    for refuse.common, rid in ((True, "r1"), (False, "r2")):  # every refusal type is caught and reported
        assert pf.main(base + ["--run-id", rid] + pins) == 2


# member 7 through the frozen reader ---------------------------------------------------------------------------------------
def test_member7_is_the_frozen_reader_with_b7s_arguments(scm):
    e = scm["ev"]
    out = pf.occam_member7(e, completeness=complete(e))
    direct = inf.occam_from_export(e.rp, expected_settings=frozen_cmd("scm")["settings"], prereg_sha256=FROZEN)
    assert np.array_equal(out["pooled"]["evidence"].reps, direct["pooled"]["evidence"].reps, equal_nan=True)
    rp2 = copy.deepcopy(e.rp)
    rp2.index["strata"]["pooled"]["pairs"] = {}
    e2 = pf.Evaluation(e.summary, e.meta, rp2)
    with pytest.raises(pf.Refused, match="member 7: the pair"):
        pf.occam_member7(e2, completeness=complete(e2))


# piece 4: the clock-reading count ----------------------------------------------------------------------------------------
NAMES = ("time.time", "perf_counter", "monotonic", "process_time", "datetime.now")


def ref_reads_clock(text: str) -> bool:
    """A hand-written scan: each name found where the character before it and the one after it is not a word
    character (letter, digit or underscore), or is the text's edge."""
    def word(c: str) -> bool:
        return c.isalnum() or c == "_"

    for name in NAMES:
        i = text.find(name)
        while i >= 0:
            before = text[i - 1] if i > 0 else ""
            after = text[i + len(name)] if i + len(name) < len(text) else ""
            if not (before and word(before)) and not (after and word(after)):
                return True
            i = text.find(name, i + 1)
    return False


@pytest.mark.parametrize("text, hit", [
    ("t0 = time.time()", True), ("t0 = time.time_ns()", False), ("perf_counter_ns()", False),
    ("datetime.datetime.now()", True), ("from time import perf_counter as pc", True),
    ("from time import time\nt = time()", False), ("# we used time.monotonic() once", True),
    ("note = 'process_time'", True), ("Time.time()", False), ("mytime.time()", False), ("time.monotonic_ns()", False),
    ("x = datetime.now", True), ("datetime.nowhere", False), ("deadline = start + 60", False),
    ("t = time.time\n", True), ("time . time()", False),
])
def test_the_scan_follows_section_74(text, hit):
    assert pf.reads_clock(text) is hit is ref_reads_clock(text)


def test_the_scan_agrees_with_a_hand_written_boundary_scan_on_random_text():
    rng = np.random.default_rng(9)
    parts = list(NAMES) + ["time", ".", "_", "ns", "x", " ", "(", ")", "\n", "#", "'", "1", "date", "now", "counter"]
    for _ in range(3000):
        t = "".join(rng.choice(parts) for _ in range(rng.integers(1, 9)))
        assert pf.reads_clock(t) is ref_reads_clock(t), t


def _write_loop(root: Path, run_id: str, loop_id: str, attempts: list[dict], *, arm="F1", kind="llm", label="luna",
                eval_mode="sandbox", epilogue=True, done=True, n=200, namespace="scm", machine=None):
    """A loop folder in the record format the scan reads: spec.json, loop.json, proposals.jsonl and each attempt's
    train.py; ``attempts``: {"a", "status", "code" (None: a reply failure), "accepted", "host" (no executed text)}."""
    from harness import extract

    d = Path(root) / run_id / "loops" / loop_id
    (d / "attempts").mkdir(parents=True, exist_ok=True)
    spec = {"loop_id": loop_id, "arm": arm, "disclosure": "D1", "K": 100, "epilogue": epilogue, "n_val": n,
            "namespace": namespace, "proposer": {"label": label, "kind": kind, "eval_mode": eval_mode}}
    if machine is not None:
        spec["machine"] = machine
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (d / "loop.json").write_text(json.dumps({"done": done}), encoding="utf-8")
    recs = []
    for at in attempts:
        r = {"a": at["a"], "status": at["status"], "proposer_kind": "starter" if at["a"] == 0 else kind,
             "accepted": at.get("accepted", False), "code_path": None, "executed_sha256": None,
             "failure_stage": at.get("stage", "reply" if at.get("code") is None else
                                     ("train" if at["status"] == "failed" else None)),
             "parent_attempt": at.get("parent", 0 if at["a"] else None)}
        if at.get("code") is not None:
            p = d / "attempts" / f"a{at['a']:04d}" / "train.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(at["code"], encoding="utf-8")
            r["code_path"] = p.relative_to(d).as_posix()
            r["proposal_sha256"] = hashlib.sha256(at["code"].encode("utf-8")).hexdigest()
            if not at.get("host"):
                text = at["code"] if at["a"] == 0 else extract.executed_text(at["code"], epilogue)
                r["executed_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        recs.append(r)
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return d


def test_the_count_per_arm_scans_every_attempt_with_code_on_its_executed_text(tmp_path):
    clock = "import time\nt = time.perf_counter()\n"
    plain = "def fit(X, y, seed):\n    return None\n"
    _write_loop(tmp_path, "r", "l1", [
        {"a": 0, "status": "valid", "code": clock},  # index 0: never counted
        {"a": 1, "status": "valid", "code": clock, "accepted": True},
        {"a": 2, "status": "failed", "code": clock},  # a train error: holds code, counted as failed
        {"a": 3, "status": "failed", "code": None},  # a reply failure: no train.py
        {"a": 4, "status": "valid", "code": plain}])
    _write_loop(tmp_path, "r", "l2", [{"a": 0, "status": "valid", "code": plain},
                                      {"a": 1, "status": "valid", "code": "x = 1  # datetime.now", "host": True}],
                kind="c5", label="c5", eval_mode="host", done=False)
    _write_loop(tmp_path, "r2", "l2", [{"a": 0, "status": "valid", "code": plain},  # its replacement, in another run
                                       {"a": 1, "status": "valid", "code": plain, "host": True}],
                kind="c5", label="c5", eval_mode="host")
    out = pf.clock_count(tmp_path, ["r", "r2"])
    llm = out["per_arm"]["F1/D1/K100/luna [n100]"]  # a spec with no machine ran on the reference (the N100)
    assert llm["scanned"] == {"valid": 2, "failed": 1, "all": 3} and llm["clock"] == {"valid": 1, "failed": 1, "all": 2}
    assert llm["no_code"] == 1 and llm["loops"] == 1 and llm["loops_done"] == 1 and llm["clock_done"]["all"] == 2
    assert llm["arm"] == "F1/D1/K100/luna" and llm["machine"] == "n100" and out["namespaces"] == ["scm"]
    c5 = out["per_arm"]["F1/D1/K100/c5 [n100]"]  # a host-evaluated control: scanned on its recorded train.py
    assert c5["scanned"]["all"] == 2 and c5["clock"]["all"] == 1 and c5["loops_done"] == 1
    assert c5["scanned_done"]["all"] == 1 and c5["clock_done"]["all"] == 0  # the done-loops split (section 9.5)
    assert out["loops_in_several_runs"] == {"l2": ["r", "r2"]}
    with pytest.raises(pf.Refused, match="named twice"):
        pf.clock_count(tmp_path, ["r", "r"])
    # the epilogue is part of the executed text the sha256 checks; a tampered train.py is refused
    (tmp_path / "r" / "loops" / "l1" / "attempts" / "a0004" / "train.py").write_text(plain + "# x\n", encoding="utf-8")
    with pytest.raises(pf.Refused, match="executed_sha256"):
        pf.clock_count(tmp_path, ["r"])


def test_the_count_keeps_machines_apart_and_refuses_to_pool_namespaces(tmp_path):
    """Reading 11 (approved 2026-10-29): one arm's loops on the 285H and on the N100 are counted apart (PREREG.md:398),
    and loops of two seed namespaces are refused unless the output is labelled exploratory (section 9.5)."""
    clock = "import time\nt = time.perf_counter()\n"
    _write_loop(tmp_path, "r", "l1", [{"a": 0, "status": "valid", "code": "x"}, {"a": 1, "status": "valid",
                                                                                "code": clock}])
    _write_loop(tmp_path, "r", "l2", [{"a": 0, "status": "valid", "code": "x"}, {"a": 1, "status": "valid",
                                                                                "code": "y = 1\n"}], machine="h285")
    out = pf.clock_count(tmp_path, ["r"])
    assert sorted(out["per_arm"]) == ["F1/D1/K100/luna [h285]", "F1/D1/K100/luna [n100]"]
    assert out["per_arm"]["F1/D1/K100/luna [n100]"]["clock"]["all"] == 1
    assert out["per_arm"]["F1/D1/K100/luna [h285]"]["clock"]["all"] == 0 and out["exploratory"] is False
    _write_loop(tmp_path, "p", "l3", [{"a": 0, "status": "valid", "code": "x"}, {"a": 1, "status": "valid",
                                                                                "code": clock}], namespace="pilot")
    with pytest.raises(pf.Refused, match="seed namespaces"):
        pf.clock_count(tmp_path, ["r", "p"])
    out = pf.clock_count(tmp_path, ["r", "p"], exploratory=True)
    assert out["exploratory"] is True and out["namespaces"] == ["pilot", "scm"]
    assert pf.clock_count(tmp_path, ["p"])["namespaces"] == ["pilot"]  # one namespace alone is fine


@pytest.mark.parametrize("attempt, match", [
    ({"a": 1, "status": "valid", "code": "y", "host": True}, "not host-evaluated"),
    ({"a": 1, "status": "valid", "code": None, "stage": None}, "no code, and not a reply failure"),
    ({"a": 1, "status": "failed", "code": "y", "stage": "reply"}, "reply failure that records code"),
])
def test_records_the_scan_cannot_read_are_refused(tmp_path, attempt, match):
    _write_loop(tmp_path, "r", "l1", [{"a": 0, "status": "valid", "code": "x"}, attempt])
    with pytest.raises(pf.Refused, match=match):
        pf.clock_count(tmp_path, ["r"])


def test_a_host_controls_tampered_train_py_is_refused(tmp_path):
    d = _write_loop(tmp_path, "r", "l1", [{"a": 0, "status": "valid", "code": "x"},
                                          {"a": 1, "status": "valid", "code": "y", "host": True}],
                    kind="c5", eval_mode="host")
    (d / "attempts" / "a0001" / "train.py").write_text("y = 2  # time.time", encoding="utf-8")
    with pytest.raises(pf.Refused, match="proposal_sha256"):
        pf.clock_count(tmp_path, ["r"])


@pytest.fixture
def lightweight_spec(monkeypatch):
    """``load_edits`` reads spec.json through ``LoopSpec.from_json``; the hand-written specs above hold only the fields
    the scan reads, so this stand-in keeps them as a namespace."""
    from harness import config

    def from_json(obj):
        return SimpleNamespace(loop_id=obj["loop_id"], arm=obj["arm"], disclosure=obj.get("disclosure"),
                               K=obj.get("K"), n_val=obj["n_val"], epilogue=obj["epilogue"],
                               feedback_digits=4, proposer=SimpleNamespace(kind=obj["proposer"]["kind"], model=None),
                               instance_id="i", namespace="main", draw=0)
    monkeypatch.setattr(config.LoopSpec, "from_json", staticmethod(from_json))


@pytest.mark.usefixtures("lightweight_spec")
def test_clock_edits_flag_the_child_or_the_parent(tmp_path):
    from gates import common

    clock = "import time\nt0 = time.time()\n"
    _write_loop(tmp_path, "r", "l1", [
        {"a": 0, "status": "valid", "code": "starter"},
        {"a": 1, "status": "valid", "code": clock, "accepted": True},  # the child reads it
        {"a": 2, "status": "valid", "code": "no clock", "accepted": True, "parent": 1},  # its parent reads it
        {"a": 3, "status": "valid", "code": "still none", "accepted": True, "parent": 2}])
    edits = common.load_edits(tmp_path, ["r"], edit_set="accepted", arms=("F1",), kinds=("llm",))
    out = pf.clock_edits(edits)
    assert out["flagged"] == {("l1", 1): {"n": 200, "child": True, "parent": False},
                              ("l1", 2): {"n": 200, "child": False, "parent": True}}
    assert out["scanned"] == {("l1", 1): 200, ("l1", 2): 200, ("l1", 3): 200}
    with pytest.raises(pf.Refused, match="two edits of"):
        pf.clock_edits(edits + edits[:1])


def test_b9_inputs_drop_only_the_replay_rows_of_flagged_edits(tmp_path):
    rows = {"fs": [{"gate": "fresh_seed", "loop_id": "a", "a": 1}, {"gate": "fresh_seed", "loop_id": "b", "a": 2}],
            "cv": [{"gate": "train_cv", "loop_id": "a", "a": 1}],
            "judge": [{"gate": "llm_judge", "loop_id": "a", "a": 1}]}
    paths = []
    for name, rs in rows.items():
        p = tmp_path / "in" / name / "results.jsonl"
        p.parent.mkdir(parents=True)
        # bytes with LF, as the gates write results.jsonl (write_text would write CRLF on Windows)
        p.write_bytes("".join(json.dumps(r, separators=(", ", ": ")) + "\n" for r in rs).encode("utf-8"))
        paths.append(p)
    clock = {"flagged": {("a", 1): {"n": 2000, "child": True, "parent": False}},
             "scanned": {("a", 1): 2000, ("b", 2): 200}}
    out = pf.write_without_clock(paths, clock, tmp_path / "out")
    by = {Path(f["source"]).parent.name: f for f in out["files"]}
    assert by["judge"]["path"] == str(paths[2]) and by["judge"]["rows_removed"] == 0  # read as it is
    fs = Path(by["fs"]["path"]).read_bytes()  # bytes: read_text would turn a CRLF into LF and hide it
    assert fs == (json.dumps(rows["fs"][1], separators=(", ", ": ")) + "\n").encode()  # the kept line, byte for byte
    assert Path(by["cv"]["path"]).read_bytes() == b""
    assert by["fs"]["sha256"] == hashlib.sha256(fs).hexdigest()
    assert by["fs"]["source_sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()  # ties it to its copy
    assert by["judge"]["source_sha256"] == by["judge"]["sha256"] == hashlib.sha256(paths[2].read_bytes()).hexdigest()
    rm = out["removed_per_stratum"]
    assert rm["fresh_seed"] == {"n=200": 0, "n=2000": 1, "n=20000": 0, "n>=2000": 1, "pooled": 1}
    assert rm["train_cv"]["n>=2000"] == 1
    with pytest.raises(pf.Refused, match="not empty"):
        pf.write_without_clock(paths, clock, tmp_path / "out")
    with pytest.raises(pf.Refused, match="not scanned"):  # a replay row of an edit the scan never saw
        pf.write_without_clock(paths, {**clock, "scanned": {("a", 1): 2000}}, tmp_path / "out2")
    with pytest.raises(pf.Refused, match="outside the grid"):
        pf.write_without_clock(paths, {**clock, "flagged": {("a", 1): {"n": 500}}}, tmp_path / "out3")


def _b9_eval(summary, files_sha256, *, B=2000, seed="20261016/bootstrap/scm/joint", runs=("grid",)):
    cmd = frozen_cmd("scm")
    meta = {"run_id": "b9", "settings": dict(cmd["settings"], bootstrap=B), "gate_settings": cmd["gate_settings"],
            "bootstrap_seed": seed, "gate_results_sha256": {f"f{i}": s for i, s in enumerate(files_sha256)},
            "input_runs": list(runs), "prereg_sha256": FROZEN}
    return pf.Evaluation(summary, meta, None)


def test_b9_reading_checks_both_runs_and_sets_the_two_gates_side_by_side(scm):
    s_all = scm["summary"]
    s_wo = copy.deepcopy(s_all)
    removed = {g: {st: 0 for st in s_all["strata"]} for g in pf.CLOCK_GATES}
    for st in ("n=200", "pooled"):
        s_wo["strata"][st]["gates"]["fresh_seed"]["n_edits"] -= 3
        removed["fresh_seed"][st] = 3
    s_wo["strata"]["n=200"]["gates"]["fresh_seed"]["auc"] = 0.5
    # copy "a" filtered to "b", copy "c" used as it is (write_without_clock's records)
    without = {"files": [{"source_sha256": "a" * 64, "sha256": "b" * 64}, {"source_sha256": "c" * 64, "sha256": "c" * 64}],
               "removed_per_stratum": removed}
    out = pf.clock_sensitivity(_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64]),
                               copies_sha256=["a" * 64, "c" * 64], without=without)
    row = next(r for r in out["rows"] if r["stratum"] == "n=200" and r["gate"] == "fresh_seed")
    assert row["edits_removed"] == 3 and row["auc"]["without"]["point"] == 0.5
    assert row["auc"]["all"]["ci95"] == s_all["strata"]["n=200"]["gates"]["fresh_seed"]["auc_ci"]
    assert {r["gate"] for r in out["rows"]} == set(pf.CLOCK_GATES)
    ok = dict(copies_sha256=["a" * 64, "c" * 64], without=without)
    for e_all, e_wo, match in (
            (_b9_eval(s_all, ["a" * 64, "c" * 64], B=20000), _b9_eval(s_wo, ["b" * 64, "c" * 64]), "B = 2000"),
            (_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64],
                                                             seed="20261016/bootstrap/real/joint"), "seed string"),
            (_b9_eval(s_all, ["x" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64]), "exactly the given"),
            (_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64], runs=("other",)),
             "input_runs"),
            (_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_all, ["b" * 64, "c" * 64]), "but 3 removed")):
        with pytest.raises(pf.Refused, match=match):
            pf.clock_sensitivity(e_all, e_wo, **ok)
    # the review of 2026-10-28: inputs made from a live result file (rewritten by a later decide), not from B6's copy
    live = {**without, "files": [{"source_sha256": "z" * 64, "sha256": "b" * 64}, without["files"][1]]}
    with pytest.raises(pf.Refused, match="not made from exactly B6's copies"):
        pf.clock_sensitivity(_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64]),
                             copies_sha256=["a" * 64, "c" * 64], without=live)
    short = {**without, "removed_per_stratum": {"fresh_seed": removed["fresh_seed"]}}
    with pytest.raises(pf.Refused, match="no count of the edits removed"):
        pf.clock_sensitivity(_b9_eval(s_all, ["a" * 64, "c" * 64]), _b9_eval(s_wo, ["b" * 64, "c" * 64]),
                             copies_sha256=["a" * 64, "c" * 64], without=short)


# piece 5: the Occam projection ----------------------------------------------------------------------------------------------
def _frame(n=200, instances=3, draws=(0, 1, 2), run="grid"):
    return [pf.LoopState(f"i{i}-n{n}-d{d}", run, f"inst-{i}", "main", d, n, True, "done", [])
            for i in range(instances) for d in draws]


def _designed(frame, with_edits=None):
    """A ``designed_edit_sets``-shaped dict for a frame: every frame loop has a resolved edit unless left out of
    ``with_edits``."""
    loops = [lp.loop_id for lp in frame] if with_edits is None else with_edits
    strata = {}
    for n in sorted({lp.n for lp in frame}):
        strata[f"n={n}"] = {"loops": sorted(lp.loop_id for lp in frame if lp.n == n and lp.loop_id in loops)}
    return {"loops": frame, "loop_sample": sorted(lp.loop_id for lp in frame), "strata": strata,
            "run_ids": sorted({lp.run_id for lp in frame})}


def _ev_of(designed):
    """A stand-in for the confirmatory evaluation the frame is checked against: its cells and per-n loops."""
    cells = [{"instance": lp.instance_id, "namespace": lp.namespace, "draw": lp.draw} for lp in designed["loops"]]
    strata = {st: {"loops": list(d["loops"])} for st, d in designed["strata"].items()}
    return pf.Evaluation({}, {}, SimpleNamespace(index={"cells": cells, "strata": strata, "run_id": "e",
                                                        "input_runs": list(designed["run_ids"])}))


def ref_projection(frame, scores, n, B=2000):
    """The bootstrap written out from B11: the frame's loops at n in (instance, draw) order, two-stage resamples from
    loop_summary's generator under ("inference", "occam-projection", f"n{n}", "B32"), and each replicate's mean of the
    drawn loops' projected edits taken edit by edit."""
    fl = sorted((lp for lp in frame if lp.n == n), key=lambda lp: (lp.instance_id, lp.draw))
    idx = ls.cluster_indices([lp.instance_id for lp in fl], ls._rng("inference", "occam-projection", f"n{n}", "B32"),
                             B)
    d_of = {lp.loop_id: [v["d"] for k, v in scores["scored"].items() if k[0] == lp.loop_id] for lp in fl}
    reps = []
    for draw in idx:
        vals = [x for j in draw for x in d_of[fl[j].loop_id]]
        reps.append(sum(vals) / len(vals) if vals else math.nan)
    allv = [x for v in d_of.values() for x in v]
    return (sum(allv) / len(allv) if allv else None), np.array(reps)


def _decisions(frame, rng, *, sub_every=2, none=(), pending=()):
    """Decision rows of B = 32 as decide writes them: the subsample edits (every ``sub_every``-th attempt) and the
    main set's B = 32 decisions of the other sampled edits (validation stage, not read)."""
    rows, sub, t = [], [], {}
    for lp in frame:
        for a in (1, 2, 3, 4):
            k = (lp.loop_id, a)
            in_sub = a % sub_every == 0
            if in_sub:
                sub.append(k)
            if in_sub and k in pending:
                continue
            unit = None if k in none else f"r/x/{lp.loop_id}/a{a}/B32/0/Lx"
            rows.append({"gate": "occam_B32", "loop_id": lp.loop_id, "a": a, "n_val": lp.n, "B": 32,
                         "in_subsample": in_sub, "projection_unit": unit, "source_run": lp.run_id})
            t[k] = (0.5 + 0.01 * rng.standard_normal(), 0.5 + 0.01 * rng.standard_normal())
    return rows, sub, t


def test_projection_scores_count_projected_none_and_pending_and_skip_the_main_sets_rows():
    frame = _frame()
    rng = np.random.default_rng(10)
    none, pending = {(frame[0].loop_id, 2)}, {(frame[1].loop_id, 4)}
    rows, sub, t = _decisions(frame, rng, none=none, pending=pending)
    sc = pf.projection_scores(rows, sub, lambda r: t[(r["loop_id"], r["a"])])
    assert set(sc["no_projection"]) == none and set(sc["pending"]) == pending
    assert len(sc["scored"]) == len(sub) - 2 and "positive when the projection is better" in sc["unit"]
    k = next(iter(sc["scored"]))
    assert sc["scored"][k]["d"] == t[k][0] - t[k][1]  # T(child) − T(projection)
    bad = [dict(r, in_subsample=not r["in_subsample"]) if i == 0 else r for i, r in enumerate(rows)]
    with pytest.raises(pf.Refused, match="in_subsample"):
        pf.projection_scores(bad, sub, lambda r: t[(r["loop_id"], r["a"])])
    with pytest.raises(pf.Refused, match="two occam_B32 decisions"):
        pf.projection_scores(rows + [rows[1]], sub, lambda r: t[(r["loop_id"], r["a"])])
    assert pf.projection_scores(rows, sub, lambda r: t[(r["loop_id"], r["a"])], B=0)["scored"] == {}  # no B = 0 rows
    assert "fresh-agent recovery" in pf.projection_label(0) and "exploratory" in pf.projection_label(64)
    assert "ranked gate 10" in pf.projection_label(32)


def test_projection_reading_matches_an_explicit_bootstrap_and_draws_empty_units():
    frame = _frame() + _frame(n=2000, instances=2)
    rng = np.random.default_rng(11)
    empty = frame[2].loop_id  # a sampled loop with no projected edit: an empty unit of the draw
    rows, sub, t = _decisions(frame, rng, pending={(empty, 2), (empty, 4)})
    sc = pf.projection_scores(rows, sub, lambda r: t[(r["loop_id"], r["a"])])
    assert not any(k[0] == empty for k in sc["scored"])
    designed = _designed(frame)
    out = pf.projection_reading(sc, designed, _ev_of(designed))
    for n in (200, 2000):
        point, reps = ref_projection(frame, sc, n)
        got = out["per_n"][n]
        assert got["mean"] == pytest.approx(point, abs=1e-15)
        ok = reps[~np.isnan(reps)]
        assert got["ci95"] == pytest.approx([float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))], abs=1e-15)
        assert got["dropped"] == int(np.isnan(reps).sum())
        assert got["seed_string"] == f"20261016/inference/occam-projection/n{n}/B32"
    assert out["per_n"][200]["pending"] == 2 and out["per_n"][200]["frame_loops"] == 9
    assert out["per_n"][200]["subsample_edits"] == 18 and out["per_n"][200]["with_projection"] == 16


def test_projection_reading_checks_its_frame_against_the_evaluation():
    frame = _frame()
    rng = np.random.default_rng(12)
    rows, sub, t = _decisions(frame, rng)
    sc = pf.projection_scores(rows, sub, lambda r: t[(r["loop_id"], r["a"])])
    designed = _designed(frame)
    ev = _ev_of(designed)
    ev.rp.index["cells"] = ev.rp.index["cells"][1:]  # a frame loop's cell the evaluation did not evaluate
    with pytest.raises(pf.Refused, match="did not evaluate"):
        pf.projection_reading(sc, designed, ev)
    ev = _ev_of(designed)
    ev.rp.index["strata"]["n=200"]["loops"] = ev.rp.index["strata"]["n=200"]["loops"][1:]  # a loop it did not read
    with pytest.raises(pf.Refused, match="sampled loops are not the frame's"):
        pf.projection_reading(sc, designed, ev)
    with pytest.raises(pf.Refused, match="not the evaluation's"):  # a frame from other runs than it read
        pf.projection_reading(sc, {**designed, "run_ids": ["grid", "other"]}, _ev_of(designed))
    with pytest.raises(pf.Refused, match="not the confirmatory evaluation"):
        pf.projection_reading(sc, designed, _ev_of(designed), run_id="m2-scm-eval")
    assert pf.projection_reading(sc, designed, _ev_of(designed), run_id="e")["per_n"][200]["frame_loops"] == 9
    rest = frame[1:]  # the first loop not done: not in the frame, so its edits are refused
    d2 = _designed([replace(frame[0], state="not done")] + rest, with_edits=[lp.loop_id for lp in rest])
    with pytest.raises(pf.Refused, match="not of a loop in the frame"):
        pf.projection_reading(sc, d2, _ev_of(d2))


def test_projection_reading_without_replacements():
    frame = _frame(draws=(0, 1)) + [replace(lp, run_id="repl") for lp in _frame(instances=1, draws=(5,))]
    rng = np.random.default_rng(12)
    rows, sub, t = _decisions(frame, rng)
    sc = pf.projection_scores(rows, sub, lambda r: t[(r["loop_id"], r["a"])])
    designed = _designed(frame)
    out = pf.projection_reading(sc, designed, _ev_of(designed), replacements={"repl"})
    assert out["per_n"][200]["frame_loops"] == 7 and out["without_replacements"][200]["frame_loops"] == 6
    assert out["without_replacements"][200]["with_projection"] == out["per_n"][200]["with_projection"] - 2
    assert "without_replacements" not in pf.projection_reading(sc, designed, _ev_of(designed))


def test_projection_subsample_is_occams_selection():
    from gates import common, occam

    designed = {"loop_sample": ["l1"], "edit_keys": [("l1", a) for a in range(1, 400)] + [("l2", 1)]}
    sub = pf.projection_subsample(designed)
    want = [("l1", a) for a in range(1, 400) if common.in_subsample(
        SimpleNamespace(loop_id="l1", a=a), occam.SUBSAMPLE_SEED, common.SUBSAMPLE_PROBABILITY)]
    assert sub == want and 0 < len(sub) < 80  # about 0.0826 of the sampled loop's edits; none of the unsampled one


# B1 before the evaluator, and the projection, on the harness's own records (the fake sandbox) ---------------------------
@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    from gate_fakes import source_run

    return source_run(tmp_path_factory.mktemp("pf"), loop_data)


def _fixture_settings(B=40):
    from gate_fakes import FIXTURE_SCOPE
    from gates import evaluate as ev

    return ev.EvalSettings(bootstrap=B, chunk=20, **FIXTURE_SCOPE)


def _result_files(tmp: Path, designed, drop=()):
    """One results.jsonl per external ranked gate, on its designed set (the judge every resolved edit, the sampled
    gates the sample's), minus ``drop``."""
    files = []
    for g in pf.EXTERNAL:
        keys = designed["strata"]["pooled"]["all" if g == pf.JUDGE else "sample"]
        rows = [{"gate": g, "loop_id": lid, "a": a, "score": 0.1 * (a % 3) - 0.05, "accept": a % 2 == 0,
                 "extra_fits": 1.0, "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": 1.0}
                for lid, a in keys if (g, lid, a) not in drop]
        p = tmp / f"gate-{g}" / "results.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        files.append(p)
    return files


@needs_freeze
def test_b1_before_and_after_the_evaluator_on_harness_records(kit, tmp_path, frozen_prereg):
    from gate_fakes import SAMPLE_SEED
    from gates import evaluate as ev

    s = _fixture_settings()
    designed = pf.designed_edit_sets(kit.roots.raw, [kit.run_id], [kit.design], settings=s, sample_seed=SAMPLE_SEED)
    assert designed["loop_states"] == {"done": 2, "not started": 2}  # the grid's draw 1 never ran
    assert sorted(lp.loop_id for lp in designed["loops"] if lp.in_sample) == sorted(sp.loop_id for sp in kit.specs)
    assert all(lp.runs == [{"run_id": kit.run_id, "done": True}] for lp in designed["loops"] if lp.state == "done")
    twice = pf.designed_edit_sets(kit.roots.raw, [kit.run_id], [kit.design, kit.design], settings=s,
                                  sample_seed=SAMPLE_SEED)  # two configs naming the same loops: each loop once
    assert twice["loop_states"] == designed["loop_states"] and len(twice["loops"]) == 4
    with pytest.raises(pf.Refused, match="named twice"):
        pf.designed_edit_sets(kit.roots.raw, [kit.run_id] * 2, [kit.design], settings=s, sample_seed=SAMPLE_SEED)
    assert set(designed["strata"]) == {"n=200", "n=2000", "pooled"}
    pooled = designed["strata"]["pooled"]
    assert pooled["all"] and pooled["sample"] == pooled["all"]  # the fixture's two loops are the sample
    files = _result_files(tmp_path, designed)
    keys = pf.result_keys(files)
    assert pf.check_inputs_complete(designed, keys)["passed"]
    k0 = pooled["sample"][0]
    with pytest.raises(pf.Incomplete, match="train_cv: 1 designed edit"):
        pf.check_inputs_complete(designed, [k for k in keys if k != ("train_cv", *k0)])
    with pytest.raises(pf.Incomplete, match="match no edit"):
        pf.check_inputs_complete(designed, keys + [("fresh_seed", "no-such-loop", 1)])
    with pytest.raises(pf.Incomplete, match="repeated"):
        pf.check_inputs_complete(designed, keys + [keys[0]])
    odd = tmp_path / "odd" / "results.jsonl"
    odd.parent.mkdir()
    odd.write_text(json.dumps({"gate": "thresholdout", "loop_id": "x", "a": 1, "score": 0, "accept": False}) + "\n",
                   encoding="utf-8")
    with pytest.raises(pf.Refused, match="score-only gate"):
        pf.result_keys([odd])
    # the evaluator on these records and the complete inputs: B1's check on its export passes
    ev.run("pf-b1", synthetic=False, input_runs=[kit.run_id], prereg_version=FROZEN, prereg_path=frozen_prereg,
           raw_root=kit.roots.raw, gate_results=files, settings=s, check_git=False, replicates_dir=tmp_path / "rep",
           out=tmp_path / "out")
    copies = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    loaded = pf.load_evaluation(tmp_path / "out", tmp_path / "rep", copies=copies)
    c = pf.check_export_complete(loaded, designed)
    assert c.export == pf.export_fingerprint(loaded.rp)
    with pytest.raises(pf.Refused, match="exactly the recorded copies"):
        pf.load_evaluation(tmp_path / "out", tmp_path / "rep", copies={**copies, "x": "0" * 64})
    # and with one sampled row missing, both halves of B1 see it: before, by its key; after, by the sha256
    files2 = _result_files(tmp_path / "missing", designed, drop={("occam_B32", *k0)})
    with pytest.raises(pf.Incomplete, match="occam_B32"):
        pf.check_inputs_complete(designed, pf.result_keys(files2))
    ev.run("pf-b1m", synthetic=False, input_runs=[kit.run_id], prereg_version=FROZEN, prereg_path=frozen_prereg,
           raw_root=kit.roots.raw, gate_results=files2, settings=s, check_git=False, replicates_dir=tmp_path / "rep2",
           out=tmp_path / "out2")
    l2 = pf.load_evaluation(tmp_path / "out2", tmp_path / "rep2")
    with pytest.raises(pf.Incomplete, match="occam_B32: edit_set_sha256"):
        pf.check_export_complete(l2, designed)
    # a meta of another run is refused when the export is loaded
    shutil.copy(tmp_path / "out" / "meta.json", tmp_path / "out2" / "meta.json")
    with pytest.raises(pf.Refused, match="does not match the sha256|not the meta's"):
        pf.load_evaluation(tmp_path / "out2", tmp_path / "rep2")


def test_a_label_without_its_value_recorded_is_not_resolved_as_the_evaluator_reads_it(kit, tmp_path):
    from gate_fakes import SAMPLE_SEED
    from harness import records

    shutil.copytree(kit.roots.raw / kit.run_id, tmp_path / kit.run_id)
    d = tmp_path / kit.run_id / "loops" / kit.specs[0].loop_id
    recs = records.read_jsonl(d / "proposals.jsonl")
    hit = next(r for r in recs if r["a"] > 0 and r.get("accepted") and r["status"] == "valid")
    hit["label"] = None  # its status still says "resolved"
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    designed = pf.designed_edit_sets(tmp_path, [kit.run_id], [kit.design], settings=_fixture_settings(),
                                     sample_seed=SAMPLE_SEED)
    key = (kit.specs[0].loop_id, hit["a"])
    assert tuple(key) in {tuple(k) for k in designed["edit_keys"]}
    assert key not in {tuple(k) for k in designed["strata"]["pooled"]["all"]}


def test_the_clock_count_reads_the_harness_records(kit):
    out = pf.clock_count(kit.roots.raw, [kit.run_id])
    (arm, c), = out["per_arm"].items()
    recs = [r for sp in kit.specs for r in kit.records(sp) if r["a"] > 0]
    assert arm.startswith("F1/") and c["loops"] == 2 and c["loops_done"] == 2
    assert c["scanned"]["all"] == sum(bool(r.get("code_path")) for r in recs)
    assert c["no_code"] == sum(not r.get("code_path") for r in recs) and c["clock"]["all"] == 0
    assert all(r.get("failure_stage") == "reply" for r in recs if not r.get("code_path"))


def test_the_projection_on_a_fake_sandbox_occam_decide(kit, loop_data, tmp_path, monkeypatch):
    """A real gates.occam run and decide on the fixture's records (scripted LLM replies, the fake sandbox), as
    tests/test_gates_llm.py runs it: the decide output copied (B6), loaded as the confirmatory run (B12), the
    subsample rebuilt from the records, and the projection read with T recomputed by hand from the stored per-row
    arrays."""
    from gate_fakes import FIXTURE_SCOPE, SAMPLE_SEED, logistic
    from gates import common, occam, paid, prompts
    from harness import llm, records
    from harness.evaluator import FakeSandboxEvaluator
    from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body

    shutil.copytree(kit.roots.raw / kit.run_id, tmp_path / "raw" / kit.run_id)
    (tmp_path / "runs").mkdir()
    roots = replace(kit.roots, raw=tmp_path / "raw", local=tmp_path / "LOCAL", runs_dirs=(tmp_path / "runs",),
                    costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")

    def act(req):
        msgs = json.loads(req.data)["messages"]
        if msgs[0]["content"].startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0]):
            return ("body", chat_body(content="DESCRIPTION: weaker penalty"))
        return ("body", chat_body(content=logistic(0.25 if "CHANGE TO MAKE" in msgs[1]["content"] else 0.5)))

    monkeypatch.setattr(llm.urllib.request, "urlopen", FakeAPI(default=act))
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    monkeypatch.setattr(prompts, "APPROVED", True)
    monkeypatch.setattr(prompts, "APPROVED_ON", "test")
    monkeypatch.setattr(common, "sandbox_checks", lambda llm_code, roots, fake: {"evaluator": "fake-sandbox"})
    model = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
    s = occam.OccamSettings(describer=model, reproducer=model, subsample_probability=1.0, loop_sample_seed=SAMPLE_SEED,
                            **FIXTURE_SCOPE)
    out = tmp_path / "gates"
    res = occam.run("oc1", [kit.run_id], s, roots=roots, data=loop_data, evaluator=FakeSandboxEvaluator("gate"),
                    out_root=out, allow_paid=True, git={"git_commit": "t", "git_dirty_tracked": False,
                                                        "git_untracked_code": False},
                    sleep=lambda x: None, design_configs=[kit.design])
    assert res["exit_reason"] == "completed"
    occam.decide("oc1", data=loop_data, out_root=out)
    cp, cr = pf.copy_inputs("e", [out / "oc1" / "decisions.jsonl", out / "oc1" / "results.jsonl"],
                            dest_root=tmp_path / "copies")
    runs = [{"decisions": cp["copy"], "decisions_sha256": cp["sha256"], "results": cr["copy"],
             "results_sha256": cr["sha256"], "run_dir": out / "oc1"}]
    read = pf.Evaluation({}, {"gate_results_sha256": {"x": "f" * 64, "o": cr["sha256"]}},
                         SimpleNamespace(index={"run_id": None}))
    hs = common.settings_hash(s)
    with pytest.raises(pf.Refused, match="not the confirmatory Occam run's"):
        pf.load_occam_decide(runs, read)  # the fixture's settings are not the frozen ones
    with pytest.raises(pf.Refused, match="not the recorded copy"):
        pf.load_occam_decide([{**runs[0], "decisions_sha256": "0" * 64}], read, settings_sha256=hs)
    with pytest.raises(pf.Refused, match="not the recorded copy"):
        pf.load_occam_decide([{**runs[0], "results_sha256": "0" * 64}], read, settings_sha256=hs)
    with pytest.raises(pf.Refused, match="evaluation read"):  # a decide the evaluation did not read
        pf.load_occam_decide(runs, pf.Evaluation({}, {"gate_results_sha256": {"x": "f" * 64}}, read.rp),
                             settings_sha256=hs)
    rows_r = records.read_jsonl(cr["copy"])
    other = tmp_path / "other-results.jsonl"  # another decide's results: one edit's accept differs
    other.write_text("".join(json.dumps(dict(r, accept=not r["accept"]) if i == 0 else r) + "\n"
                             for i, r in enumerate(rows_r)), encoding="utf-8")
    oh = hashlib.sha256(other.read_bytes()).hexdigest()
    with pytest.raises(pf.Refused, match="not the copies of one decide"):
        pf.load_occam_decide([{**runs[0], "results": other, "results_sha256": oh}], None, settings_sha256=hs)
    with pytest.raises(pf.Refused, match="frozen PREREG"):  # the fake data's sessions ran under no PREREG
        pf.load_occam_decide(runs, read, settings_sha256=hs)
    decisions = pf.load_occam_decide(runs, read, settings_sha256=hs, prereg_sha256=None)
    with pytest.raises(pf.Refused, match="decided in two of the runs"):
        pf.load_occam_decide(runs + runs, read, settings_sha256=hs, prereg_sha256=None)
    live = out / "oc1" / "decisions.jsonl"  # the run folder's decisions no longer the copy's: another run, or redecided
    kept = live.read_bytes()
    rows_d = records.read_jsonl(live)
    i = next(j for j, r in enumerate(rows_d) if r["gate"] == "occam_B32")
    rows_d[i] = dict(rows_d[i], projection_unit=None)
    live.write_text("".join(json.dumps(r) + "\n" for r in rows_d), encoding="utf-8")
    with pytest.raises(pf.Refused, match="ranked decisions"):
        pf.load_occam_decide(runs, read, settings_sha256=hs, prereg_sha256=None)
    live.write_bytes(kept)
    designed = pf.designed_edit_sets(roots.raw, [kit.run_id], [kit.design], settings=_fixture_settings(),
                                     sample_seed=SAMPLE_SEED)
    edits = common.load_edits(roots.raw, [kit.run_id], edit_set="accepted", kinds=("scripted",))
    main, sub = occam.select(edits, sorted(sp.loop_id for sp in kit.specs), s)
    subsample = pf.projection_subsample(designed, probability=1.0)
    assert sorted(subsample) == sorted((k[1], k[2]) for k in sub) and len(subsample) == len(main)
    sc = pf.projection_scores(decisions, subsample, pf.projection_t_pair(roots.raw))
    assert len(sc["scored"]) + len(sc["no_projection"]) == len(subsample) and not sc["pending"]
    assert len(sc["scored"]) >= 2
    units = common.read_units(out / "oc1")
    for (lid, a), v in sc["scored"].items():
        row = v["row"]
        e = next(x for x in edits if (x.loop_id, x.a) == (lid, a))
        rec = next(r for r in kit.records(e.spec) if r["a"] == a)
        L = rec["label_rows"]
        tc = records.read_arrays(e.loop_dir / rec["arrays_path"])["t_ll"].astype(np.float64)[:L].mean()
        tp = records.read_arrays(out / "oc1" / units[row["projection_unit"]]["arrays"])["t_ll"].astype(np.float64)[
            :L].mean()
        assert v["d"] == pytest.approx(tc - tp, abs=1e-12) and units[row["projection_unit"]]["stage"] == "full"
        assert abs(tc - rec["T_ll"]) < 1e-6  # the stored float32 rows against the record's float64 T
    pair = pf.projection_t_pair(roots.raw)
    row = next(iter(sc["scored"].values()))["row"]
    with pytest.raises(pf.Refused, match="not a finished full-stream reproduction"):
        pair({**row, "projection_unit": "r/none"})
    with pytest.raises(pf.Refused, match="no Occam run folder"):
        pair({k: v for k, v in row.items() if k != "_run_dir"})
    reading = pf.projection_reading(sc, designed, _ev_of({**designed, "loops": pf.projection_frame(designed)}),
                                    run_id="e")
    assert set(reading["per_n"]) == {200, 2000}
    assert sum(r["with_projection"] for r in reading["per_n"].values()) == len(sc["scored"])


# B6: the copy helper -------------------------------------------------------------------------------------------------------
def test_copy_inputs_copies_unchanged_and_never_overwrites(tmp_path, capsys):
    src = []
    for name in ("m2-fresh-seed", "m2-occam"):
        p = tmp_path / "gates" / name / "results.jsonl"
        p.parent.mkdir(parents=True)
        p.write_bytes(b'{"gate": "x"}\r\n\x00' + name.encode())
        src.append(p)
    dec = tmp_path / "gates" / "m2-occam" / "decisions.jsonl"
    dec.write_bytes(b"{}\n")
    seen = []
    rows = pf.copy_inputs("m2-scm-eval", src + [dec], dest_root=tmp_path / "raw", on_copy=seen.append)
    assert seen == rows
    assert [Path(r["copy"]).relative_to(tmp_path / "raw").as_posix() for r in rows] == [
        "m2-scm-eval/inputs/m2-fresh-seed/results.jsonl", "m2-scm-eval/inputs/m2-occam/results.jsonl",
        "m2-scm-eval/inputs/m2-occam/decisions.jsonl"]
    for r, p in zip(rows, src + [dec]):
        assert Path(r["copy"]).read_bytes() == p.read_bytes()
        assert r["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(pf.Refused, match="exist already"):
        pf.copy_inputs("m2-scm-eval", src[:1], dest_root=tmp_path / "raw")
    twin = tmp_path / "elsewhere" / "m2-occam" / "results.jsonl"  # the same folder and file name: one destination
    twin.parent.mkdir(parents=True)
    twin.write_bytes(b"other")
    with pytest.raises(pf.Refused, match="named twice"):
        pf.copy_inputs("e3", [src[1], twin], dest_root=tmp_path / "raw")
    assert not (tmp_path / "raw" / "e3").exists()  # nothing was copied
    assert pf.main(["copy-inputs", "--run-id", "e2", "--dest-root", str(tmp_path / "raw"), "--file", str(src[0])]) == 0
    printed = capsys.readouterr().out
    assert hashlib.sha256(src[0].read_bytes()).hexdigest() in printed and "--gate-results" in printed
    assert pf.main(["copy-inputs", "--run-id", "e2", "--dest-root", str(tmp_path / "raw"), "--file", str(src[0])]) == 2


def test_the_module_states_where_it_lives_and_what_it_reads():
    doc = pf.__doc__
    assert "byte-identical" in doc and "B1-B12" in doc and "no score, label value or outcome" in doc
    assert re.search(r"Nothing under ``gates/`` changes", doc)
