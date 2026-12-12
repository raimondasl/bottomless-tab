"""analysis/g3_synth.py: the G3 runner's dry-run inputs (``docs/g3-interface.md`` 5.1), generated twice in its small
profile at a small B: the output is deterministic (every byte, but for the evaluator's own time stamps and the export
fingerprint they enter), and the generated loops pass ``post_freeze.designed_edit_sets``, the runner's selections and
its loop-row chain. Synthetic data only; nothing under ``results/`` is opened but the freeze record's settings, read
by ``post_freeze``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_runner as gr
from analysis import g3_synth as gs

B_TEST = 20
RUN_ID = "dry-g3-synth-test"
# files whose bytes carry the evaluator's own time stamps or the export's fingerprint (compared by content below)
VOLATILE = {"eval-scm/out/meta.json", "eval-real/out/meta.json", "eval-scm/replicates/replicates.npz",
            "eval-real/replicates/replicates.npz", "eval-scm/replicates/replicates.json",
            "eval-real/replicates/replicates.json", "top2.json"}


@pytest.fixture(scope="module")
def twice(tmp_path_factory):
    base = tmp_path_factory.mktemp("g3synth")
    a, b = base / "a", base / "b"
    ma = gs.generate(a, profile="small", B=B_TEST, h1h2_run_id=RUN_ID)
    mb = gs.generate(b, profile="small", B=B_TEST, h1h2_run_id=RUN_ID)
    return a, b, ma, mb


def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def test_the_output_is_deterministic(twice):
    a, b, ma, mb = twice
    assert ma == mb
    fa, fb = _files(a), _files(b)
    assert sorted(fa) == sorted(fb)
    for k in sorted(fa):
        if k in VOLATILE:
            continue
        assert fa[k].read_bytes() == fb[k].read_bytes(), k
    for ev in ("eval-scm", "eval-real"):
        ia = json.loads((a / ev / "replicates" / "replicates.json").read_text(encoding="utf-8"))
        ib = json.loads((b / ev / "replicates" / "replicates.json").read_text(encoding="utf-8"))
        for i in (ia, ib):
            i.pop("npz_sha256")
        assert ia == ib
        with np.load(a / ev / "replicates" / "replicates.npz") as za, \
                np.load(b / ev / "replicates" / "replicates.npz") as zb:
            assert sorted(za.files) == sorted(zb.files)
            for k in za.files:
                assert np.array_equal(za[k], zb[k], equal_nan=True), k
    ta, tb = (json.loads((r / "top2.json").read_text(encoding="utf-8")) for r in (a, b))
    assert {k: v for k, v in ta.items() if k != "export"} == {k: v for k, v in tb.items() if k != "export"}
    assert ta["top2"] is not None and len(ta["top2"]) == 2


def test_the_fixed_names_and_the_run_id_list(twice):
    a, _, m, _ = twice
    for v in gr.SYN.values():
        assert (a / v).exists(), v
    rl = json.loads((a / "runlist.json").read_text(encoding="utf-8"))
    assert gr.runlist_problems(rl) == []
    re_ = json.loads((a / "real_eval.json").read_text(encoding="utf-8"))
    assert gr.real_eval_problems(re_, gr._sha_file(a / "runlist.json")) == []
    assert rl["gated_arms"] == list(gs.GATED_ARMS) and m["B"] == B_TEST and m["profile"] == "small"
    # the arrays of the evaluated runs are byte-deterministic zips numpy reads
    some = next((a / "raw" / gs.GRID_RUN / "loops").iterdir())
    with np.load(some / "arrays" / "a0.npz") as z:
        assert set(z.files) == {"v_ll", "v_err", "tr_ll"}


def test_the_generated_loops_pass_designed_edit_sets_and_the_selections(twice):
    from analysis import post_freeze as pf
    from gates import common
    from gates import evaluate as gev

    a, _, _, _ = twice
    rl = json.loads((a / "runlist.json").read_text(encoding="utf-8"))
    re_ = json.loads((a / "real_eval.json").read_text(encoding="utf-8"))
    scm_cfg = a / rl["b6"]["design_config"]
    d = pf.designed_edit_sets(a / "raw", [gs.GRID_RUN], [scm_cfg])
    n_grid = rl["selections"]["luna"]["expected_loops"]
    assert d["loop_states"] == {"done": n_grid} and n_grid == gs.SMALL_INSTANCES * 3 * 10
    assert all(s["all"] for s in d["strata"].values()) and set(d["strata"]) >= {"n=200", "n=2000", "n=20000",
                                                                                 "n>=2000", "pooled"}
    dr = pf.designed_edit_sets(a / "raw", re_["input_runs"], [a / re_["design_config"]],
                               settings=gev.EvalSettings(seed_namespace="real"),
                               sample_seed=common.REAL_LOOP_SAMPLE_SEED)
    assert dr["loop_states"] == {"done": len(gs.SMALL_REAL) * 2 * 10}
    # every selection reads through the runner's chain, every done loop with a read at K = 100
    loops = gr.Loops(a / "raw", a / "committed", rl["excluded"])
    for name in gr.SELECTIONS:
        s = loops.select(name, rl["selections"][name])
        assert len(s.lines) == rl["selections"][name]["expected_loops"] > 0, name
        if name != "k300":
            assert len(gr.rows_of(s.lines, gr.READ_K, name)) == len(s.lines)
    # the luna and C3-TPE loops are those G2's selection takes (analysis/h1h2.py side_of and check_lines, read)
    luna = loops.select("luna", rl["selections"]["luna"]).lines
    assert {(ln["namespace"], ln["arm"], ln["disclosure"], ln["K"], ln["proposer_label"], ln["proposer_kind"],
             ln["model_requested"]) for ln in luna} == {("main", "F1", "D1", 100, "luna-flex", "llm", "gpt-6-luna")}
    assert {(ln["machine"], ln["machine_time_factor"]) for ln in luna} == {("h285", 0.292)}
    assert {ln["prereg_version"] for ln in luna} == {pf.FROZEN_PREREG_SHA256}
    assert {ln["index0_kind"] for ln in luna} == {"starter"}
    assert len({m for ln in luna for m in ln["models_returned"]}) == 1
    tpe = loops.select("tpe", rl["selections"]["tpe"]).lines
    assert all(ln["sandbox_check"]["status"] == "complete" and ln["sandbox_check"]["agree"] is True for ln in tpe)


FROZEN = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"


def _g2_side(spec: dict) -> str | None:
    """G2's selection predicate (``analysis/h1h2.py`` ``side_of``, restated here, not imported)."""
    p = spec.get("proposer") or {}
    if (spec.get("namespace"), spec.get("arm"), spec.get("disclosure"), spec.get("K")) != ("main", "F1", "D1", 100):
        return None
    n = spec.get("n_val")
    if p.get("kind") == "llm" and p.get("label") == "luna-flex" and p.get("model") == "gpt-6-luna" and \
            n in (200, 2000, 20000):
        return "luna"
    if p.get("kind") in ("c3-tpe", "c2") and n == 200:
        return "tpe" if p["kind"] == "c3-tpe" else "c2"
    return None


def g2_shape_problems(root: Path, configs: dict) -> tuple[list[str], dict]:
    """The H1/H2 module's selection and stops, which are G2's (``analysis/h1h2.py``'s ``design``, ``item_d``
    (``loop_states``), ``check_structure`` and ``check_lines``; read, not imported), on the generated m2-f1-grid and
    m2-controls loops: every started loop a loop of its run's config, in a folder of its loop id, with G2's synthetic
    fingerprint and the frozen PREREG; every designed loop done; luna and C3-TPE on the 285H at 0.292 with the starter
    at index 0; every C3-TPE sandbox check complete and agreeing; one returned luna model string. Returns the problems
    and the designed count per side."""
    from harness import config

    bad, designed, models = [], {"luna": 0, "tpe": 0, "c2": 0}, set()
    for run, side_run in ((gs.GRID_RUN, ("luna",)), (gs.CONTROLS_RUN, ("tpe", "c2"))):
        cfg = config.load_config(configs[run])
        ids = {s.loop_id for s in cfg.loops}
        want = {s.loop_id: _g2_side(s.to_json()) for s in cfg.loops if _g2_side(s.to_json()) in side_run}
        for side in want.values():
            designed[side] += 1
        for d in sorted((root / "raw" / run / "loops").iterdir()):
            spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
            key = f"{run}/{d.name}"
            if d.name not in ids or config.LoopSpec.from_json(spec).loop_id != d.name:
                bad.append(f"{key}: not a loop of its run's config, or not in its loop id's folder")
            if spec.get("key_fingerprint") != gs.FINGERPRINT or spec.get("prereg_version") != FROZEN:
                bad.append(f"{key}: fingerprint {spec.get('key_fingerprint')!r}, PREREG {spec.get('prereg_version')!r}")
        for lid, side in want.items():
            d = root / "raw" / run / "loops" / lid
            if not (d / "spec.json").is_file():
                bad.append(f"{run}/{lid}: a designed {side} loop was not generated")
                continue
            spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
            info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
            if info.get("done") is not True:
                bad.append(f"{run}/{lid}: not done")
            recs = [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if x]
            if side in ("luna", "tpe"):
                if (spec.get("machine"), spec.get("machine_time_factor")) != ("h285", 0.292):
                    bad.append(f"{run}/{lid}: machine {spec.get('machine')!r} at {spec.get('machine_time_factor')!r}")
                if recs[0]["proposer_kind"] != "starter":
                    bad.append(f"{run}/{lid}: index 0 is {recs[0]['proposer_kind']!r}")
            if side == "tpe":
                chk = json.loads((d / "sandbox_check.json").read_text(encoding="utf-8"))
                if chk.get("status") != "complete" or chk.get("agree") is not True:
                    bad.append(f"{run}/{lid}: sandbox check {chk}")
            if side == "luna":
                models |= {r["model_returned"] for r in recs if r.get("model_returned")}
    if len(models) != 1:
        bad.append(f"the luna loops returned {sorted(models)}, not one model string")
    return bad, designed


def test_the_h1h2_runs_are_shaped_as_g2s_synthetic_loops(twice):
    """At A11 the H1/H2 module's dry run reads these two runs; it takes only loops shaped as G2's own synthetic
    ones."""
    a = twice[0]
    configs = {r: a / gs.SMALL_CONFIGS[r] for r in (gs.GRID_RUN, gs.CONTROLS_RUN)}
    bad, designed = g2_shape_problems(a, configs)
    assert bad == []
    # the small profile's design: 3 instances; the full profile's is G2's 360, 120 and 120
    assert designed == {"luna": gs.SMALL_INSTANCES * 3 * 10, "tpe": gs.SMALL_INSTANCES * 10,
                        "c2": gs.SMALL_INSTANCES * 10}
    assert gs.FINGERPRINT == "h1h2-synthetic"


def test_the_synthetic_h1h2_file_passes_the_runners_checks(twice):
    a, _, m, _ = twice
    obj = json.loads((a / "h1h2_g3.json").read_text(encoding="utf-8"))
    assert gr.h1h2_file_problems(obj, run_id=RUN_ID, B=B_TEST, dry=True, prereg_version=None, commit=None,
                                 h1h2_commit=None) == []
    assert m["h1h2_g3.json"]["sha256"] == gr._sha_file(a / "h1h2_g3.json")
    assert gr.h1h2_checks_flag(obj, True) == "null"


def test_a_profile_or_b_outside_the_rules_is_refused(tmp_path):
    with pytest.raises(gs.SynthRefused):
        gs.generate(tmp_path / "x", profile="medium", B=B_TEST)
    with pytest.raises(gs.SynthRefused):
        gs.generate(tmp_path / "y", profile="small", B=0)
