"""analysis/occam_projection.py (R36, M4, exploratory): the Occam projection's reading wrapper, on synthetic records.

The fixture is the harness's own records on the fake sandbox (``tests/test_post_freeze.py``'s ``kit`` and
``_fixture_settings``, imported as they are) with a real ``gates.occam`` run and decide on them, set up as
``test_the_projection_on_a_fake_sandbox_occam_decide`` sets it up (scripted LLM replies, the fake sandbox), the decide
output and three stand-in gate result files copied as B6 copies them (``post_freeze.copy_inputs``), and a real
``gates.evaluate`` run named ``m2-eval-scm`` on those copies. The confirmatory constants the CLI passes (the grid's
run id, B6's copies' sha256, the grid config's sha256, the Occam settings' sha256, the sessions' PREREG) are replaced
per test by the fixture's own values (``patched``); ``test_the_cli_passes_the_confirmatory_values`` checks the
constants themselves against their sources. No record of a real run is read.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import b1_check
from analysis import g3_b6
from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import occam_projection as op
from analysis import post_freeze as pf
from test_post_freeze import FROZEN, _fixture_settings, frozen_prereg, kit, needs_freeze  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
B_EVAL = 40  # the fixture evaluation's replicates, counted as its primary count (as test_post_freeze's B_TEST)
EVAL_ID = "m2-eval-scm"
GATE_RUNS = {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed", "m2-train-cv": "train-cv"}
FIXED = (re.compile(r"wrote (\(outside the repository\)/)?\S+"),
         re.compile(r"(summary\.json|summary\.md|meta\.json) sha256: [0-9a-f]{64}"),
         re.compile(r"done"), re.compile(r"refused: [a-z0-9-]+"))
CHECK_EXPORT_VERSION = pf.check_export_version  # B7's reader with section 11's chain (before any test patches it)


def _write_rows(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _stand_in(g: str, keys) -> list[dict]:
    return [{"gate": g, "loop_id": lid, "a": a, "score": 0.1 * (a % 3) - 0.05, "accept": a % 2 == 0,
             "extra_fits": 1.0, "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": 1.0} for lid, a in keys]


def _runlist(path: Path, *, copies: dict, input_runs: list, eval_id: str = EVAL_ID, replacements=(),
             loop_list: str = "0" * 64) -> tuple[Path, str]:
    obj = {"format": "bottomless-g3-runlist-v1", "prereg_sha256": FROZEN,
           "b6": {"scm_evaluation_run_id": eval_id, "input_runs": list(input_runs),
                  "design_config": "harness/configs/m2-f1-grid.json", "loop_list_sha256": loop_list,
                  "gate_runs": dict(GATE_RUNS), "copies": dict(copies)},
           "selections": {}, "replacements": list(replacements), "excluded": [], "vprime_real_exclusions": [],
           "gated_arms": ["gated-x", "gated-y"], "descriptive_runs": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def world(kit, loop_data, tmp_path_factory, frozen_prereg):  # noqa: F811 - the imported fixtures
    from gate_fakes import FIXTURE_SCOPE, SAMPLE_SEED, logistic
    from gates import common, occam, paid, prompts
    from gates import evaluate as gev
    from gates.scores import GateSettings
    from harness import llm
    from harness.evaluator import FakeSandboxEvaluator
    from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body

    tmp = tmp_path_factory.mktemp("m4-occam-projection")
    shutil.copytree(kit.roots.raw / kit.run_id, tmp / "raw" / kit.run_id)
    (tmp / "runs").mkdir()
    roots = dataclasses.replace(kit.roots, raw=tmp / "raw", local=tmp / "LOCAL", runs_dirs=(tmp / "runs",),
                                costs_csv=tmp / "costs.csv", env_file=tmp / "missing.env")

    def act(req):
        msgs = json.loads(req.data)["messages"]
        if msgs[0]["content"].startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0]):
            return ("body", chat_body(content="DESCRIPTION: weaker penalty"))
        return ("body", chat_body(content=logistic(0.25 if "CHANGE TO MAKE" in msgs[1]["content"] else 0.5)))

    model = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
    s_occam = occam.OccamSettings(describer=model, reproducer=model, subsample_probability=1.0,
                                  loop_sample_seed=SAMPLE_SEED, **FIXTURE_SCOPE)
    gates_root = tmp / "gates"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(llm.urllib.request, "urlopen", FakeAPI(default=act))
        mp.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
        mp.setattr(prompts, "APPROVED", True)
        mp.setattr(prompts, "APPROVED_ON", "test")
        mp.setattr(common, "sandbox_checks", lambda llm_code, roots, fake: {"evaluator": "fake-sandbox"})
        res = occam.run("m2-occam", [kit.run_id], s_occam, roots=roots, data=loop_data,
                        evaluator=FakeSandboxEvaluator("gate"), out_root=gates_root, allow_paid=True,
                        git={"git_commit": "t", "git_dirty_tracked": False, "git_untracked_code": False},
                        sleep=lambda x: None, design_configs=[kit.design])
        assert res["exit_reason"] == "completed"
        occam.decide("m2-occam", data=loop_data, out_root=gates_root)

    s_designed = _fixture_settings()
    designed = pf.designed_edit_sets(roots.raw, [kit.run_id], [kit.design], settings=s_designed,
                                     sample_seed=SAMPLE_SEED)
    pooled = designed["strata"]["pooled"]
    sources = [_write_rows(gates_root / "m2-judge" / "results.jsonl", _stand_in("llm_judge", pooled["all"])),
               gates_root / "m2-occam" / "results.jsonl", gates_root / "m2-occam" / "decisions.jsonl",
               _write_rows(gates_root / "m2-fresh-seed" / "results.jsonl", _stand_in("fresh_seed", pooled["sample"])),
               _write_rows(gates_root / "m2-train-cv" / "results.jsonl", _stand_in("train_cv", pooled["sample"]))]
    rows = pf.copy_inputs(EVAL_ID, sources, dest_root=tmp / "gates-eval")
    copies_root = tmp / "gates-eval" / EVAL_ID / "inputs"
    copies = {f"{Path(r['copy']).parent.name}/{Path(r['copy']).name}": r["sha256"] for r in rows}
    assert sorted(copies) == sorted(b1_check.COPIES_SHA256)  # the fixture's copies carry B6's five keys
    results = [copies_root / k for k in sorted(copies) if k.endswith("/results.jsonl")]

    s_eval = dataclasses.replace(s_designed, primary_bootstrap=B_EVAL)
    assert s_eval.bootstrap == B_EVAL

    def evaluate(run_id, files, name):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gev, "PRIMARY_BOOTSTRAP", B_EVAL)  # so the export counts B_EVAL as its primary count
            gev.run(run_id, synthetic=False, input_runs=[kit.run_id], prereg_version=FROZEN,
                    prereg_path=frozen_prereg, raw_root=roots.raw, gate_results=files, settings=s_eval,
                    check_git=False, replicates_dir=tmp / name / "rep", out=tmp / name / "out")
        return tmp / name / "out", tmp / name / "rep"

    scm_out, scm_reps = evaluate(EVAL_ID, results, "eval")
    # an evaluation that did not read the Occam decide's results copy (the other three copies only)
    other_out, other_reps = evaluate(EVAL_ID, [p for p in results if p.parent.name != "m2-occam"], "eval-other")

    # B7's chain for the fixture: the export's PREREG (the frozen one) with the fixture's evaluator and gate settings
    settings_file = tmp / "chain" / "settings.json"
    settings_file.parent.mkdir()
    settings_file.write_text(json.dumps({"gates.evaluate --seed-namespace scm": {
        "settings": s_eval.to_json(), "gate_settings": GateSettings().to_json()}}, sort_keys=True), encoding="utf-8")
    chain = ({"sha256": FROZEN, "frozen": "test", "settings_file": settings_file,
              "settings_sha256": hashlib.sha256(settings_file.read_bytes()).hexdigest(),
              "changes_evaluator": {"scm": False, "real": False}},)
    runlist, runlist_sha = _runlist(tmp / "runlist.json", copies=copies, input_runs=[kit.run_id],
                                    loop_list=g3_b6.loop_list_sha256(designed))
    return SimpleNamespace(
        tmp=tmp, raw=roots.raw, run_id=kit.run_id, design=kit.design,
        design_sha=hashlib.sha256(Path(kit.design).read_bytes()).hexdigest(), designed=designed,
        s_designed=s_designed, sample_seed=SAMPLE_SEED, hs=common.settings_hash(s_occam), copies=copies,
        copies_root=copies_root, occam_dir=gates_root / "m2-occam", scm_out=scm_out, scm_reps=scm_reps,
        other_out=other_out, other_reps=other_reps, chain=chain, runlist=runlist, runlist_sha=runlist_sha,
        kit=kit)


@pytest.fixture
def patched(world, monkeypatch):
    """The fixture's values in place of the confirmatory constants the CLI passes, and the fixture's evaluator settings
    as B7's frozen ones (``check_export_version``'s chain, as test_post_freeze's ``frozen_chain`` replaces it)."""
    from gates import common

    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", B_EVAL)
    monkeypatch.setattr(pf, "check_export_version", functools.partial(pf.check_export_version, chain=world.chain))
    monkeypatch.setattr(op, "INPUT_RUNS", (world.run_id,))
    monkeypatch.setattr(op, "COPIES_SHA256", dict(world.copies))
    monkeypatch.setattr(op, "DESIGN_CONFIG_SHA256", world.design_sha)
    monkeypatch.setattr(op, "OCCAM_SETTINGS_SHA256", world.hs)
    monkeypatch.setattr(op, "SESSIONS_PREREG_SHA256", None)  # the fake data's sessions ran under no PREREG
    monkeypatch.setattr(common, "SUBSAMPLE_PROBABILITY", 1.0)  # the fixture's Occam run took every sampled edit
    monkeypatch.setattr(g3_b6, "designed_sets", lambda raw, runs, cfg: pf.designed_edit_sets(
        Path(raw), list(runs), [Path(cfg)], settings=world.s_designed, sample_seed=world.sample_seed))
    return world


def _args(w, out: Path, err: Path, **over) -> list[str]:
    vals = {"--run-id": Path(out).name, "--runlist": w.runlist, "--runlist-sha256": w.runlist_sha,
            "--scm-eval-out": w.scm_out, "--scm-replicates": w.scm_reps, "--copies-root": w.copies_root,
            "--occam-run-dir": w.occam_dir, "--design-config": w.design, "--raw-root": w.raw, "--out": out,
            "--err": err}
    vals.update(over)
    argv = ["run"]
    for k, v in vals.items():
        if v is not None:
            argv += [k, str(v)]
    return argv


def _norm(obj):
    return json.loads(json.dumps(ls.committed(obj), sort_keys=True))


def _direct(w, Bs, replacements=()):
    """The readings by direct calls of post_freeze's functions, as the spec's steps name them."""
    ev = pf.load_evaluation(w.scm_out, w.scm_reps,
                            copies={k: v for k, v in w.copies.items() if k.endswith("/results.jsonl")})
    designed = pf.designed_edit_sets(w.raw, [w.run_id], [w.design], settings=w.s_designed, sample_seed=w.sample_seed)
    decisions = pf.load_occam_decide([{
        "decisions": w.copies_root / "m2-occam" / "decisions.jsonl", "decisions_sha256": w.copies[op.OCCAM_DECISIONS],
        "results": w.copies_root / "m2-occam" / "results.jsonl", "results_sha256": w.copies[op.OCCAM_RESULTS],
        "run_dir": w.occam_dir}], ev, settings_sha256=w.hs, prereg_sha256=None)
    sub = pf.projection_subsample(designed, probability=1.0)
    pair = pf.projection_t_pair(w.raw)
    out = {}
    for b in Bs:
        sc = pf.projection_scores(decisions, sub, pair, B=b)
        out[b] = (pf.projection_reading(sc, designed, ev, replacements=list(replacements), run_id=EVAL_ID), sc)
    return out


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _all_fixed(lines) -> bool:
    return all(any(p.fullmatch(x) for p in FIXED) for x in lines)


# the CLI's output is post_freeze's readings ---------------------------------------------------------------------------
@needs_freeze
def test_the_cli_writes_the_direct_readings_and_prints_fixed_lines(patched, tmp_path, capsys):
    w = patched
    out, err = tmp_path / "out" / "m4-test-occam-projection", tmp_path / "err" / "op.err"
    assert op.main(_args(w, out, err)) == 0
    lines = _lines(capsys.readouterr().out)
    assert lines[0] == f"wrote {op.rel(out)}" and lines[-1] == "done" and len(lines) == 5
    assert lines[0] == f"wrote {op.OUTSIDE}/m4-test-occam-projection"  # the fixture's folder is outside the repository
    assert str(tmp_path) not in "".join(lines) and tmp_path.as_posix() not in "".join(lines)
    assert _all_fixed(lines)
    for name in ("summary.json", "summary.md", "meta.json"):
        assert f"{name} sha256: {hashlib.sha256((out / name).read_bytes()).hexdigest()}" in lines
    got = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    reading, sc = _direct(w, [32])[32]
    assert got == _norm(reading) and "exploratory_by_B" not in got
    assert got["B"] == 32 and got["label"] == pf.projection_label(32) and "exploratory" in got["role"]
    assert got["unit"] == pf.PROJECTION_UNIT and got["run_id"] == EVAL_ID
    assert sum(r["with_projection"] for r in got["per_n"].values()) == len(sc["scored"]) >= 2
    for n, r in got["per_n"].items():
        assert r["seed_string"] == f"20261016/inference/occam-projection/n{n}/B32" and r["replicates"] == 2000
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "exploratory" in md and "## What this does not show" in md and "## B = 32" in md
    assert md.count("| n | Subsample edits |") == 1


@needs_freeze
def test_the_mean_is_t_child_minus_t_projection_from_the_stored_arrays(patched, tmp_path, capsys):
    """A second implementation of the point: T(child) and T(projection) re-read by hand from the stored per-row arrays
    on the label rows, their difference averaged per n."""
    from gates.common import read_units
    from harness import records

    w = patched
    out = tmp_path / "out"
    assert op.main(_args(w, out, tmp_path / "e.err")) == 0
    capsys.readouterr()
    got = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    units = read_units(w.occam_dir)
    by_n: dict[int, list[float]] = {}
    for r in records.read_jsonl(w.copies_root / "m2-occam" / "decisions.jsonl"):
        if r["gate"] != "occam_B32" or not r["in_subsample"] or r.get("projection_unit") is None:
            continue
        d = w.raw / r["source_run"] / "loops" / r["loop_id"]
        rec = next(x for x in records.read_jsonl(d / "proposals.jsonl") if x["a"] == r["a"])
        L = rec["label_rows"]
        tc = records.read_arrays(d / rec["arrays_path"])["t_ll"].astype(np.float64)[:L].mean()
        tp = records.read_arrays(w.occam_dir / units[r["projection_unit"]]["arrays"])["t_ll"].astype(
            np.float64)[:L].mean()
        by_n.setdefault(int(r["n_val"]), []).append(tc - tp)
    assert sorted(int(n) for n, r in got["per_n"].items() if r["with_projection"]) == sorted(by_n)
    for n, ds in by_n.items():
        assert got["per_n"][str(n)]["mean"] == pytest.approx(sum(ds) / len(ds), abs=1e-12)
        assert got["per_n"][str(n)]["with_projection"] == len(ds)


@needs_freeze
def test_also_b_blocks_are_labelled_by_b_and_never_pooled(patched, tmp_path, capsys):
    w = patched
    out = tmp_path / "out"
    assert op.main(_args(w, out, tmp_path / "e.err", **{"--also-B": "0,16,64"})) == 0
    assert _all_fixed(_lines(capsys.readouterr().out))
    got = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    direct = _direct(w, [32, 0, 16, 64])
    assert {k: v for k, v in got.items() if k != "exploratory_by_B"} == _norm(direct[32][0])
    assert sorted(got["exploratory_by_B"], key=int) == ["0", "16", "64"]
    for b in (0, 16, 64):
        blk = got["exploratory_by_B"][str(b)]
        assert blk == _norm(direct[b][0])  # each B's own scores, its own bootstrap: nothing pooled across B
        assert blk["B"] == b and blk["label"] == pf.projection_label(b) and blk["label"].startswith("exploratory")
        assert all(r["seed_string"].endswith(f"/B{b}") for r in blk["per_n"].values())
        assert sum(r["with_projection"] for r in blk["per_n"].values()) == len(direct[b][1]["scored"])
    assert "fresh-agent recovery" in got["exploratory_by_B"]["0"]["label"]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.count("| n | Subsample edits |") == 4
    for b in (0, 16, 64):
        assert f"## Exploratory: B = {b} (not pooled with any other B)" in md
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["B"] == 32 and meta["also_B"] == [0, 16, 64]


@needs_freeze
def test_replacements_pass_through_to_the_reading(patched, tmp_path, capsys):
    w = patched
    rl, sha = _runlist(tmp_path / "rl.json", copies=w.copies, input_runs=[w.run_id],
                       replacements=[{"run_id": w.run_id, "loop_id": "x", "replaces": "other/y"}])
    out = tmp_path / "out"
    assert op.main(_args(w, out, tmp_path / "e.err", **{"--runlist": rl, "--runlist-sha256": sha})) == 0
    capsys.readouterr()
    got = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "without_replacements" in got
    assert got == _norm(_direct(w, [32], replacements=[w.run_id])[32][0])


@needs_freeze
def test_meta_records_the_inputs_versions_and_git_state_with_relative_paths(patched, tmp_path, capsys):
    w = patched
    out = tmp_path / "m4-test-occam-projection"
    assert op.main(_args(w, out, tmp_path / "e.err")) == 0
    capsys.readouterr()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("git_commit", "git_dirty", "git_untracked_code", "command", "started_utc", "finished_utc", "packages",
              "threads", "cpu_seconds"):
        assert k in meta, k
    assert meta["exit_reason"] == "done" and meta["run_id"] == "m4-test-occam-projection" and meta["tokens"] == 0
    assert meta["prereg"]["export"] == FROZEN
    assert meta["prereg"]["checkout"] == hashlib.sha256((REPO / "PREREG.md").read_bytes()).hexdigest()
    assert meta["runlist"]["sha256"] == w.runlist_sha
    ev = pf.load_evaluation(w.scm_out, w.scm_reps)
    assert meta["evaluation"]["run_id"] == EVAL_ID and meta["evaluation"]["export_fingerprint"] == \
        pf.export_fingerprint(ev.rp)
    assert {k: v["sha256"] for k, v in meta["copies"].items()} == w.copies
    assert meta["occam"]["settings_sha256"] == w.hs
    assert meta["script_sha256"] == hashlib.sha256((REPO / "analysis" / "occam_projection.py").read_bytes()).hexdigest()
    assert meta["post_freeze_sha256"] == hashlib.sha256((REPO / "analysis" / "post_freeze.py").read_bytes()).hexdigest()
    assert meta["outputs_sha256"] == {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                                      for n in ("summary.json", "summary.md")}
    assert meta["designed"]["loop_list_sha256"]["now"] == meta["designed"]["loop_list_sha256"]["runlist"]
    named = {Path(x["path"]).name for x in meta["inputs"]}
    assert {"runlist.json", "replicates.json", "replicates.npz", "units.jsonl", "decisions.jsonl"} <= named
    assert meta["loop_files"] and all(re.fullmatch(r"[0-9a-f]{64}", x["sha256"]) for x in meta["loop_files"])
    assert "written after G3" in meta["written_after_g3"]
    # no absolute or home path in any output (the fixture's folders are outside the repository)
    home = str(Path.home())
    for name in ("summary.json", "summary.md", "meta.json"):
        text = (out / name).read_text(encoding="utf-8")
        assert home not in text and home.replace("\\", "/") not in text and str(w.tmp) not in text
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), name
    assert all(x["path"].startswith(op.OUTSIDE + "/") for x in meta["inputs"])
    assert "git_error" not in meta or meta["git_commit"] is None


@needs_freeze
def test_meta_records_why_the_git_state_could_not_be_read(patched, tmp_path, capsys, monkeypatch):
    from gates import common

    monkeypatch.setattr(common, "git_info", lambda: {"git_commit": None, "git_dirty_tracked": None,
                                                     "git_untracked_code": None, "error": "git status exited 128: x"})
    out = tmp_path / "out"
    assert op.main(_args(patched, out, tmp_path / "e.err")) == 0
    capsys.readouterr()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["git_commit"] is None and meta["git_error"] == "git status exited 128: x"


@needs_freeze
def test_read_projection_with_its_test_keywords_builds_the_designed_sets_itself(patched, monkeypatch):
    """The ``settings``/``sample_seed`` branch: ``g3_b6.designed_sets`` is not called, and the readings equal the direct
    calls' (B = 32 and an exploratory B)."""
    w = patched

    def not_called(*a, **k):
        raise AssertionError("g3_b6.designed_sets is the CLI's branch, not this one")

    monkeypatch.setattr(g3_b6, "designed_sets", not_called)
    res = op.read_projection(w.runlist, runlist_sha256=w.runlist_sha, scm_out=w.scm_out, scm_reps=w.scm_reps,
                             copies_root=w.copies_root, occam_run_dir=w.occam_dir, design_config=w.design,
                             raw_root=w.raw, also_B=(16,), settings_sha256=w.hs, prereg_sha256=None,
                             settings=w.s_designed, sample_seed=w.sample_seed)
    direct = _direct(w, [32, 16])
    summary = _norm(res["summary"])
    assert {k: v for k, v in summary.items() if k != "exploratory_by_B"} == _norm(direct[32][0])
    assert summary["exploratory_by_B"] == {"16": _norm(direct[16][0])}
    lls = res["provenance"]["designed"]["loop_list_sha256"]
    assert lls["now"] == lls["runlist"] == g3_b6.loop_list_sha256(w.designed)


# refusals -------------------------------------------------------------------------------------------------------------
def _refused(argv, err: Path, capsys, code: str, out: Path | None = None) -> None:
    assert op.main(argv) == 2
    lines = _lines(capsys.readouterr().out)
    assert lines == [f"refused: {code}"], lines
    if out is not None:
        assert not out.exists() or code == "output-exists"
    if code not in ("arguments", "err-exists"):
        assert err.read_text(encoding="utf-8").startswith(f"refused: {code}")


@needs_freeze
def test_a_runlist_hash_mismatch_is_refused(patched, tmp_path, capsys):
    out, err = tmp_path / "out", tmp_path / "e.err"
    _refused(_args(patched, out, err, **{"--runlist-sha256": "0" * 64}), err, capsys, "runlist-sha256", out)


@needs_freeze
def test_copy_sha256_mismatches_are_refused(patched, tmp_path, capsys):
    w = patched
    # the run-id list's b6.copies are not B6's recorded copies
    bad = dict(w.copies, **{op.OCCAM_DECISIONS: "0" * 64})
    rl, sha = _runlist(tmp_path / "rl.json", copies=bad, input_runs=[w.run_id])
    out, err = tmp_path / "out", tmp_path / "e1.err"
    _refused(_args(w, out, err, **{"--runlist": rl, "--runlist-sha256": sha}), err, capsys, "copies", out)
    # a copy whose bytes are not its recorded sha256: each Occam copy, and another gate's
    for i, key in enumerate((op.OCCAM_DECISIONS, op.OCCAM_RESULTS, "m2-judge/results.jsonl")):
        root = tmp_path / f"copies{i}"
        shutil.copytree(w.copies_root, root)
        with open(root / key, "ab") as f:
            f.write(b"\n")
        err = tmp_path / f"e2-{i}.err"
        _refused(_args(w, out, err, **{"--copies-root": root}), err, capsys, "copies", out)
    # a missing copy
    root = tmp_path / "copies-missing"
    shutil.copytree(w.copies_root, root)
    (root / op.OCCAM_DECISIONS).unlink()
    err = tmp_path / "e3.err"
    _refused(_args(w, out, err, **{"--copies-root": root}), err, capsys, "copies", out)


@needs_freeze
def test_an_existing_out_and_an_existing_err_are_refused(patched, tmp_path, capsys):
    out, err = tmp_path / "out", tmp_path / "e.err"
    out.mkdir()
    _refused(_args(patched, out, err), err, capsys, "output-exists", out)
    assert list(out.iterdir()) == []  # nothing written into it
    assert err.exists()
    _refused(_args(patched, tmp_path / "out2", err), err, capsys, "err-exists", tmp_path / "out2")


@needs_freeze
def test_an_evaluation_the_decide_was_not_read_by_is_refused(patched, tmp_path, capsys):
    w = patched
    out, err = tmp_path / "out", tmp_path / "e.err"
    _refused(_args(w, out, err, **{"--scm-eval-out": w.other_out, "--scm-replicates": w.other_reps}), err, capsys,
             "evaluation", out)
    # and B12's own check refuses it too, by the results copy's sha256 (post_freeze.load_occam_decide)
    ev = pf.load_evaluation(w.other_out, w.other_reps)
    with pytest.raises(pf.Refused, match="evaluation read"):
        pf.load_occam_decide([{"decisions": w.copies_root / op.OCCAM_DECISIONS,
                               "decisions_sha256": w.copies[op.OCCAM_DECISIONS],
                               "results": w.copies_root / op.OCCAM_RESULTS,
                               "results_sha256": w.copies[op.OCCAM_RESULTS], "run_dir": w.occam_dir}], ev,
                              settings_sha256=w.hs, prereg_sha256=None)


@needs_freeze
def test_other_refusals(patched, tmp_path, capsys, monkeypatch):
    w = patched
    out = tmp_path / "out"
    n = iter(range(100))

    def err():
        return tmp_path / f"e{next(n)}.err"

    e = err()  # the run-id list names another evaluation
    rl, sha = _runlist(tmp_path / "rl1.json", copies=w.copies, input_runs=[w.run_id], eval_id="m2-eval-other")
    _refused(_args(w, out, e, **{"--runlist": rl, "--runlist-sha256": sha}), e, capsys, "runlist", out)
    e = err()  # other input runs
    rl, sha = _runlist(tmp_path / "rl2.json", copies=w.copies, input_runs=[w.run_id, "m2-controls"])
    _refused(_args(w, out, e, **{"--runlist": rl, "--runlist-sha256": sha}), e, capsys, "runlist", out)
    e = err()  # not JSON
    (tmp_path / "rl3.json").write_text("not json", encoding="utf-8")
    sha = hashlib.sha256((tmp_path / "rl3.json").read_bytes()).hexdigest()
    _refused(_args(w, out, e, **{"--runlist": tmp_path / "rl3.json", "--runlist-sha256": sha}), e, capsys, "runlist",
             out)
    for bad in ("32", "8", "0,0", "x"):  # --also-B: distinct values of 0, 16, 64 only
        e = err()
        _refused(_args(w, out, e, **{"--also-B": bad}), e, capsys, "arguments", out)
    e = err()
    _refused(_args(w, out, e, **{"--run-id": "../bad"}), e, capsys, "arguments", out)
    e = err()  # --out is not results/occam-projection/<run_id>: its folder is named for another run id
    _refused(_args(w, out, e, **{"--run-id": "m4-other-run"}), e, capsys, "output-name", out)
    e = err()
    _refused(_args(w, out, e, **{"--runlist-sha256": "ABC"}), e, capsys, "arguments", out)
    e = err()
    _refused(_args(w, out, e, **{"--raw-root": None}), e, capsys, "arguments", out)  # a required argument missing
    e = err()
    monkeypatch.setattr(op, "DESIGN_CONFIG_SHA256", "0" * 64)  # the design config is not the grid's
    _refused(_args(w, out, e), e, capsys, "design-config", out)
    monkeypatch.setattr(op, "DESIGN_CONFIG_SHA256", w.design_sha)
    e = err()
    monkeypatch.setattr(op, "OCCAM_SETTINGS_SHA256", pf.OCCAM_SETTINGS_SHA256)  # the fixture's are not the frozen ones
    _refused(_args(w, out, e), e, capsys, "occam-decide", out)
    monkeypatch.setattr(op, "OCCAM_SETTINGS_SHA256", w.hs)
    e = err()
    monkeypatch.setattr(op, "SESSIONS_PREREG_SHA256", FROZEN)  # the fixture's sessions ran under no PREREG
    _refused(_args(w, out, e), e, capsys, "occam-decide", out)
    monkeypatch.setattr(op, "SESSIONS_PREREG_SHA256", None)
    e = err()
    monkeypatch.setattr(pf, "check_export_version", CHECK_EXPORT_VERSION)  # section 11's chain: B7 refuses the
    _refused(_args(w, out, e), e, capsys, "evaluation", out)               # fixture's settings (not the frozen ones)
    monkeypatch.setattr(pf, "check_export_version", functools.partial(CHECK_EXPORT_VERSION, chain=w.chain))
    e = err()
    monkeypatch.setattr(op, "EVAL_RUN_ID", "m2-eval-other")  # the export is of another run than B6's evaluation
    rl, sha = _runlist(tmp_path / "rl4.json", copies=w.copies, input_runs=[w.run_id], eval_id="m2-eval-other")
    _refused(_args(w, out, e, **{"--runlist": rl, "--runlist-sha256": sha}), e, capsys, "evaluation", out)
    monkeypatch.setattr(op, "EVAL_RUN_ID", EVAL_ID)
    assert op.main(_args(w, out, err())) == 0  # and with everything restored it runs
    capsys.readouterr()


def test_read_projection_refuses_bad_b_values(tmp_path):
    for B, also in ((32, (32,)), (32, (0, 0)), ("32", ())):
        with pytest.raises(op.Refused) as e:
            op.read_projection(tmp_path / "none.json", runlist_sha256="0" * 64, scm_out=tmp_path, scm_reps=tmp_path,
                               copies_root=tmp_path, occam_run_dir=tmp_path, design_config=tmp_path, raw_root=tmp_path,
                               B=B, also_B=also)
        assert e.value.code == "arguments"


# the confirmatory values and the module's place -----------------------------------------------------------------------
def test_the_cli_passes_the_confirmatory_values():
    assert op.EVAL_RUN_ID == "m2-eval-scm" and op.INPUT_RUNS == ("m2-f1-grid",)
    assert op.COPIES_SHA256 == b1_check.COPIES_SHA256 and len(op.COPIES_SHA256) == 5
    assert op.COPIES_SHA256[op.OCCAM_DECISIONS].startswith("10bae738")
    assert op.COPIES_SHA256[op.OCCAM_RESULTS].startswith("80c2e896")
    cfg = REPO / "harness" / "configs" / "m2-f1-grid.json"
    assert op.DESIGN_CONFIG_SHA256 == hashlib.sha256(cfg.read_bytes()).hexdigest()  # the committed grid config
    assert op.OCCAM_SETTINGS_SHA256 == pf.OCCAM_SETTINGS_SHA256 and op.OCCAM_SETTINGS_SHA256.startswith("0b9e75b3")
    assert op.SESSIONS_PREREG_SHA256 == pf.FROZEN_PREREG_SHA256 and op.SESSIONS_PREREG_SHA256.startswith("e1550896")
    sig = inspect.signature(op.read_projection).parameters
    assert sig["B"].default == 32 and sig["settings_sha256"].default == pf.OCCAM_SETTINGS_SHA256
    assert sig["prereg_sha256"].default == pf.FROZEN_PREREG_SHA256
    assert sig["settings"].default is None and sig["sample_seed"].default is None
    assert op.ALSO_B == (0, 16, 64)
    src = inspect.getsource(op.main)
    assert "settings_sha256=OCCAM_SETTINGS_SHA256" in src and "prereg_sha256=SESSIONS_PREREG_SHA256" in src
    assert "B=pf.PROJECTION_B" in src and "sample_seed" not in src and " settings=" not in src


def test_the_frozen_and_scoring_modules_are_untouched():
    """The wrapper adds a module: post_freeze.py keeps the sha256 the G3 register prints (decisions :8535), and the four
    frozen files keep PREREG.md:1155's."""
    assert hashlib.sha256((REPO / "analysis" / "post_freeze.py").read_bytes()).hexdigest() == \
        "6586f9226d9d304a57bf7d6431f26f97b591a5958fbdceff465384b377094835"
    for p, sha in b1_check.FROZEN_ANALYSIS_SHA256.items():
        assert hashlib.sha256((REPO / p).read_bytes()).hexdigest() == sha, p


def test_paths_are_written_relative_to_the_repository(tmp_path):
    assert op.rel(REPO / "analysis" / "occam_projection.py") == "analysis/occam_projection.py"
    assert op.rel(tmp_path / "x.json") == f"{op.OUTSIDE}/x.json"
    assert op._plain_path("results/raw/loops") == "results/raw/loops"
    cmd = op.recorded_command(["run", "--out", str(tmp_path / "o"), f"--err={tmp_path / 'e.err'}", "--run-id", "r1",
                               "--raw-root", "results/raw/loops"])
    assert str(tmp_path) not in cmd and f"--out {op.OUTSIDE}/o" in cmd and f"--err={op.OUTSIDE}/e.err" in cmd
    assert "--raw-root results/raw/loops" in cmd and "--run-id r1" in cmd


def test_the_module_states_its_role_and_disclosure():
    doc = op.__doc__
    assert "exploratory" in doc and "written after G3" in doc and "B10-B12" in doc
    assert any("What this does not show" in x or "exploratory" in x for x in op.NOT_SHOWN)
    assert op.REFUSALS.keys() >= {"runlist-sha256", "copies", "output-exists", "evaluation", "occam-decide"}
