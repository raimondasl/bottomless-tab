"""R42's non-grid gate reading (analysis/m4_nongrid_gates.py) on synthetic loop logs (``tests/synthetic_logs.py``):
D2, K = 300 and GLM-5.3 F1 loops in the record format. It equals ``gates.evaluate.evaluate`` on a table the evaluator's
own loader builds from the same loops; grid loops, non-F1 arms, gated arms and control loops are refused; the PREREG
guard runs before any record is opened; the CLI prints fixed lines only and writes no absolute path. No real loop
record is read."""

from __future__ import annotations

import getpass
import hashlib
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from analysis import m4_nongrid_gates as ngg
from gates import common as gc
from gates import evaluate as gev
from gates import is_edit
from gates.evaluate import EvalSettings
from gates.scores import GateSettings

LUNA = {"label": "luna-flex", "kind": "llm", "provider": "openai", "model": "gpt-6-luna", "reasoning_effort": "medium",
        "max_tokens": 16000, "tier": "flex", "temperature": None}
GLM = {"label": "glm-low", "kind": "llm", "provider": "deepinfra", "model": "zai-org/GLM-5.3",
       "reasoning_effort": "low", "max_tokens": 16000, "tier": "default", "temperature": None}
BASE = {"namespace": "main", "K": 20, "max_attempts": 40, "shadow_R": 4, "prefix_rows": 2000, "max_usd": 1.0}
D2 = {"disclosure": "D2", "K": 100, "max_attempts": 150}
K300 = {"K": 300, "max_attempts": 450}
GLM100 = {"proposer": GLM, "K": 100, "max_attempts": 150}
ALT, THIRD = {"instances": ["test-alt"]}, {"instances": ["test-third"]}  # more synthetic instances (default test-binary)
# the three input runs R42 reads, as synthetic runs: (spec overrides, n, draw) per loop; syn-k300 and syn-glm span
# several instances, so the joint draw's instance stage resamples more than one instance
RUNS = {"syn-d2": [(D2, 2000, d) for d in (0, 1, 2)],
        "syn-k300": [(K300, 200, 0), ({**K300, **ALT}, 200, 1), ({**K300, **ALT}, 2000, 0)],
        "syn-glm": [(GLM100, 200, 0), ({**GLM100, **ALT}, 200, 0), ({**GLM100, **THIRD}, 2000, 1)]}
INSTANCES = {"syn-d2": 1, "syn-k300": 2, "syn-glm": 3}
# the evaluator's own loader takes the same loops when its scope names them (an exploratory scope)
LOADER_SCOPE = {"syn-d2": {"disclosures": ("D2",)}, "syn-k300": {"Ks": (300,)},
                "syn-glm": {"proposer_models": ("zai-org/GLM-5.3",)}}
WHY = {"syn-d2": "disclosure D2", "syn-k300": "K 300", "syn-glm": "proposer_model zai-org/GLM-5.3"}
B = 200  # replicates in the equality tests (the CLI test runs the default 2,000)
PREREG_REPO = Path(__file__).resolve().parents[1] / "PREREG.md"


def returned(model: str) -> str:
    return f"{model}-0731"


def build_run(root: Path, run_id: str, loops) -> Path:
    """A run of synthetic F1 loops under ``root`` (``synthetic_logs.write_run``); the raw root."""
    from synthetic_logs import EDIT, make_spec, simulate, write_run

    built = []
    for i, (over, n, draw) in enumerate(loops):
        kw = {**BASE, "draws": [draw], "n_val": [n], **({"shadow_R": 2} if n >= 2000 else {}), **over}
        spec = make_spec(kw.pop("proposer", LUNA), **kw)
        recs, arrays, info = simulate(EDIT, spec, np.random.default_rng(zlib.crc32(f"{run_id}/{i}".encode())))
        for r in recs:  # the model string a provider returned, as an LLM loop's records carry it (not the starter's)
            if r["a"] > 0 and spec["proposer"]["kind"] == "llm":
                r["model_returned"] = returned(spec["proposer"]["model"])
        built.append((spec, recs, arrays, info))
    write_run(root, run_id, built)
    return root / "raw"


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ngg-runs")
    for run_id, loops in RUNS.items():
        raw = build_run(root, run_id, loops)
    return raw


def frozen(tmp_path: Path, text: str = "# PREREG: Bottomless\n\nFrozen text.\n") -> tuple[Path, str]:
    p = tmp_path / "PREREG.md"
    p.write_text(text, encoding="utf-8", newline="\n")
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def small_run(tmp_path: Path, draws=(0, 1, 2), run_id: str = "syn-small") -> tuple[Path, list[Path]]:
    """A cheap D2 run (K = 20) whose loop folders the refusal tests rewrite."""
    raw = build_run(tmp_path, run_id, [({"disclosure": "D2"}, 200, d) for d in draws])
    return raw, sorted((raw / run_id / "loops").iterdir())


def respec(d: Path, **over) -> None:
    """Rewrite one loop's spec.json (records unchanged): a stand-in for a loop of another design."""
    p = d / "spec.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **over}), encoding="utf-8")


def canon(obj) -> str:
    return json.dumps(gev._clean(obj), sort_keys=True)


def records_of(d: Path) -> list[dict]:
    return [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


# the settings ---------------------------------------------------------------------------------------------------------
def test_the_settings_are_the_frozen_ones_but_b():
    assert ngg.frozen_settings() == EvalSettings() == EvalSettings(bootstrap=2000, seed_namespace="scm")
    assert ngg.frozen_settings(500) == EvalSettings(bootstrap=500)
    assert gev.bootstrap_seed(ngg.frozen_settings())["string"] == "20261016/bootstrap/scm/joint"
    for bad in (0, -1, True, 2.5, "2000"):
        with pytest.raises(ngg.NonGridRefused):
            ngg.frozen_settings(bad)
    assert ngg.grid_scope() == {"arms": ("F1",), "kinds": ("llm",), "disclosures": ("D1",), "Ks": (100,),
                                "models": ("gpt-6-luna",)}


# equality with the evaluator ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("run_id", list(RUNS))
def test_the_reading_equals_the_evaluator_on_a_table_built_the_same_way(runs, tmp_path, run_id):
    p, sha = frozen(tmp_path)
    summary, meta = ngg.reading("t", run_id, prereg_version=sha, raw_root=runs, bootstrap=B, prereg_path=p,
                                check_git=False)
    loops = list(gev.load_loops([run_id], runs, prereg_version=sha, prereg_path=p, check_git=False,
                                settings=EvalSettings(bootstrap=B, **LOADER_SCOPE[run_id])))
    tab = gev.build_table(loops, GateSettings(), ())
    want = gev.evaluate(tab, EvalSettings(bootstrap=B))
    assert canon({k: summary[k] for k in want}) == canon(want)
    assert set(summary) >= {"exploratory", "role", "input_run", "loops_used", "settings", "bootstrap_seed"}
    assert summary["exploratory"] is True and summary["label"] == "exploratory"
    assert summary["role"] == "exploratory gate reading on non-grid edits (PREREG.md:1159)"
    assert summary["input_run"] == run_id and summary["bootstrap_seed"] == "20261016/bootstrap/scm/joint"
    assert summary["settings"] == EvalSettings(bootstrap=B).to_json()
    assert summary["loops_used"] == [lp.ctx.loop_id for lp in loops] and summary["n_loops_used"] == len(RUNS[run_id])
    assert summary["outside_grid"] == {WHY[run_id]: len(RUNS[run_id])} and summary["loops_skipped"] == {}
    assert summary["max_loops_per_cell_and_n"] == 1
    # the joint draw's instance stage: the pooled stratum spans the run's instances
    assert len({e["instance_id"] for e in meta["inputs"]["loops"]}) == INSTANCES[run_id]
    assert summary["strata"]["pooled"]["n_instances"] == INSTANCES[run_id]
    # the edit set: every accepted edit of the F1 loops (gates.is_edit), each with its loop's pooled count
    d = runs / run_id / "loops"
    edits = sum(is_edit(r, "F1") for x in d.iterdir() for r in records_of(x))
    assert summary["strata"]["pooled"]["n_edits"] == edits > 0
    assert summary["strata"]["pooled"]["gates"]["effect_size_k1"]["n_edits"] == edits
    assert set(summary["score_only_gates"]) == set(summary["gates"]) >= {
        "effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar"}
    pair = summary["strata"]["pooled"]["pairs"]["occam_B32&fresh_seed"]
    assert pair["n_edits"] == 0 and pair["missing"] == ["occam_B32", "fresh_seed"]
    ns = sorted({n for _, n, _ in RUNS[run_id]})
    assert list(summary["strata"]) == [f"n={n}" for n in ns] + ["pooled"]
    assert meta["exploratory"] is True and meta["prereg_sha256"] == sha and meta["input_run"] == run_id


def test_the_k300_loops_keep_their_own_k(runs, tmp_path):
    """The gates see each loop's own K (here 300), as loop_input reads it from spec.json."""
    p, sha = frozen(tmp_path)
    gev.require_frozen_prereg(sha, p, check_git=False)  # as reading() calls it before read_loops
    report = ngg.new_report()
    got = list(ngg.read_loops("syn-k300", runs, ngg.frozen_settings(B), GateSettings(), report))
    assert {lp.ctx.K for lp in got} == {300} and {e["K"] for e in report["used"]} == {300}
    assert {e["max_attempts"] for e in report["used"]} == {450} and report["outside_grid"] == {"K 300": 3}


# refusals -------------------------------------------------------------------------------------------------------------
def test_grid_loops_are_refused(tmp_path):
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    respec(dirs[1], proposer=LUNA, K=100, disclosure="D1", arm="F1")
    with pytest.raises(ngg.NonGridRefused, match="luna F1 grid"):
        ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, prereg_path=p, check_git=False)
    out = tmp_path / "out"
    with pytest.raises(ngg.NonGridRefused):
        ngg.run("t", "syn-small", prereg_version=sha, out=out, raw_root=raw, prereg_path=p, check_git=False)
    assert not out.exists()


@pytest.mark.parametrize("arm", ["F0", "F3", "F1-fresh-seed", "F1-train-cv"])
def test_non_f1_and_gated_arms_are_refused(tmp_path, arm):
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    respec(dirs[2], arm=arm)
    word = "gated arm" if arm.startswith("F1-") else "F1-only"
    with pytest.raises(ngg.NonGridRefused, match=word):
        ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, prereg_path=p, check_git=False)


def test_a_bad_arm_is_refused_even_in_a_loop_not_done(tmp_path):
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    respec(dirs[0], arm="F3")
    (dirs[0] / "loop.json").unlink()
    with pytest.raises(ngg.NonGridRefused, match="F1-only"):
        ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, prereg_path=p, check_git=False)


@pytest.mark.parametrize("proposer", [{"label": "c5", "kind": "c5", "params": {"mix": "default"}},
                                      {"label": "c2", "kind": "c2"}, {"label": "c3t", "kind": "c3-tpe"},
                                      {"label": "fake", "kind": "scripted", "params": {"script": "e2e"}}])
def test_control_loops_are_refused(tmp_path, proposer):
    """The controls are F1-arm loops with host proposers (harness/configs/m2-controls.json): refused by kind."""
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    respec(dirs[1], proposer=proposer)
    with pytest.raises(ngg.NonGridRefused, match="control edits are out of scope"):
        ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, prereg_path=p, check_git=False)


def test_a_real_data_loop_is_refused_under_the_scm_seed(tmp_path):
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    respec(dirs[0], namespace="real")
    with pytest.raises(gev.EvalRefused, match="seed namespace"):
        ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, prereg_path=p, check_git=False)


def test_a_missing_run_and_two_input_runs_are_refused(tmp_path, capsys):
    p, sha = frozen(tmp_path)
    with pytest.raises(ngg.NonGridRefused, match="no raw loop records"):
        ngg.reading("t", "absent", prereg_version=sha, raw_root=tmp_path / "raw", prereg_path=p, check_git=False)
    base = ["--run-id", "t", "--prereg-version", "0" * 64, "--raw-root", str(tmp_path / "raw"),
            "--out", str(tmp_path / "o")]
    assert ngg.main(base + ["--input-run", "a", "--input-run", "b"]) == 2
    assert ngg.main(base) == 2
    assert ngg.main(base + ["--input-run", "absent"]) == 2  # the repository's PREREG is not "0" * 64
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit):
        ngg.main(["--run-id", "t", "--input-run", "a", "--out", str(tmp_path / "o")])  # no --prereg-version
    err = capsys.readouterr().err
    assert err.count("refused: ") == 3


def test_not_done_loops_are_skipped_and_counted(tmp_path):
    raw, dirs = small_run(tmp_path)
    p, sha = frozen(tmp_path)
    info = json.loads((dirs[0] / "loop.json").read_text(encoding="utf-8"))
    (dirs[0] / "loop.json").write_text(json.dumps({**info, "done": False}), encoding="utf-8")
    (dirs[1] / "loop.json").unlink()
    summary, meta = ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, bootstrap=B, prereg_path=p,
                                check_git=False)
    assert summary["loops_used"] == [dirs[2].name] and summary["loops_skipped"] == {"not done": 2}
    assert [e["loop"] for e in meta["inputs"]["skipped_loops"]] == [dirs[0].name, dirs[1].name]
    assert sorted(meta["inputs"]["skipped_loops"][0]["files"]) == ["loop.json", "proposals.jsonl", "spec.json"]
    assert sorted(meta["inputs"]["skipped_loops"][1]["files"]) == ["proposals.jsonl", "spec.json"]


# the PREREG guard -----------------------------------------------------------------------------------------------------
def test_the_prereg_guard_runs_before_any_record_is_opened(tmp_path, monkeypatch):
    raw, _ = small_run(tmp_path)
    (tmp_path / "d").mkdir()
    draft, dsha = frozen(tmp_path / "d", "# PREREG: Bottomless (DRAFT)\n\n**DRAFT. Not frozen, not approved.**\n")
    p, sha = frozen(tmp_path)
    opened = []

    def spy(mod, name):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, _r=real, _n=name, **k: (opened.append(_n), _r(*a, **k))[1])

    for mod, name in ((gc, "iter_loops"), (gc, "_read_json"), (gc.records, "read_jsonl"), (gc.records, "read_json"),
                      (gev, "loop_input"), (gev, "_arrays"), (gev, "build_table"), (ngg, "read_loops"),
                      (ngg, "sha_file")):
        spy(mod, name)
    for version, path in ((None, p), (dsha, draft), ("0" * 64, p), (sha[:8], p)):
        with pytest.raises(gev.PreregRefused):
            ngg.reading("t", "syn-small", prereg_version=version, raw_root=raw, prereg_path=path, check_git=False)
        with pytest.raises(gev.PreregRefused):
            ngg.run("t", "syn-small", prereg_version=version, out=tmp_path / "o", raw_root=raw, prereg_path=path,
                    check_git=False)
    assert ngg.main(["--run-id", "t", "--input-run", "syn-small", "--prereg-version", "0" * 64, "--raw-root",
                     str(raw), "--out", str(tmp_path / "o")]) == 2
    assert opened == [] and not (tmp_path / "o").exists()
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "summary.json").write_text("{}", encoding="utf-8")  # an existing summary: refused first
    with pytest.raises(ngg.NonGridRefused, match="already holds a summary"):
        ngg.run("t", "syn-small", prereg_version=sha, out=tmp_path / "o", raw_root=raw, prereg_path=p,
                check_git=False)
    assert opened == []
    ngg.reading("t", "syn-small", prereg_version=sha, raw_root=raw, bootstrap=10, prereg_path=p, check_git=False)
    assert opened[:2] == ["read_loops", "build_table"] and "iter_loops" in opened  # the spies do see a real read


def test_the_hashed_arrays_are_the_ones_loop_input_reads(runs, tmp_path, monkeypatch):
    p, sha = frozen(tmp_path)
    seen: dict[str, set] = {}
    real = gev._arrays

    def spy(loop_dir, rec):
        seen.setdefault(Path(loop_dir).name, set()).add(str(rec["arrays_path"]))
        return real(loop_dir, rec)

    monkeypatch.setattr(gev, "_arrays", spy)
    _, meta = ngg.reading("t", "syn-glm", prereg_version=sha, raw_root=runs, bootstrap=10, prereg_path=p,
                          check_git=False)
    for e in meta["inputs"]["loops"]:
        files = e["files"]
        arrays = {k for k in files if k.endswith("arrays.npz")}
        assert arrays == seen[e["loop"]] and "attempts/a0000/arrays.npz" in arrays
        assert {"spec.json", "loop.json", "proposals.jsonl"} <= set(files)
        d = runs / e["dir"]
        assert all(files[k] == hashlib.sha256((d / k).read_bytes()).hexdigest() for k in files)
        assert e["model_requested"] == "zai-org/GLM-5.3" and e["reasoning_effort"] == "low"
        assert e["models_returned"] == [returned("zai-org/GLM-5.3")] == sorted(
            {r["model_returned"] for r in records_of(d) if r.get("model_returned")})
        assert e["arm"] == "F1" and e["K"] == 100 and e["outside_grid"] == WHY["syn-glm"]
        assert e["dir"] == f"syn-glm/loops/{e['loop']}" and e["path"] == f"{ngg.OUTSIDE}/{e['loop']}"
    assert meta["raw_root_default"] is False


# the CLI --------------------------------------------------------------------------------------------------------------
LINE_RES = (re.compile(r"loops used: \d+; loops skipped \(not done\): \d+"),
            re.compile(r"wrote .+/(summary\.json|summary\.md|meta\.json)"),
            re.compile(r"(summary\.json|summary\.md|meta\.json) sha256: [0-9a-f]{64}"))


def test_the_cli_writes_three_files_prints_fixed_lines_and_no_absolute_path(runs, tmp_path, capsys):
    """The default B (2,000) under the repository's own committed PREREG.md (the guard with its git check)."""
    from analysis import g3_screen as scr

    sha = hashlib.sha256(PREREG_REPO.read_bytes()).hexdigest()
    out = tmp_path / "out"
    assert ngg.main(["--run-id", "m4-nongrid-gates-test", "--input-run", "syn-d2", "--prereg-version", sha,
                     "--raw-root", str(runs), "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7 and all(any(r.fullmatch(x) for r in LINE_RES) for x in lines), lines
    files = {n: out / n for n in ("summary.json", "summary.md", "meta.json")}
    for n, f in files.items():
        assert f"{n} sha256: {hashlib.sha256(f.read_bytes()).hexdigest()}" in lines
    summary = json.loads(files["summary.json"].read_text(encoding="utf-8"))
    meta = json.loads(files["meta.json"].read_text(encoding="utf-8"))
    assert summary["exploratory"] is True and summary["settings"]["bootstrap"] == 2000
    assert summary["bootstrap"]["B"] == 2000 and summary["bootstrap_seed"] == "20261016/bootstrap/scm/joint"
    assert summary["strata"]["pooled"]["gates"]["effect_size_k1"]["auc_ci"]["lo"] is not None
    md = files["summary.md"].read_text(encoding="utf-8")
    assert md.startswith("# Non-grid gate reading `m4-nongrid-gates-test` (exploratory)")
    assert "**Exploratory.**" in md and "## What this does not show" in md and "| effect_size_k1 |" in md
    assert meta["prereg_sha256"] == sha and meta["prereg_path"] == "PREREG.md" and meta["exit_reason"] == "done"
    assert meta["outputs_sha256"]["summary.json"] == hashlib.sha256(files["summary.json"].read_bytes()).hexdigest()
    assert set(meta["git"]) >= {"commit", "dirty_tracked"} and set(meta["packages"]) >= {"python", "numpy", "scipy"}
    assert meta["raw_root"] == f"{ngg.OUTSIDE}/raw" and meta["code_sha256"]["analysis/m4_nongrid_gates.py"]
    assert meta["command"].startswith("uv run python -m analysis.m4_nongrid_gates --run-id m4-nongrid-gates-test")
    assert meta["tokens"] == 0 and meta["cost_usd"] == 0.0 and meta["cpu_seconds"] >= 0
    # the privacy screen's kinds on every file: no absolute path, no user name, no e-mail address
    names = {x.lower() for x in (getpass.getuser(), Path.home().name) if len(x) >= 3}
    for f in files.values():
        pieces = scr.file_pieces(f)
        assert not any(paths and any(r.search(t) for r in scr.PATH_RES) for t, paths in pieces), f.name
        assert not any(scr.EMAIL.search(t) for t, _ in pieces), f.name
        assert not any(scr._mixed(m.group(0)) for t, _ in pieces for m in scr.LONG_RUN.finditer(t)), f.name
        text = f.read_text(encoding="utf-8").lower()
        assert not any(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", text) for n in names), f.name
        assert str(tmp_path).lower() not in text and str(Path.home()).lower() not in text
    with pytest.raises(ngg.NonGridRefused, match="already holds a summary"):  # never overwritten
        ngg.run("again", "syn-d2", prereg_version=sha, out=out, raw_root=runs)


def test_a_path_outside_the_repository_is_never_written_in_full(tmp_path):
    assert ngg.rel(ngg.REPO_ROOT / "results" / "raw" / "loops") == "results/raw/loops"
    assert ngg.rel(ngg.REPO_ROOT / "results" / ".." / "PREREG.md") == "PREREG.md"
    assert ngg.rel(tmp_path / "raw") == f"{ngg.OUTSIDE}/raw"
    assert ngg.rel(ngg.REPO_ROOT / ".." / "elsewhere") == f"{ngg.OUTSIDE}/elsewhere"
    assert ngg.rel(None) is None


def test_a_raw_root_under_a_junction_keeps_its_place_in_the_checkout(tmp_path, monkeypatch):
    """results/raw as a junction to another disk: the path as given is compared before the resolved one, so the
    raw root, each loop's path and the recorded command still name the checkout's folder."""
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: tmp_path / "elsewhere" / self.name)
    assert ngg.rel(ngg.REPO_ROOT / "results" / "raw" / "loops" / "r" / "loops" / "l1") == "results/raw/loops/r/loops/l1"
    a = ngg.parser().parse_args(["--run-id", "t", "--input-run", "r", "--prereg-version", "0" * 64,
                                 "--out", str(ngg.REPO_ROOT / "results" / "m4-nongrid-gates" / "t" / "r")])
    assert a.raw_root == ngg.RAW_ROOT
    assert ngg.command_line(a) == ("uv run python -m analysis.m4_nongrid_gates --run-id t --input-run r "
                                   f"--prereg-version {'0' * 64} --raw-root results/raw/loops --bootstrap 2000 "
                                   "--out results/m4-nongrid-gates/t/r")


def test_a_refusal_prints_no_absolute_path(tmp_path, capsys):
    """The library's refusals name absolute folders (gates.common.iter_loops: "... under <base>"); stderr gets them
    as rel writes them, and any other absolute path as <path> (the privacy screen's path kinds find none)."""
    from analysis import g3_screen as scr

    sha = hashlib.sha256(PREREG_REPO.read_bytes()).hexdigest()
    raw = tmp_path / "raw"
    assert ngg.main(["--run-id", "t", "--input-run", "absent", "--prereg-version", sha, "--raw-root", str(raw),
                     "--out", str(tmp_path / "o")]) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.startswith(f"refused: no raw loop records for run 'absent' under {ngg.OUTSIDE}/raw")
    assert str(tmp_path) not in cap.err and tmp_path.as_posix() not in cap.err
    assert not any(r.search(cap.err) for r in scr.PATH_RES)
    inside = ngg.REPO_ROOT / "results" / "raw" / "loops" / "r" / "loops" / "l1"
    got = ngg.scrub(f"{inside}: the records describe loop l2", ngg.RAW_ROOT)
    assert got.startswith("results/raw/loops") and got.endswith(": the records describe loop l2")
    assert str(ngg.REPO_ROOT) not in got
    for msg in (r"C:\elsewhere\x y", "D:/data/x", r"\\server\share\x", "/home/someone/x", "/Users/someone/x"):
        got = ngg.scrub(f"under {msg} here")
        assert got.startswith("under <path>") and not any(r.search(got) for r in scr.PATH_RES), got
    assert ngg.scrub("loop l1 of run m2-d2: arm F3", tmp_path) == "loop l1 of run m2-d2: arm F3"
