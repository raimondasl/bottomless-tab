"""analysis/b1_real.py, G3's real side of B1 and of the confirmatory real evaluation (docs/g3-runbook.md section 3, gap
2; steps A4-A8): every command prints only its fixed lines, sends every failure's text to its --err file, refuses
(exit 2) before anything is computed, and reads only the fields it names; the wrapper starts the evaluator only in A7's
form at pre-eval's commit; and nothing prints a count or a value.

On synthetic fixtures under tmp_path only: temporary git repositories, hand-written real gate run folders, a synthetic
real grid (the committed real config cut to one dataset) with hand-written loop folders, and generated edits through
the evaluator's library (test_post_freeze's helpers). No record of a real run is read. The committed files read are
code, configs, PREREG.md, docs and the freeze record's settings.json (through ``post_freeze.frozen_command``), whose
pass or fail alone is used. Each test runs from ``REPO``'s root folder (``_from_repo``; a test that patches ``REPO``
changes to the patched folder)."""
from __future__ import annotations

import functools
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import b1_check as b1c
from analysis import b1_real as br
from analysis import inference as inf
from analysis import post_freeze as pf
from gates import common
from test_post_freeze import _designed_from_table, _external_rows

REPO = Path(__file__).resolve().parents[1]
AMENDED = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
FROZEN = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
PLANTED_COUNT = 98765  # planted in synthetic files: must never reach stdout or stderr
PLANTED_LOOP = "pool-999-leak-d7"
PLANTED_TIME = "2026-11-01T12:34:56.789012+00:00"
REAL_CONFIG = REPO / "harness" / "configs" / "m3-real-greedy.json"
B_TEST = 400  # the generated evaluation's "primary" count of replicates (inference.PRIMARY_BOOTSTRAP is set to it)


@pytest.fixture(autouse=True)
def _from_repo(monkeypatch):
    monkeypatch.chdir(br.REPO)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def never(*a, **k):
    raise AssertionError("it ran")


def _git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.decode().strip()


@pytest.fixture
def git_repo(tmp_path):
    """A temporary repository that ignores ign/ and results/raw/, with an empty ign/."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / ".gitignore").write_text("ign/\nresults/raw/\n", encoding="utf-8")
    (repo / "ign").mkdir()
    return repo


def _leaks(text: str, *extra: str) -> list[str]:
    """The planted values found in ``text``; a commit or file digest may hold the planted digits by chance, so the
    built-in values are looked for with digests removed, and ``extra`` (some are digests) in the text as it is."""
    bare = re.sub(r"\b[0-9a-f]{40,64}\b", "", text)
    return [s for s in (str(PLANTED_COUNT), PLANTED_LOOP, PLANTED_TIME) if s in bare] + [s for s in extra if s in text]


def _frozen_inputs(repo: Path) -> None:
    """A synthetic file where harness.gitstate looks for its frozen run input, so ``git_state`` finds it tracked."""
    from harness.gitstate import FROZEN_INPUTS

    for rel in FROZEN_INPUTS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"synthetic\n")


# the constants --------------------------------------------------------------------------------------------------------
def test_the_constants_are_amendment_33s_and_the_prereg_chains():
    """Each pinned sha256 is the one PREREG.md records (``:1155``, ``:1665-1667``) and this checkout's file's; each
    runner's code_sha256 is ``gates.common.code_hash`` of its files; the amended PREREG is the chain's last version."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    prereg = (REPO / "PREREG.md").read_bytes()
    text = prereg.decode("utf-8")
    assert br.AMENDED_PREREG_SHA256 == AMENDED == pf.PREREG_CHAIN[-1]["sha256"] == sha(prereg)
    assert br.PREREG_FILE_SHA256 == {"PREREG.md": AMENDED}
    assert f"at the merge: `{br.GATES_TREE}`" in text
    tree = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD:gates"], capture_output=True, text=True)
    assert tree.returncode == 0 and tree.stdout.strip() == br.GATES_TREE
    assert sorted(br.GATES_SHA256) == sorted(f"gates/{p.name}" for p in (REPO / "gates").glob("*.py"))
    for rel, want in br.GATES_SHA256.items():
        assert f"`{rel}` `{want}`" in text, rel
        assert sha((REPO / rel).read_bytes()) == want, rel
    for name, (files, want) in br.RUNNER_CODE.items():
        assert f"`{name}`" in text and f"`{want}`" in text, name
        assert br.runner_code_sha256(REPO, files) == want == common.code_hash(*files), name
    assert br.FROZEN_ANALYSIS_SHA256 == b1c.FROZEN_ANALYSIS_SHA256
    for rel, want in br.FROZEN_ANALYSIS_SHA256.items():
        assert f"`{rel}` `{want}`" in text, rel
    assert set(br.PINNED) == {"gates", "analysis/b1_real.py", "analysis/b1_check.py", "analysis/post_freeze.py",
                              *br.FROZEN_ANALYSIS_SHA256, "PREREG.md"}


def test_the_gate_names_and_the_gates_each_check_covers():
    from gates import evaluate as gev
    from gates import judge, occam, replay
    from harness.runner import RUN_ID_RE

    assert br.GATES == (judge.GATE, occam.GATE, *replay.GATES)
    assert set(br.SAMPLED) == {occam.GATE, *replay.GATES} and set(br.REAL_GATE_RUNS) == set(br.GATES)
    assert br.input_gates(False) == tuple(pf.EXTERNAL) and br.input_gates(True) == (pf.JUDGE,)
    assert set(br.export_gates(False)) == set(pf.RANKED) and br.export_gates(True) == tuple(pf.TAU_GATES)
    # Occam on real data runs B = 0 and 32 (gates.common.REAL_SETTINGS): fresh-agent recovery and occam_B32
    assert common.REAL_SETTINGS["occam"]["main_B"] == (0, 32)
    assert {occam.result_gate(0), occam.result_gate(32)} == {"fresh_agent_recovery", "occam_B32"} <= set(pf.SAMPLED)
    s = br.real_settings()
    assert s.seed_namespace == "real" and s == gev.EvalSettings(seed_namespace="real")
    assert br.real_sample_seed() == common.REAL_LOOP_SAMPLE_SEED == "bottomless-gates-loop-sample-real-v1"
    assert br.SAFE_ID.pattern == RUN_ID_RE.pattern


def _independent_real_list(cfg: dict) -> bytes:
    """A second implementation of the all-done list of a real config, from its JSON alone: loop ids as
    ``harness.config.LoopSpec.loop_id`` writes them, and the loop sample by ``gates.common.loop_sample``'s documented
    rule under the real seed string (per (dataset, n), the draws ranked by sha256(seed | dataset | n | draw), the
    first half taken)."""
    seed = "bottomless-gates-loop-sample-real-v1"
    rank = lambda *parts: sha("|".join([seed, *map(str, parts)]).encode("utf-8"))  # noqa: E731
    rows = []
    for g in cfg["groups"]:
        ns = g.get("namespace", cfg["namespace"])
        for inst in g["instances"]:
            for n in g["n_val"]:
                ranked = sorted(g["draws"], key=lambda d: rank(inst, n, d))
                chosen = set(ranked[:len(ranked) // 2 + (len(ranked) % 2 and int(rank("cell", inst, n)[-1], 16) % 2)])
                rows += [{"loop_id": f"{ns}-{inst}-d{d}-n{n}-{arm}-{cfg['disclosure']}-K{cfg['K']}-"
                                     f"{cfg['proposer']['label']}", "run_id": "m3-real-greedy", "instance_id": inst,
                          "namespace": ns, "draw": d, "n": n, "in_sample": d in chosen, "state": "done"}
                         for d in g["draws"] for arm in g.get("arms", cfg["arms"])]
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in sorted(rows, key=lambda r: r["loop_id"])).encode("utf-8")


def test_the_committed_real_grid_rebuilds_to_120_loops_with_its_own_loop_sample():
    rows = b1c.rebuilt_states([REAL_CONFIG], "m3-real-greedy", settings=br.real_settings(),
                              sample_seed=br.real_sample_seed())
    assert len(rows) == br.REAL_GRID_LOOPS == 120 and len({r["loop_id"] for r in rows}) == 120
    assert br.LOOP_STATES_HEAD == f"all {br.REAL_GRID_LOOPS} done in {br.INPUT_RUNS[0]}"
    assert all(r["namespace"] == "real" and r["state"] == "done" and r["run_id"] == "m3-real-greedy" for r in rows)
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["instance_id"], r["n"]), []).append((r["draw"], r["in_sample"]))
    assert len(cells) == 12 and all(sorted(d for d, _ in c) == list(range(10)) for c in cells.values())
    assert all(sum(s for _, s in c) == 5 for c in cells.values())  # 5 of the 10 draws in each (dataset, n)
    assert b1c.state_lines(rows) == _independent_real_list(json.loads(REAL_CONFIG.read_text(encoding="utf-8")))
    scm = b1c.rebuilt_states([REAL_CONFIG], "m3-real-greedy", settings=br.real_settings())  # M2's seed string
    assert [r["in_sample"] for r in scm] != [r["in_sample"] for r in rows]


# a synthetic real grid with hand-written loop folders -------------------------------------------------------------------
@pytest.fixture
def real_grid(tmp_path):
    """The committed real config cut to one dataset (higgs, fully scored) at both n, its 10 draws each: 20 loops, all
    started and done in m3-real-greedy, each with hand-written records: index 0, an accepted edit with its label
    resolved (a = 1), a rejected proposal (a = 2) and an accepted edit whose label is not resolved (a = 3)."""
    from harness import config

    d = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    d.pop("comment")
    d["groups"] = [g for g in d["groups"] if g["instances"] == ["higgs"]]
    cfg = tmp_path / "design" / "real-grid.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(d), encoding="utf-8")
    raw = tmp_path / "raw"
    specs = list(config.load_config(cfg).loops)
    recs = [{"a": 0, "status": "valid", "accepted": True, "planted": PLANTED_COUNT},
            {"a": 1, "status": "valid", "accepted": True, "label_status": "resolved", "label": 1, "dT_ll": 0.0123},
            {"a": 2, "status": "valid", "accepted": False, "label_status": "resolved", "label": 0, "dT_ll": -0.01},
            {"a": 3, "status": "valid", "accepted": True, "label_status": "pending", "label": None, "dT_ll": None}]
    for spec in specs:
        ld = raw / "m3-real-greedy" / "loops" / spec.loop_id
        ld.mkdir(parents=True)
        (ld / "spec.json").write_text(json.dumps(spec.to_json()), encoding="utf-8")
        (ld / "loop.json").write_text(json.dumps({"done": True, "planted": PLANTED_COUNT}), encoding="utf-8")
        (ld / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    sampled = set(common.loop_sample(specs, common.REAL_LOOP_SAMPLE_SEED))
    assert len(specs) == 20 and len(sampled) == 10
    return SimpleNamespace(config=cfg, raw=raw, loops=sorted(s.loop_id for s in specs), sampled=sampled)


def _row(gate: str, loop_id: str, a: int) -> dict:
    return {"gate": gate, "loop_id": loop_id, "a": a, "score": 0.5, "accept": True, "extra_fits": 0.0,
            "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": None}


RUN_GATES = {"m3-real-judge": ("llm_judge",), "m3-real-occam": ("fresh_agent_recovery", "occam_B32"),
             "m3-real-fresh-seed": ("fresh_seed",), "m3-real-train-cv": ("train_cv",)}


def _results(tmp: Path, grid, *, drop=(), extra=(), double=()) -> dict[str, Path]:
    """One results.jsonl per real gate run, in a folder named for it: the judge on every resolved edit (a = 1 of every
    loop), the sampled gates on the sampled loops' (Occam's run holds its B = 0 and B = 32 rows); minus ``drop``, plus
    the rows of ``extra`` (each in its gate's file), with the rows of ``double`` twice."""
    files = {}
    for run, gates in RUN_GATES.items():
        rows = [_row(g, lid, 1) for g in gates for lid in (grid.loops if g == "llm_judge" else sorted(grid.sampled))
                if (g, lid, 1) not in drop]
        rows += [r for r in extra if r["gate"] in gates]
        rows += [r for r in rows if (r["gate"], r["loop_id"], r["a"]) in double]
        p = tmp / run / "results.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        files[run] = p
    return files


def test_the_designed_sets_on_the_real_path_are_every_resolved_edit_and_the_real_loop_sample(real_grid):
    designed = br.real_designed(real_grid.raw, real_grid.config)
    pooled = designed["strata"]["pooled"]
    assert set(designed["strata"]) == {"n=200", "n=2000", "pooled"} and designed["run_ids"] == ["m3-real-greedy"]
    assert pooled["all"] == sorted((lid, 1) for lid in real_grid.loops)
    assert pooled["sample"] == sorted((lid, 1) for lid in real_grid.sampled)  # under the real seed string
    assert designed["loop_sample_seed"] == common.REAL_LOOP_SAMPLE_SEED
    assert sorted(designed["edit_keys"]) == sorted((lid, a) for lid in real_grid.loops for a in (1, 3))


# b1 -------------------------------------------------------------------------------------------------------------------
def _b1(git_repo, grid, files, capsys, *, judge_only=False, name="b1.err"):
    err = git_repo / "ign" / name
    argv = ["b1", *[x for f in files for x in ("--result", str(f))], "--raw-root", str(grid.raw), "--design-config",
            str(grid.config), "--err", str(err), *(["--judge-only"] if judge_only else [])]
    rc = br.main(argv)
    return rc, capsys.readouterr(), err


def test_b1_passes_on_complete_sets_and_on_the_judge_alone_under_the_fallback(git_repo, real_grid, tmp_path, capsys):
    files = _results(tmp_path / "in", real_grid)
    rc, out, err = _b1(git_repo, real_grid, files.values(), capsys)
    assert (rc, out.out, out.err) == (0, "B1: pass\n", "") and not err.exists()
    rc, out, err = _b1(git_repo, real_grid, [files["m3-real-judge"]], capsys, judge_only=True)
    assert (rc, out.out, out.err) == (0, "B1: pass\n", "") and not err.exists()


OTHER = "real-higgs-d0-n200-F1-D1-K100-another"  # a loop id no grid loop has


@pytest.mark.parametrize("case, judge_only, want", [
    ("a missing judge row", False, "llm_judge"),
    ("a missing judge row", True, "llm_judge"),
    ("a sampled gate on a wrong set", False, "carried outside its designed set"),
    ("a missing Occam B = 32 row", False, "occam_B32"),
    ("an unmatched row", False, "match no edit"),
    ("an unmatched row", True, "match no edit"),
    ("a repeated row", False, "repeated"),
    ("the judge alone without the fallback", False, "fresh_seed"),
    ("another gate's results under the fallback", True, "does not cover"),
])
def test_b1_fails_on_each_kind_of_mismatch(git_repo, real_grid, tmp_path, capsys, case, judge_only, want):
    sampled, unsampled = sorted(real_grid.sampled), sorted(set(real_grid.loops) - real_grid.sampled)
    kw = {"a missing judge row": {"drop": {("llm_judge", real_grid.loops[0], 1)}},
          "a sampled gate on a wrong set": {"extra": [_row("fresh_seed", unsampled[0], 1)]},
          "a missing Occam B = 32 row": {"drop": {("occam_B32", sampled[0], 1)}},
          "an unmatched row": {"extra": [_row("llm_judge", OTHER, 1)]},
          "a repeated row": {"double": {("train_cv", sampled[1], 1)}}}.get(case, {})
    files = _results(tmp_path / "in", real_grid, **kw)
    passed = ([files["m3-real-judge"]] if case == "the judge alone without the fallback" or (
        judge_only and case != "another gate's results under the fallback") else list(files.values()))
    if case == "another gate's results under the fallback":
        passed = [files["m3-real-judge"], files["m3-real-occam"]]
    rc, out, err = _b1(git_repo, real_grid, passed, capsys, judge_only=judge_only)
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    text = err.read_text(encoding="utf-8")
    assert text.startswith("Incomplete: B1") and want in text
    assert not _leaks(out.out, *real_grid.loops)


def test_b1_passes_the_real_settings_sample_seed_and_gates(monkeypatch, git_repo, tmp_path, capsys):
    seen = {}

    def designed(raw_root, run_ids, design_configs, **kw):
        seen["designed"] = (raw_root, run_ids, design_configs, kw)
        return {"edit_keys": [], "strata": {}}

    monkeypatch.setattr(pf, "designed_edit_sets", designed)
    monkeypatch.setattr(pf, "result_keys", lambda paths: [("llm_judge", "loop-a", 3)])
    monkeypatch.setattr(pf, "check_inputs_complete", lambda d, k, gates: seen.setdefault("gates", []).append(gates))
    cfg, raw = tmp_path / "c.json", tmp_path / "raw"
    for judge_only in (False, True):
        rc = br.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--raw-root", str(raw), "--design-config", str(cfg),
                      "--err", str(git_repo / "ign" / f"b1-{judge_only}.err"), *(["--judge-only"] * judge_only)])
        assert rc == 0 and capsys.readouterr() == ("B1: pass\n", "")
    raw_root, run_ids, configs, kw = seen["designed"]
    assert raw_root == raw and run_ids == ["m3-real-greedy"] and configs == [cfg]
    assert kw == {"settings": br.real_settings(), "sample_seed": common.REAL_LOOP_SAMPLE_SEED}
    assert seen["gates"] == [tuple(pf.EXTERNAL), (pf.JUDGE,)]


def test_b1_fails_on_an_scm_grid_which_refuses_the_real_seed(git_repo, real_grid, tmp_path, capsys):
    files = _results(tmp_path / "in", real_grid)
    scm = SimpleNamespace(raw=real_grid.raw, config=REPO / "harness" / "configs" / "m2-f1-grid.json")
    rc, out, err = _b1(git_repo, scm, files.values(), capsys)
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    assert "an SCM grid does not take it" in err.read_text(encoding="utf-8")


def test_b1_refuses_an_err_outside_an_ignored_folder_or_one_of_its_inputs(real_grid, tmp_path, capsys, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    monkeypatch.setattr(br, "check", never)
    files = _results(tmp_path / "in", real_grid)
    for err, why in ((tmp_path / "sub" / "b1.err", "gitignored"), (real_grid.config, "input files")):
        rc = br.main(["b1", "--result", str(files["m3-real-judge"]), "--raw-root", str(real_grid.raw),
                      "--design-config", str(real_grid.config), "--err", str(err)])
        out = capsys.readouterr()
        assert rc == 2 and out.out == "" and why in out.err and out.err.count("\n") == 1 and str(tmp_path) not in out.err
    assert not (tmp_path / "sub").exists()


# step1 ----------------------------------------------------------------------------------------------------------------
# the committed real settings files' settings_hash (gates.common.settings_hash of each gate's settings_from_json),
# pinned here so that a change to a committed settings file, or to how the gates hash settings, shows
SETTINGS = {"judge": "38d3b603dabd704c8ade749c8186528d5741e5e32886554a4a11324153121558",
            "occam": "da3c7c94e0b6b70c5e4e1bc8b949b9001bd531c549cdf5155c63dc606cdda812",
            "fresh-seed": "8818423bddb816677fe5c78068da781249f18976713b3577b47afb975adeb1b5",
            "train-cv": "c1591b6e21e169e4680264f0a1d50e41d068c6c94a5222aa00f61ed8e91af16b"}
STEP1_NAMES = ("nothing pending", "amended PREREG in decisions", "committed settings in decisions", "gate name", "run id",
               "no sampled loop not done or not started", "source runs exactly m3-real-greedy",
               "amended PREREG in every session", "committed settings in every session",
               "amendment 33's code in every session")


def test_the_committed_settings_hash_is_the_gates_own_on_the_committed_files():
    """step1's value is what each gate records (``common.settings_hash`` of its ``settings_from_json``), computed from
    the committed file, never taken from the command line."""
    from gates import judge, occam, replay

    for g in br.GATES:
        obj = json.loads((REPO / br.REAL_SETTINGS_FILE.format(gate=g)).read_text(encoding="utf-8"))
        s = {"judge": judge.settings_from_json, "occam": occam.settings_from_json}.get(
            g, lambda o, g=g: replay.settings_from_json(g, o))(obj)
        assert br.committed_settings_sha256(g) == common.settings_hash(s) == SETTINGS[g], g
        assert s == common.real_defaults(s, g)  # each file holds its gate's REAL_SETTINGS (as the gates refuse otherwise)
    assert set(br.RUNNER_OF) == set(br.GATES) and set(br.RUNNER_OF.values()) == set(br.RUNNER_CODE)


def _gate_run(root: Path, gate: str, *, pending=0, prereg=AMENDED, settings=None, not_done=(), not_started=(),
              source_runs=("m3-real-greedy",), sessions=(None,), decisions_gate=None, code=None) -> Path:
    """A decided real gate run as the gates write it: meta.json through ``common.GateRun`` (one session per entry of
    ``sessions``, each the settings sha256 it records, None: ``settings``; each recording ``code``, by default its
    runner's amendment-33 code_sha256) and decisions.meta.json through ``common.write_decisions``, with planted counts,
    times and a loop id."""
    run_id = br.REAL_GATE_RUNS[gate]
    settings = settings or SETTINGS[gate]
    code = code or br.RUNNER_CODE[br.RUNNER_OF[gate]][1]
    run = common.GateRun(root, run_id, gate, {"gate": gate, "settings": {"planted": PLANTED_COUNT},
                                              "source_runs": list(source_runs), "source_root": PLANTED_LOOP})
    for ss in sessions:
        run.start({"prereg_sha256": prereg, "settings_sha256": ss or settings, "code_sha256": code,
                   "edits": PLANTED_COUNT, "units": PLANTED_COUNT, "loop_sample_status": {"not_done": [PLANTED_LOOP]}})
        run.finish("completed", planted_utc=PLANTED_TIME)
    info = {"gate": decisions_gate or gate, "run_id": run_id, "pending": pending, "prereg_sha256": prereg,
            "settings_sha256": settings, "planted_utc": PLANTED_TIME}
    if gate in br.SAMPLED:
        info["loop_sample"] = {"sampled": PLANTED_COUNT, "done": PLANTED_COUNT, "not_done": list(not_done),
                               "not_started": list(not_started)}
    common.write_decisions(run.dir, [], [], info)
    return run.dir


def _step1_lines(gate: str, false=()) -> list[str]:
    names = [n for n in STEP1_NAMES if gate in br.SAMPLED or n != "no sampled loop not done or not started"]
    return [f"{br.REAL_GATE_RUNS[gate]}: {n}: {'false' if n in false else 'true'}" for n in names]


def _step1_argv(runs: dict) -> list[str]:
    argv = ["step1"]
    for g, d in runs.items():
        argv += ["--run", str(d), "--gate", g]
    return argv


def test_step1_is_true_on_the_four_decided_real_runs_and_prints_nothing_else(git_repo, tmp_path, capsys):
    runs = {g: _gate_run(tmp_path / "gates", g) for g in br.GATES}
    err = git_repo / "ign" / "step1.err"
    rc = br.main(_step1_argv(runs) + ["--err", str(err)])
    out = capsys.readouterr()
    want = [line for g in br.GATES for line in _step1_lines(g)] + ["step1: pass"]
    assert (rc, out.out, out.err) == (0, "".join(f"{line}\n" for line in want), "")
    assert len(want) - 1 == 9 + 3 * 10 and not err.exists()
    started = json.loads((runs["occam"] / "meta.json").read_text(encoding="utf-8"))["sessions"][0]["started_utc"]
    assert not _leaks(out.out, started, *SETTINGS.values(), AMENDED)


def test_step1_names_each_false_and_reads_no_planted_value(git_repo, tmp_path, capsys):
    root = tmp_path / "gates"
    runs = {"judge": _gate_run(root, "judge", source_runs=("m3-real-greedy", "m3-real-online"), prereg=FROZEN,
                               code="9" * 64),
            "occam": _gate_run(root, "occam", pending=3, not_done=[PLANTED_LOOP], sessions=(None, "1" * 64)),
            "fresh-seed": _gate_run(root, "fresh-seed", settings=SETTINGS["train-cv"], not_started=[PLANTED_LOOP],
                                    decisions_gate="train-cv"),
            "train-cv": _gate_run(root, "train-cv")}
    (runs["train-cv"] / "decisions.meta.json").unlink()  # every decisions check of that run raises
    err = git_repo / "ign" / "step1.err"
    rc = br.main(_step1_argv(runs) + ["--err", str(err)])
    out = capsys.readouterr()
    decisions = {n for n in STEP1_NAMES if "decisions" in n or n in ("nothing pending", "gate name", "run id",
                                                                      "no sampled loop not done or not started")}
    want = (_step1_lines("judge", {"amended PREREG in decisions", "source runs exactly m3-real-greedy",
                                   "amended PREREG in every session", "amendment 33's code in every session"})
            + _step1_lines("occam", {"nothing pending", "no sampled loop not done or not started",
                                     "committed settings in every session"})
            + _step1_lines("fresh-seed", {"committed settings in decisions", "gate name",
                                          "no sampled loop not done or not started",
                                          "committed settings in every session"})
            + _step1_lines("train-cv", decisions)
            + ["step1: fail"])
    assert (rc, out.out, out.err) == (1, "".join(f"{line}\n" for line in want), "")
    assert not _leaks(out.out + out.err)
    text = err.read_text(encoding="utf-8")  # only the exceptions' texts: the missing file, once per decisions check
    assert text.count("FileNotFoundError") == len(decisions) == 6
    assert all(line.startswith("m3-real-train-cv ") for line in text.splitlines()) and PLANTED_LOOP not in text


def test_step1_settings_lines_are_false_when_the_committed_file_cannot_be_read(git_repo, tmp_path, capsys,
                                                                               monkeypatch):
    runs = {g: _gate_run(tmp_path / "gates", g) for g in br.GATES}
    monkeypatch.setattr(br, "REAL_SETTINGS_FILE", "harness/configs/gates/no-such-{gate}-settings.json")
    err = git_repo / "ign" / "step1.err"
    rc = br.main(_step1_argv(runs) + ["--err", str(err)])
    out = capsys.readouterr()
    settings = {"committed settings in decisions", "committed settings in every session"}
    want = [line for g in br.GATES for line in _step1_lines(g, settings)] + ["step1: fail"]
    assert (rc, out.out, out.err) == (1, "".join(f"{line}\n" for line in want), "")
    assert err.read_text(encoding="utf-8").count("FileNotFoundError") == 2 * 4


@pytest.mark.parametrize("edit, why", [
    (lambda a: a.__setitem__(a.index("judge"), "llm_judge"), "--gate"),
    (lambda a: a.__delitem__(slice(-2, None)), "each --run needs its --gate"),
    (lambda a: a.__delitem__(slice(-4, None)), "the four real gate runs, each once"),  # three runs
    (lambda a: a.extend(a[1:5]), "the four real gate runs, each once"),  # the judge's run twice
    (lambda a: a.__setitem__(2, a[2] + "-pilot"), "not its gate's real run"),  # a stale run with --gate judge
    (lambda a: (a.__setitem__(4, "occam"), a.__setitem__(8, "judge")), "not its gate's real run"),  # swapped gates
])
def test_step1_refusals(git_repo, tmp_path, capsys, edit, why):
    runs = {g: _gate_run(tmp_path / "gates", g) for g in br.GATES}
    shutil.copytree(runs["judge"], tmp_path / "gates" / "m3-real-judge-pilot")
    argv = _step1_argv(runs)
    edit(argv)
    err = git_repo / "ign" / "step1.err"
    rc = br.main(argv + ["--err", str(err)])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and why in out.err and out.err.count("\n") == 1 and not err.exists()


# loop-states ----------------------------------------------------------------------------------------------------------
def _loop_states(git_repo, grid, monkeypatch, capsys, loops=20):
    """loop-states on the synthetic grid: only the length check is patched (``REAL_GRID_LOOPS``, 20 here); the printed
    head is the command's own fixed text."""
    monkeypatch.setattr(br, "REAL_GRID_LOOPS", loops)
    out, err = git_repo / "ign" / "loops.jsonl", git_repo / "ign" / "loops.err"
    rc = br.main(["loop-states", "--raw-root", str(grid.raw), "--design-config", str(grid.config), "--out", str(out),
                  "--err", str(err)])
    return rc, capsys.readouterr(), out, err


HEAD_LINE = "all 120 done in m3-real-greedy"


def test_loop_states_all_done_prints_the_two_lines(git_repo, real_grid, monkeypatch, capsys):
    rc, o, out, err = _loop_states(git_repo, real_grid, monkeypatch, capsys)
    data = out.read_bytes()
    assert (rc, o.out, o.err) == (0, f"{HEAD_LINE}: true\nper-loop list sha256: {sha(data)}\n", "") and not err.exists()
    assert data == b1c.state_lines(b1c.rebuilt_states([real_grid.config], "m3-real-greedy",
                                                      settings=br.real_settings(), sample_seed=br.real_sample_seed()))
    assert data == _independent_real_list(json.loads(real_grid.config.read_text(encoding="utf-8")))
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    assert [r["loop_id"] for r in rows] == real_grid.loops and all(set(r) == set(b1c.STATE_FIELDS) for r in rows)
    assert {r["loop_id"] for r in rows if r["in_sample"]} == real_grid.sampled
    assert not _leaks(o.out, *real_grid.loops)


@pytest.mark.parametrize("how", ["not done", "not started"])
def test_loop_states_a_loop_not_done_prints_false_and_the_lists_sha256(git_repo, real_grid, monkeypatch, capsys, how):
    victim = real_grid.loops[3]
    ld = real_grid.raw / "m3-real-greedy" / "loops" / victim
    if how == "not done":
        (ld / "loop.json").write_text(json.dumps({"done": False}), encoding="utf-8")
    else:
        shutil.rmtree(ld)
    rc, o, out, err = _loop_states(git_repo, real_grid, monkeypatch, capsys)
    data = out.read_bytes()
    assert (rc, o.out, o.err) == (1, f"{HEAD_LINE}: false\nper-loop list sha256: {sha(data)}\n", "")
    assert not err.exists()
    rows = {r["loop_id"]: r for r in map(json.loads, data.decode("utf-8").splitlines())}
    assert rows[victim]["state"] == how and len(rows) == 20  # the list keeps every loop's state
    assert not _leaks(o.out + o.err, *real_grid.loops)


def test_loop_states_an_exception_is_false_and_a_grid_of_another_size_is_refused(git_repo, real_grid, monkeypatch,
                                                                                capsys):
    (real_grid.raw / "m3-real-greedy" / "loops" / real_grid.loops[0] / "proposals.jsonl").write_text(
        "{not json\n", encoding="utf-8")
    rc, o, out, err = _loop_states(git_repo, real_grid, monkeypatch, capsys)
    assert (rc, o.out, o.err) == (1, f"{HEAD_LINE}: false\n", "")
    assert not out.exists() and "RecordsDamaged" in err.read_text(encoding="utf-8")
    err.unlink()
    monkeypatch.setattr(pf, "designed_edit_sets", never)
    rc, o, out, err = _loop_states(git_repo, real_grid, monkeypatch, capsys, loops=120)
    assert (rc, o.out) == (2, "")
    assert o.err == "refused: the design config's grid is not 120 loops; no record was read\n"
    assert not out.exists() and not err.exists()


# a temporary checkout with synthetic pinned code (pre-eval, post-eval, the wrapper) ---------------------------------
CODE = {"gates/__init__.py": b"# g0\n", "gates/common.py": b"# common\n", "gates/evaluate.py": b"# evaluate\n",
        "gates/judge.py": b"# judge\n", "gates/occam.py": b"# occam\n", "gates/paid.py": b"# paid\n",
        "gates/prompts.py": b"# prompts\n", "gates/replay.py": b"# replay\n", "analysis/inference.py": b"# a1\n",
        "analysis/mixed_model.py": b"# a2\n", "analysis/loop_summary.py": b"# a3\n",
        "analysis/loop_replay.py": b"# a4\n", "PREREG.md": b"# prereg\n"}
CODE_LINES = ("gates/*.py equal amendment 33's sha256", "each runner's code_sha256 equals amendment 33's",
              "the four frozen analysis files equal PREREG's sha256", "PREREG.md is the amended PREREG",
              "those paths unmodified against HEAD, no untracked file in gates/")
DECIDES = ("decide-real-judge", "decide-real-occam")


def _code_lines(tree: str) -> list[str]:
    return [f"gates/ tree at HEAD is {tree}", *CODE_LINES]


def _make_checkout(repo: Path, monkeypatch) -> SimpleNamespace:
    """A temporary checkout as ``REPO`` (and b1_check's, whose ``read_sums`` resolves relative paths there) and the
    working folder: synthetic pinned files committed, the constants their sha256 (each runner's code_sha256 the sha256
    of its synthetic files' bytes), a synthetic frozen run input (so its git state is clean), and two decides' held
    outputs with their SHA256SUMS where run_unread.py writes them (<out-dir>/hold/<run>/<file>, hold/SHA256SUMS)."""
    for rel, data in CODE.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(data)
    _frozen_inputs(repo)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "pinned")
    monkeypatch.setattr(br, "REPO", repo)
    monkeypatch.setattr(b1c, "REPO", repo)
    monkeypatch.setattr(br, "_own_code", lambda: None)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(br, "GATES_SHA256", {k: sha(v) for k, v in CODE.items() if k.startswith("gates/")})
    monkeypatch.setattr(br, "RUNNER_CODE", {name: (files, sha(b"".join(CODE[f"gates/{f}"] for f in files)))
                                            for name, (files, _) in br.RUNNER_CODE.items()})
    monkeypatch.setattr(br, "FROZEN_ANALYSIS_SHA256", {k: sha(CODE[k]) for k in br.FROZEN_ANALYSIS_SHA256})
    monkeypatch.setattr(br, "PREREG_FILE_SHA256", {"PREREG.md": sha(CODE["PREREG.md"])})
    tree = _git(repo, "rev-parse", "HEAD:gates").stdout.decode().strip()
    monkeypatch.setattr(br, "GATES_TREE", tree)
    sums, held = [], []
    for decide, run in zip(DECIDES, ("m3-real-judge", "m3-real-occam")):
        hold = repo / "results" / "raw" / "g3" / decide / "hold"
        lines = []
        for name in ("decisions.jsonl", "results.jsonl"):
            p = hold / run / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{run} {name} {PLANTED_COUNT}\n", encoding="utf-8")
            lines.append(f"{sha(p.read_bytes())}  {p.as_posix()}\n")
            held.append(p)
        (hold / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
        sums.append(hold / "SHA256SUMS")
    return SimpleNamespace(repo=repo, sums=sums, held=held, head=_head(repo), tree=tree)


@pytest.fixture
def checkout(git_repo, monkeypatch):
    return _make_checkout(git_repo, monkeypatch)


def _pre_eval(ck, capsys):
    err = ck.repo / "ign" / "pre.err"
    rc = br.main(["pre-eval", *[x for s in ck.sums for x in ("--sums", str(s))], "--err", str(err)])
    return rc, capsys.readouterr(), err


def _pre_lines(ck, false=(), tree=None) -> str:
    names = [*(f"listed files equal their sums file's sha256 ({d})" for d in DECIDES), *_code_lines(tree or ck.tree),
             br.SETTINGS_LINE]
    return "".join([f"{n}: {'false' if n in false else 'true'}\n" for n in names]
                   + [f"commit: {ck.head}\n", f"pre-eval: {'fail' if false else 'pass'}\n"])


# pre-eval -------------------------------------------------------------------------------------------------------------
def test_pre_eval_passes_and_prints_no_local_hash(checkout, capsys):
    rc, out, err = _pre_eval(checkout, capsys)
    assert (rc, out.out, out.err) == (0, _pre_lines(checkout), "") and not err.exists()
    assert not any(sha(p.read_bytes()) in out.out for p in checkout.held) and not _leaks(out.out)


@pytest.mark.parametrize("case, false", [
    ("a held output changed", ("listed files equal their sums file's sha256 (decide-real-judge)",)),
    ("a gates file's sha256", (CODE_LINES[0],)),
    ("a runner's code_sha256", (CODE_LINES[1],)),
    ("a frozen analysis file's sha256", (CODE_LINES[2],)),
    ("PREREG.md's sha256", (CODE_LINES[3],)),
    ("the gates tree", ("gates/ tree at HEAD is " + "0" * 40,)),
    ("an untracked gates file", (CODE_LINES[0], CODE_LINES[4])),
    ("a tracked edit of a pinned file", (CODE_LINES[2], CODE_LINES[4])),
])
def test_pre_eval_names_each_false_line(checkout, capsys, monkeypatch, case, false):
    tree = None
    if case == "a held output changed":
        checkout.held[0].write_text("changed\n", encoding="utf-8")
    elif case == "a gates file's sha256":
        monkeypatch.setitem(br.GATES_SHA256, "gates/evaluate.py", "4" * 64)
    elif case == "a runner's code_sha256":
        monkeypatch.setitem(br.RUNNER_CODE, "gates.judge", (br.RUNNER_CODE["gates.judge"][0], "5" * 64))
    elif case == "a frozen analysis file's sha256":
        monkeypatch.setitem(br.FROZEN_ANALYSIS_SHA256, "analysis/inference.py", "6" * 64)
    elif case == "PREREG.md's sha256":
        monkeypatch.setitem(br.PREREG_FILE_SHA256, "PREREG.md", "7" * 64)
    elif case == "the gates tree":
        tree = "0" * 40
        monkeypatch.setattr(br, "GATES_TREE", tree)
    elif case == "an untracked gates file":
        (checkout.repo / "gates" / "extra.py").write_bytes(b"x = 1\n")
    else:
        (checkout.repo / "analysis" / "loop_replay.py").write_bytes(b"# edited\n")
    rc, out, err = _pre_eval(checkout, capsys)
    assert (rc, out.out, out.err) == (1, _pre_lines(checkout, false, tree), "")


REAL_KEY = "gates.evaluate --seed-namespace real"


def _changed_settings(tmp_path: Path, how: str) -> tuple:
    """Section 11's chain with its last entry's settings file replaced by a changed copy of the freeze record's: one
    byte added (the chain's sha256 kept), or, with the copy's own sha256 recorded, the real evaluator's entry removed,
    or one field of its settings or gate settings changed."""
    entry = pf.PREREG_CHAIN[-1]
    raw = Path(entry["settings_file"]).read_bytes()
    copy = tmp_path / "settings.json"
    if how == "a changed byte":
        copy.write_bytes(raw + b" ")
        return (*pf.PREREG_CHAIN[:-1], {**entry, "settings_file": copy})
    obj = json.loads(raw.decode("utf-8"))
    if how == "no real entry":
        del obj[REAL_KEY]
    elif how == "another reference gate":
        obj[REAL_KEY]["settings"]["reference_gate"] = "split_validation"
    elif how == "another chunk":  # an export-free field (inference.EXPORT_FREE_SETTINGS): still the frozen settings
        obj[REAL_KEY]["settings"]["chunk"] = obj[REAL_KEY]["settings"]["chunk"] + 1
    elif how == "another gate setting":
        k = sorted(obj[REAL_KEY]["gate_settings"])[0]
        obj[REAL_KEY]["gate_settings"][k] = "changed"
    copy.write_text(json.dumps(obj), encoding="utf-8")
    return (*pf.PREREG_CHAIN[:-1], {**entry, "settings_file": copy, "settings_sha256": sha(copy.read_bytes())})


def test_the_settings_check_compares_a7s_settings_with_the_freeze_records_entry(tmp_path, monkeypatch):
    """True on the committed freeze record (A7's settings are its real entry's on every field B7 compares); false on a
    copy that changes the file, drops the entry, or changes a field B7 compares, in the evaluator settings or in the
    gate settings; true still when only an export-free field differs."""
    assert br.settings_check() is True  # the committed freeze record, through the chain's sha256 check
    a7 = br.a7_settings()
    assert a7["seed_namespace"] == "real" and a7["bootstrap"] == a7["primary_bootstrap"] == br.REAL_B
    assert a7["edit_flag"] == "accepted"
    for how, why in (("no real entry", "holds no"), ("a changed byte", "not the settings file"),
                     ("another reference gate", "differ from the freeze record's in \\['reference_gate'\\]"),
                     ("another gate setting", "gate settings are not the freeze record's"),
                     ("another chunk", None)):
        d = tmp_path / how.replace(" ", "-")
        d.mkdir()
        with monkeypatch.context() as m:
            m.setattr(pf, "PREREG_CHAIN", _changed_settings(d, how))
            if why is None:
                assert br.settings_check() is True
                continue
            with pytest.raises(pf.Refused, match=why):
                br.settings_check()
    with monkeypatch.context() as m:
        m.setattr(pf, "PREREG_CHAIN", pf.PREREG_CHAIN[:1])  # a chain that does not end at the amended PREREG
        with pytest.raises(pf.Refused, match="does not end at the amended"):
            br.settings_check()


def test_pre_eval_prints_the_settings_line_false_on_a_changed_copy(checkout, tmp_path, capsys, monkeypatch):
    (tmp_path / "copy").mkdir()
    monkeypatch.setattr(pf, "PREREG_CHAIN", _changed_settings(tmp_path / "copy", "no real entry"))
    rc, out, err = _pre_eval(checkout, capsys)
    assert (rc, out.out, out.err) == (1, _pre_lines(checkout, (br.SETTINGS_LINE,)), "")
    assert "holds no" in err.read_text(encoding="utf-8")


def test_pre_eval_refuses_a_sums_label_that_is_not_a_run_id_or_named_twice(checkout, capsys, monkeypatch):
    monkeypatch.setattr(b1c, "sums_match", never)
    bad = checkout.repo / "results" / "raw" / "g3" / "a bad name" / "SHA256SUMS"
    bad.parent.mkdir(parents=True)
    shutil.copy(checkout.sums[0], bad)
    for sums, why in (([bad], "not a run id"), ([checkout.sums[0], checkout.sums[0]], "one folder name")):
        rc = br.main(["pre-eval", *[x for s in sums for x in ("--sums", str(s))], "--err",
                      str(checkout.repo / "ign" / "pre.err")])
        out = capsys.readouterr()
        assert rc == 2 and out.out == "" and why in out.err and out.err.count("\n") == 1
        assert not (checkout.repo / "ign" / "pre.err").exists()


# evaluate -------------------------------------------------------------------------------------------------------------
CHILD = ("import sys; sys.stdout.write('wrote planted {0}'); sys.stderr.write('planted err {1}'); sys.exit(3)"
         .format(PLANTED_COUNT, PLANTED_LOOP))
COPIES = "results/raw/gates-eval/m3-eval-real/inputs"


@pytest.fixture
def at_checkout(git_repo, monkeypatch):
    """A temporary repository with one commit (a gates/ file, harness/runner.py and a synthetic frozen run input, so
    its git state is clean) as REPO and the working folder, its code lines stubbed true (they are pre-eval's, tested on
    ``_make_checkout``'s checkout), and the four real gate runs' results.jsonl copies under its results/raw/."""
    (git_repo / "gates").mkdir()
    (git_repo / "gates" / "evaluate.py").write_bytes(b"# evaluate\n")
    (git_repo / "harness").mkdir()
    (git_repo / "harness" / "runner.py").write_bytes(b"# runner\n")
    _frozen_inputs(git_repo)
    _git(git_repo, "add", "-A")
    _git(git_repo, "commit", "-q", "-m", "first")
    monkeypatch.setattr(br, "REPO", git_repo)
    monkeypatch.setattr(b1c, "REPO", git_repo)
    monkeypatch.setattr(br, "_own_code", lambda: None)
    monkeypatch.setattr(br, "code_checks", lambda repo: [("a stubbed code line", lambda: True)])
    monkeypatch.chdir(git_repo)
    for run in br.REAL_GATE_RUNS.values():
        p = git_repo / COPIES / run / "results.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"planted": PLANTED_COUNT, "loop_id": PLANTED_LOOP}) + "\n", encoding="utf-8")
    return SimpleNamespace(repo=git_repo, head=_head(git_repo))


def _eval_args(*, judge_only=False) -> list[str]:
    runs = [br.REAL_GATE_RUNS["judge"]] if judge_only else list(br.REAL_GATE_RUNS.values())
    return ["--run-id", "m3-eval-real", "--input-run", "m3-real-greedy", "--prereg-version", AMENDED,
            "--seed-namespace", "real", "--primary", "--replicates",
            *[x for r in runs for x in ("--gate-results", f"{COPIES}/{r}/results.jsonl")]]


def _evaluate(ck, status: Path, args: list[str], *, judge_only=False, commit=None) -> int:
    return br.main(["evaluate", "--commit", commit or ck.head, "--status-dir", str(status),
                    *(["--judge-only"] if judge_only else []), "--", *args])


@pytest.mark.parametrize("judge_only", [False, True])
def test_the_wrapper_prints_nothing_and_writes_the_status_folder(at_checkout, monkeypatch, capsys, judge_only):
    args = _eval_args(judge_only=judge_only)
    monkeypatch.setattr(br, "EVALUATOR", (sys.executable, "-c", CHILD))
    status = at_checkout.repo / "results" / "raw" / "g3" / "eval-status"
    rc = _evaluate(at_checkout, status, args, judge_only=judge_only)
    assert (rc, capsys.readouterr()) == (1, ("", ""))
    assert json.loads((status / "status.json").read_text(encoding="utf-8")) == {"exit_code": 3, "stderr_empty": False}
    assert (status / "stdout.txt").read_bytes() == f"wrote planted {PLANTED_COUNT}".encode()
    # the child gets the evaluator's arguments unchanged, after the evaluator's own command
    got = (f"import json, sys; sys.exit(0 if sys.argv[1:] == json.loads({json.dumps(json.dumps(args))}) else 7)")
    monkeypatch.setattr(br, "EVALUATOR", (sys.executable, "-c", got))
    rc = _evaluate(at_checkout, status.parent / "eval-status-2", args, judge_only=judge_only)
    assert (rc, capsys.readouterr()) == (0, ("", ""))
    assert json.loads((status.parent / "eval-status-2" / "status.json").read_text(encoding="utf-8")) == {
        "exit_code": 0, "stderr_empty": True}


def test_the_evaluator_command_is_uv_run_gates_evaluate():
    assert br.EVALUATOR == ("uv", "run", "python", "-m", "gates.evaluate")


def _replace(args: list[str], flag: str, value: str | None) -> list[str]:
    i = args.index(flag)
    return args[:i] + ([] if value is None else [flag, value]) + args[i + 2:]


NOT_HEAD = f"refused: {br.NOT_HEAD}\n"
NEEDS_COMMIT = f"refused: {br.NEEDS_COMMIT}\n"
EVAL_FORM = f"refused: {br.EVAL_FORM}\n"
COPIES_FORM = f"refused: {br.COPIES_FORM}\n"
J = br.REAL_GATE_RUNS["judge"]


@pytest.mark.parametrize("case, want", [
    ("no '--'", "after '--'"),
    ("a status folder outside results/raw/", "under results/raw/"),
    ("a status folder that exists", "exists already"),
    ("no --commit", NEEDS_COMMIT),
    ("an upper-case --commit", NEEDS_COMMIT),
    ("another commit", NOT_HEAD),
    ("no --primary", EVAL_FORM),
    ("--primary twice", EVAL_FORM),
    ("the SCM seed namespace", EVAL_FORM),
    ("another input run", EVAL_FORM),
    ("an extra flag", EVAL_FORM),
    ("the frozen PREREG", EVAL_FORM),
    ("a prefix of the amended PREREG", EVAL_FORM),
    ("a dry-run id", EVAL_FORM),
    ("the SCM evaluation's id", EVAL_FORM),
    ("a replicates folder outside results/raw/", EVAL_FORM),
    ("a flag=value form", EVAL_FORM),
    ("three of the four copies", COPIES_FORM),
    ("four copies under --judge-only", COPIES_FORM),
    ("a copy in another run's folder", COPIES_FORM),
    ("copies under another evaluation's inputs", COPIES_FORM),
    ("a missing copy", COPIES_FORM),
    ("a decisions.jsonl copy", COPIES_FORM),
])
def test_the_wrapper_refusals(at_checkout, monkeypatch, capsys, case, want):
    started = []
    monkeypatch.setattr(b1c, "run_child", lambda *a, **k: started.append(a))
    repo = at_checkout.repo
    raw = repo / "results" / "raw" / "g3"
    (raw / "exists").mkdir(parents=True)
    status, args, judge_only, commit = raw / "s", _eval_args(), False, at_checkout.head
    if case == "a status folder outside results/raw/":
        status = repo / "ign" / "s"
    elif case == "a status folder that exists":
        status = raw / "exists"
    elif case == "an upper-case --commit":
        commit = commit.upper()
    elif case == "another commit":
        commit = "0123456789abcdef" * 2 + "01234567"
    elif case == "no --primary":
        args.remove("--primary")
    elif case == "--primary twice":
        args.append("--primary")
    elif case == "the SCM seed namespace":
        args = _replace(args, "--seed-namespace", "scm")
    elif case == "another input run":
        args = _replace(args, "--input-run", "m2-f1-grid")
    elif case == "an extra flag":
        args.append("--exploratory")
    elif case == "the frozen PREREG":
        args = _replace(args, "--prereg-version", FROZEN)
    elif case == "a prefix of the amended PREREG":
        args = _replace(args, "--prereg-version", AMENDED[:12])
    elif case == "a dry-run id":
        args = _replace(args, "--run-id", "dry-1")
    elif case == "the SCM evaluation's id":
        args = _replace(args, "--run-id", "M2-EVAL-SCM")
    elif case == "a replicates folder outside results/raw/":
        args += ["--replicates-dir", "results/gates/m3-eval-real-rep"]
    elif case == "a flag=value form":
        args = _replace(args, "--seed-namespace", None) + ["--seed-namespace=real"]
    elif case == "three of the four copies":
        args = args[:-2]
    elif case == "four copies under --judge-only":
        judge_only = True
    elif case == "a copy in another run's folder":
        other = repo / COPIES / "m2-judge" / "results.jsonl"
        other.parent.mkdir(parents=True)
        other.write_text("{}\n", encoding="utf-8")
        args[args.index(f"{COPIES}/{J}/results.jsonl")] = f"{COPIES}/m2-judge/results.jsonl"
    elif case == "copies under another evaluation's inputs":  # section 15 item 12: the runner reads them under the id
        args = _replace(args, "--run-id", "m3-eval-other")
    elif case == "a missing copy":
        (repo / COPIES / J / "results.jsonl").unlink()
    elif case == "a decisions.jsonl copy":
        (repo / COPIES / J / "decisions.jsonl").write_text("{}\n", encoding="utf-8")
        args[args.index(f"{COPIES}/{J}/results.jsonl")] = f"{COPIES}/{J}/decisions.jsonl"
    if case == "no '--'":
        rc = br.main(["evaluate", "--commit", commit, "--status-dir", str(status)])
    elif case == "no --commit":
        rc = br.main(["evaluate", "--status-dir", str(status), "--", *args])
    else:
        rc = _evaluate(at_checkout, status, args, judge_only=judge_only, commit=commit)
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and want in out.err and out.err.count("\n") == 1 and not started
    assert at_checkout.head not in out.err and not (raw / "s").exists() and not (repo / "ign" / "s").exists()
    assert not list((raw / "exists").iterdir())


@pytest.mark.parametrize("case, want", [
    ("a tracked edit outside the pinned paths", br.NOT_CLEAN),
    ("untracked code", br.UNTRACKED_CODE),
    ("an edit in gates/", br.NOT_UNMODIFIED),
    ("an untracked gates/ file", br.NOT_UNMODIFIED),
    ("a false code line", br.CODE_DIFFERS),
])
def test_the_wrapper_refuses_unless_the_checkout_is_clean_at_the_commit(at_checkout, monkeypatch, capsys, case, want):
    started = []
    monkeypatch.setattr(b1c, "run_child", lambda *a, **k: started.append(a))
    repo = at_checkout.repo
    if case == "a tracked edit outside the pinned paths":
        (repo / "harness" / "runner.py").write_bytes(b"# edited\n")
    elif case == "untracked code":
        (repo / "numpy.py").write_bytes(b"x = 1\n")
    elif case == "an edit in gates/":
        (repo / "gates" / "evaluate.py").write_bytes(b"# edited\n")
    elif case == "an untracked gates/ file":
        (repo / "gates" / "extra.py").write_bytes(b"x = 1\n")
    else:
        monkeypatch.setattr(br, "code_checks", lambda r: [("a false code line", lambda: False)])
    status = repo / "results" / "raw" / "g3" / "s"
    rc = _evaluate(at_checkout, status, _eval_args())
    out = capsys.readouterr()
    assert (rc, out.out, out.err) == (2, "", f"refused: {want}\n") and not started and not status.exists()


# post-eval ------------------------------------------------------------------------------------------------------------
RID = "m3-eval-real"


@functools.lru_cache(maxsize=None)
def _built(judge_only: bool, drop_sampled: bool, prereg: str):
    """A generated real evaluation through the evaluator's library (test_post_freeze's generated edits and external
    rows: the judge on every edit, the sampled gates on draws 0 and 1), its index recorded as ``gates.evaluate.run``
    records a confirmatory real run on m3-real-greedy, and its designed sets built from its own table."""
    from gates import evaluate as gev
    from gates.scores import GateSettings

    loops = gev.synthetic_loops(seed=12, instances=4, loops_per_instance=3, ns=(200, 2000), proposals_per_loop=12)
    rows = _external_rows(loops, np.random.default_rng(12), gates=(pf.JUDGE,) if judge_only else pf.EXTERNAL)
    if drop_sampled:
        i = next(i for i, r in enumerate(rows) if r["gate"] == "occam_B32")
        rows = rows[:i] + rows[i + 1:]
    tab = gev.build_table(loops, GateSettings(), rows)
    s = gev.EvalSettings(bootstrap=B_TEST, primary_bootstrap=B_TEST, chunk=200, seed_namespace="real")
    summary, rep = gev.evaluate_replicates(tab, s)
    rep.index.update(synthetic=False, exploratory=False, primary=True, run_id=RID, input_runs=["m3-real-greedy"],
                     loop_namespaces=["real"], prereg_version=prereg[:12], prereg_sha256=prereg)
    return summary, rep, _designed_from_table(tab, s, run_ids=("m3-real-greedy",))


def _real_eval_file(path: Path, runs, *, form: str, **over) -> Path:
    """A real-evaluation file (interface 2.1) naming the evaluation ``RID`` and the copies of ``runs`` (each copy's
    stand-in sha256, ``_copy_sha``), as A6's entry commits it."""
    obj = {"format": "bottomless-g3-real-eval-v1", "runlist_sha256": "0" * 64, "run_id": RID,
           "input_runs": ["m3-real-greedy"], "design_config": "harness/configs/m3-real-greedy.json",
           "gate_results": form, "copies": {f"{r}/results.jsonl": _copy_sha(r) for r in runs}, "not_complete": []}
    obj.update(over)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


def _copy_sha(run: str) -> str:
    return sha(f"the {run} copy".encode())


def _real_evaluation(root: Path, *, judge_only=False, drop_sampled=False, prereg=AMENDED, git=None, code=None,
                     meta_run_id=RID, form=None, real_over=None):
    """The evaluator run's files as ``gates.evaluate.run`` writes them for post-eval to read: summary.json and
    meta.json in out/ (the meta's ``gate_results`` and ``gate_results_sha256`` naming the copies of the four real gate
    runs, or of the judge's alone for a judge-only export, under results/raw/gates-eval/<RID>/inputs/), the export in
    rep/ (``write_replicates``), with planted fields; and the real-evaluation file that records those copies (its
    form ``form``, by default the export's; ``real_over`` changes its fields)."""
    from gates import evaluate as gev
    from gates.scores import GateSettings

    summary, rep, designed = _built(judge_only, drop_sampled, prereg)
    out, rdir = root / "out", root / "rep"
    written = gev.write_replicates(rdir, rep)
    runs = [br.REAL_GATE_RUNS["judge"]] if judge_only else list(br.REAL_GATE_RUNS.values())
    paths = [f"results/raw/gates-eval/{RID}/inputs/{r}/results.jsonl" for r in runs]
    meta = {"run_id": meta_run_id, "started_utc": PLANTED_TIME, "prereg_version": prereg, "prereg_sha256": prereg,
            "gate_settings": GateSettings().to_json(), "replicates": written, "git": git,
            "gate_results": paths, "gate_results_sha256": {p: _copy_sha(r) for p, r in zip(paths, runs)},
            "code_sha256": dict(br.GATES_SHA256) if code is None else code,
            "loops": {"loops": PLANTED_COUNT, "skipped": {PLANTED_LOOP: 1}}}
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(gev._clean(summary)), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    real = _real_eval_file(root / "real_eval.json", runs, form=form or ("judge-only" if judge_only else "all"),
                           **(real_over or {}))
    return out, rdir, designed, real


PREREG_LINE = "the evaluator's meta.json and its export record the amended PREREG"
B7_LINE = "B7 accepts the export"
CODE_SHA = "the evaluator's code_sha256 equals amendment 33's gates/*.py sha256"
B1_ALL, B1_JUDGE = br.B1_EXPORT[False], br.B1_EXPORT[True]
READ_ALL, READ_JUDGE = br.READ_RUNS_LINE[False], br.READ_RUNS_LINE[True]
ON_THE_EXPORT = (br.ONE_RUN_LINE, br.RUN_ID_LINE, PREREG_LINE, B7_LINE, br.B_LINE)  # the lines that read the export


def _post_lines(tree: str, *, judge_only=False, false=()) -> str:
    names = [br.RECORDED_COMMIT, br.REAL_EVAL_LINE, br.ONE_RUN_LINE, br.RUN_ID_LINE, br.READ_RUNS_LINE[judge_only],
             PREREG_LINE, B7_LINE, br.B_LINE, br.B1_EXPORT[judge_only], CODE_SHA, *_code_lines(tree), br.AT_COMMIT]
    assert len(names) == 10 + 6 + 1
    return "".join([f"{n}: {'false' if n in false else 'true'}\n" for n in names]
                   + [f"post-eval: {'fail' if false else 'pass'}\n"])


def test_the_post_eval_constants():
    from gates import evaluate as gev

    assert br.REAL_B == 20_000 == gev.EvalSettings().primary_bootstrap == gev.PRIMARY_BOOTSTRAP


@pytest.fixture
def post(checkout, tmp_path, monkeypatch, capsys):
    """post-eval on ``_make_checkout``'s checkout (its code lines true), with B7's primary count and ``REAL_B`` at
    ``B_TEST`` and the real designed sets taken from the generated evaluation's table (``post.designed``; the records
    route is b1's)."""
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", B_TEST)
    monkeypatch.setattr(br, "REAL_B", B_TEST)
    seen = SimpleNamespace(designed=None, calls=[])

    def designed(raw_root, design_config):
        seen.calls.append((raw_root, design_config))
        return seen.designed

    monkeypatch.setattr(br, "real_designed", designed)
    clean = {"commit": checkout.head, "dirty_tracked": False, "untracked_code": False}

    def run(name: str, *, judge_only=False, real_sha=None, **kw):
        kw.setdefault("git", clean)
        if kw.pop("missing", False):
            out, rdir = tmp_path / name / "none", tmp_path / name / "none-rep"
            real = _real_eval_file(tmp_path / name / "real_eval.json", br.REAL_GATE_RUNS.values(), form="all")
        else:
            out, rdir, seen.designed, real = _real_evaluation(
                tmp_path / name, judge_only=kw.pop("export_judge_only", False), **kw)
        err = checkout.repo / "ign" / f"{name}.err"
        rc = br.main(["post-eval", "--commit", checkout.head, "--eval-out", str(out), "--replicates-dir", str(rdir),
                      "--raw-root", str(tmp_path / "raw"), "--design-config", str(tmp_path / "design.json"),
                      "--real-eval", str(real), "--real-eval-sha256", real_sha or sha(real.read_bytes()),
                      "--err", str(err), *(["--judge-only"] if judge_only else [])])
        return rc, capsys.readouterr(), err

    return SimpleNamespace(run=run, seen=seen, ck=checkout, clean=clean)


def test_post_eval_passes_on_a_generated_real_evaluation(post, tmp_path):
    rc, o, err = post.run("complete")
    assert (rc, o.out, o.err) == (0, _post_lines(post.ck.tree), "") and not err.exists()
    assert post.seen.calls == [(tmp_path / "raw", tmp_path / "design.json")]
    assert not _leaks(o.out) and post.ck.head not in o.out
    rc, o, err = post.run("judge-only", judge_only=True, export_judge_only=True)
    assert (rc, o.out, o.err) == (0, _post_lines(post.ck.tree, judge_only=True), "") and not err.exists()


OTHER_COMMIT = "0123456789abcdef" * 2 + "01234567"


@pytest.mark.parametrize("case, kw, judge_only, false, why", [
    ("a judge-only export read as all", {"export_judge_only": True}, False, (READ_ALL, B1_ALL), "absent"),
    # the review's point 5: --judge-only on an export that read all four, a sampled gate incomplete there
    ("an all export read as judge-only", {"drop_sampled": True}, True, (READ_JUDGE,), None),
    ("a sampled row dropped", {"drop_sampled": True}, False, (B1_ALL,), "occam_B32"),
    ("the file's form is not the flag's", {"form": "judge-only"}, False, (READ_ALL,), None),
    ("the frozen PREREG", {"prereg": FROZEN}, False, (PREREG_LINE, B7_LINE), "later PREREG version"),
    ("another code", {"code": {"gates/extra.py": "2" * 64}}, False, (CODE_SHA,), None),
    ("another commit recorded", {"git": {"commit": OTHER_COMMIT, "dirty_tracked": False}}, False,
     (br.RECORDED_COMMIT, br.AT_COMMIT), None),
    ("dirty at the run's end", {"dirty_tracked": True}, False, (br.AT_COMMIT,), None),
    ("a meta of another run", {"meta_run_id": "m3-eval-other"}, False, (*ON_THE_EXPORT, B1_ALL), "not the meta's"),
    # the review's point 6: a copy the real-evaluation file does not record, another run id, another file
    ("a copy the file does not record", {"real_over": {"copies": {
        **{f"{r}/results.jsonl": _copy_sha(r) for r in br.REAL_GATE_RUNS.values()},
        "m3-real-occam/results.jsonl": "3" * 64}}}, False, (*ON_THE_EXPORT, B1_ALL), "exactly the recorded copies"),
    ("another run id in the file", {"real_over": {"run_id": "m3-eval-other"}}, False, (br.RUN_ID_LINE,), None),
    ("another real-evaluation file", {"real_sha": "0" * 64}, False, (br.REAL_EVAL_LINE,), None),
    # the review's point 9: the export's B must be exactly 20,000 (here, B_TEST against the real 20,000)
    ("an export B that is not 20,000", {"real_b": 20_000}, False, (br.B_LINE,), None),
])
def test_post_eval_names_each_false_line(post, monkeypatch, case, kw, judge_only, false, why):
    kw = dict(kw)
    if "dirty_tracked" in kw:
        kw = {"git": {**post.clean, "dirty_tracked": kw["dirty_tracked"]}}
    if "real_b" in kw:
        monkeypatch.setattr(br, "REAL_B", kw.pop("real_b"))
    rc, o, err = post.run(case.replace(" ", "-").replace(",", "").replace("'", ""), judge_only=judge_only, **kw)
    assert (rc, o.out, o.err) == (1 if false else 0, _post_lines(post.ck.tree, judge_only=judge_only, false=false), "")
    assert err.exists() == bool(why)
    if why:
        assert why in err.read_text(encoding="utf-8")
    assert not _leaks(o.out)


def test_post_eval_b7_reads_section_11s_chain(post, monkeypatch):
    """With B7's chain as it stood at the freeze (as tests/test_post_freeze.py's ``frozen_chain`` patches it), an
    export recorded under the amended PREREG is not in the chain, and B7's line alone is false."""
    monkeypatch.setattr(pf, "check_export_version",
                        functools.partial(pf.check_export_version, chain=pf.PREREG_CHAIN[:1]))
    rc, o, err = post.run("frozen-chain")
    assert (rc, o.out, o.err) == (1, _post_lines(post.ck.tree, false=(B7_LINE,)), "")
    assert "not in section 11's chain" in err.read_text(encoding="utf-8")


def test_post_eval_without_its_files_is_false_with_the_texts_in_err(post):
    rc, o, err = post.run("missing", missing=True)
    false = (br.RECORDED_COMMIT, *ON_THE_EXPORT, READ_ALL, B1_ALL, CODE_SHA, br.AT_COMMIT)
    assert (rc, o.out, o.err) == (1, _post_lines(post.ck.tree, false=false), "")
    assert err.read_text(encoding="utf-8").count("FileNotFoundError") == len(false) == 10


POST_ARGV = ("--raw-root", "r", "--design-config", "c", "--real-eval", "re.json", "--real-eval-sha256", "0" * 64)


@pytest.mark.parametrize("commit", [None, "", "{HEAD}", "{head39}", "{head}0", "real-eval-sha256"])
def test_post_eval_needs_its_hashes_well_formed_before_anything_is_made(checkout, tmp_path, capsys, monkeypatch,
                                                                         commit):
    """--commit (pre-eval's 40-hex line) and --real-eval-sha256 (64 lower-case hex) are refused, when missing or
    malformed, before any output path is vetted or any check computed."""
    monkeypatch.setattr(b1c, "private_files", never)
    monkeypatch.setattr(br, "post_eval_checks", never)
    err = checkout.repo / "ign" / "post.err"
    argv = ["post-eval", "--eval-out", str(tmp_path / "out"), "--replicates-dir", str(tmp_path / "rep"),
            "--raw-root", str(tmp_path / "raw"), "--design-config", str(tmp_path / "d.json"),
            "--real-eval", str(tmp_path / "re.json"), "--real-eval-sha256", "0" * 64, "--err", str(err)]
    head = checkout.head
    if commit is None:
        with pytest.raises(SystemExit) as e:
            br.main(argv)
        rc, want = e.value.code, "refused: the command line is not this script's form"
    elif commit == "real-eval-sha256":
        argv[argv.index("0" * 64)] = "A" * 64
        rc, want = br.main([argv[0], f"--commit={head}", *argv[1:]]), "refused: --real-eval-sha256 is not 64"
    else:
        value = commit.format(head=head, HEAD=head.upper(), head39=head[:39])
        rc, want = br.main([argv[0], f"--commit={value}", *argv[1:]]), NEEDS_COMMIT
    o = capsys.readouterr()
    assert rc == 2 and o.out == "" and o.err.startswith(want) and head not in o.err
    assert not err.exists() and not list((checkout.repo / "ign").iterdir())


# every command --------------------------------------------------------------------------------------------------------
def test_every_command_refuses_another_working_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for argv in (["step1", "--run", str(tmp_path), "--gate", "judge", "--err", "e"],
                 ["b1", "--result", "r", "--raw-root", "r", "--design-config", "c", "--err", "e"],
                 ["loop-states", "--raw-root", "r", "--design-config", "c", "--out", "o", "--err", "e"],
                 ["pre-eval", "--sums", "s", "--err", "e"],
                 ["evaluate", "--commit", "0" * 40, "--status-dir", "s", "--", "--primary"],
                 ["post-eval", "--commit", "0" * 40, "--eval-out", "o", "--replicates-dir", "r", *POST_ARGV,
                  "--err", "e"]):
        rc = br.main(argv)
        out = capsys.readouterr()
        assert (rc, out.out) == (2, "") and "run it from this checkout's root folder" in out.err
    assert not list(tmp_path.iterdir())


def test_the_script_run_from_its_checkout_imports_this_checkouts_code(tmp_path):
    """As the operator runs it (``python analysis/b1_real.py``, from the checkout's root): a refusal before any
    record, printed as one fixed line; the module's imports resolve under ``REPO``."""
    p = subprocess.run([sys.executable, str(REPO / "analysis" / "b1_real.py"), "post-eval", "--commit", "x",
                        "--eval-out", "o", "--replicates-dir", "r", *POST_ARGV, "--err", str(tmp_path / "e")],
                       cwd=REPO, capture_output=True, text=True, timeout=300)
    assert (p.returncode, p.stdout, p.stderr) == (2, "", NEEDS_COMMIT)
