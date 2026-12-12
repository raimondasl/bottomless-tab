"""analysis/b1_check.py, the B6 checks' committed script (#158; the researcher's items 1, 3, 4, 6, 7 and 9 of
2026-11-02 on #67, the N100 session's reviews of 2026-11-01 and 2026-11-02, the researcher's answer to section 12's
item 3, and section 14's items 3-6): every command runs only from its own checkout, prints only its listed lines, sends
every failure's text to its --err file, refuses (exit 2) a bad output path before anything is computed, and reads only
the fields it names; the confirmatory run starts only at pre-eval's commit, with no tracked edit outside results/, no
untracked code and every code line true, and post-eval checks the evaluator's recorded commit against pre-eval's. On
synthetic fixtures under tmp_path only: temporary git repositories, hand-written gate run and evaluator folders, a
synthetic luna-grid config with hand-written loop folders, and test_post_freeze's harness records (the fake sandbox).
No record of a real run is read; the only committed files read are code, configs, PREREG.md and, through ``git show``,
the freeze record. Each test runs from ``REPO``'s root folder (``_from_repo``; a test that patches ``REPO`` changes to
the patched folder)."""
from __future__ import annotations

import codecs
import dataclasses
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import b1_check as b1
from analysis import post_freeze as pf
from gates import common
from test_post_freeze import _fixture_settings, _result_files, kit  # noqa: F401 - kit: test_post_freeze's fixture

REPO = Path(__file__).resolve().parents[1]
FROZEN = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
PLANTED_COUNT = 98765  # planted in synthetic files: must never reach stdout or stderr
PLANTED_LOOP = "pool-999-leak-d7"
PLANTED_TIME = "2026-11-01T12:34:56.789012+00:00"
# the rebuilt all-done per-loop list of the committed harness/configs/m2-f1-grid.json (b1_check.rebuilt_states and
# state_lines; recompute, reading only the committed config: uv run python -c "import hashlib; from analysis import
# b1_check as b; print(hashlib.sha256(b.state_lines(b.rebuilt_states(b.DESIGN_CONFIGS, 'm2-f1-grid'))).hexdigest())")
GRID_LIST_SHA256 = "cd1c55f8d4775f6823132af7b5627309560b63415bfcdb3ea9a845d55580b4b4"


@pytest.fixture(autouse=True)
def _from_repo(monkeypatch):
    """Every command refuses unless run from ``REPO``'s root folder: each test starts there (``REPO`` unpatched);
    a test that patches ``REPO`` changes to the patched folder itself."""
    monkeypatch.chdir(b1.REPO)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def never(*a, **k):
    raise AssertionError("the check ran")


def _git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


@pytest.fixture
def git_repo(tmp_path):
    """A temporary repository that ignores ign/, forced/, results/raw/ and *.pkl, with an empty ign/."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / ".gitignore").write_text("ign/\nforced/\nresults/raw/\n*.pkl\n", encoding="utf-8")
    (repo / "ign").mkdir()
    return repo


def _leaks(text: str, *extra: str) -> list[str]:
    """The planted values found in ``text``; a commit or file digest may hold the planted digits by chance, so the
    built-in values are looked for with digests removed, and ``extra`` (some are digests) in the text as it is."""
    bare = re.sub(r"\b[0-9a-f]{40,64}\b", "", text)
    return [s for s in (str(PLANTED_COUNT), PLANTED_LOOP, PLANTED_TIME) if s in bare] + [s for s in extra if s in text]


# b1: the runner of B1's committed check (its eight first tests, as before, now as the b1 command) -------------------
@pytest.fixture
def calls(monkeypatch):
    seen = {}

    def designed(raw_root, run_ids, design_configs, **kw):
        seen["designed"] = (raw_root, run_ids, design_configs, kw)
        return {"edit_keys": [], "strata": {}}

    def keys(paths):
        seen["keys"] = list(paths)
        return [("llm_judge", "loop-a", 3)]

    monkeypatch.setattr(pf, "designed_edit_sets", designed)
    monkeypatch.setattr(pf, "result_keys", keys)
    return seen


def run_main(monkeypatch, tmp_path, capsys, argv=None):
    monkeypatch.setattr(b1, "ignored", lambda p, **k: True)
    err = tmp_path / "b1.err"
    rc = b1.main(argv or ["b1", "--result", str(tmp_path / "r1.jsonl"), "--result", str(tmp_path / "r2.jsonl"),
                          "--err", str(err), "--raw-root", str(tmp_path / "raw")])
    return rc, capsys.readouterr(), err


def incomplete(d, k):
    raise pf.Incomplete("B1: the inputs are not complete: n=200 train_cv: 17 designed edit(s) not carried "
                        f"(e.g. [('{PLANTED_LOOP}', 4)])")


def test_a_pass_prints_only_pass(monkeypatch, tmp_path, capsys, calls):
    monkeypatch.setattr(pf, "check_inputs_complete",
                        lambda d, k: {"passed": True, "rows": 4321, "strata": {"n=200": {"designed_edits": 987}}})
    rc, out, err = run_main(monkeypatch, tmp_path, capsys)
    assert (rc, out.out, out.err) == (0, "B1: pass\n", "")
    assert not err.exists()  # created empty before the check, removed on the pass
    assert calls["keys"] == [tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"]


def test_a_fail_prints_only_fail_and_its_text_goes_to_err(monkeypatch, tmp_path, capsys, calls):
    monkeypatch.setattr(pf, "check_inputs_complete", incomplete)
    rc, out, err = run_main(monkeypatch, tmp_path, capsys)
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    assert err.read_text(encoding="utf-8").startswith("Incomplete: B1: the inputs are not complete: n=200 train_cv: 17")


@pytest.mark.parametrize("exc", [common.Refused("loop-y: 3 loop(s) ran under another data key"),
                                 OSError("no such file"), KeyError("n=2000")])
def test_every_exception_is_a_fail_with_nothing_printed(monkeypatch, tmp_path, capsys, calls, exc):
    def boom(d, k):
        raise exc

    monkeypatch.setattr(pf, "check_inputs_complete", boom)
    rc, out, err = run_main(monkeypatch, tmp_path, capsys)
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    assert err.read_text(encoding="utf-8").startswith(type(exc).__name__ + ":")


def test_an_err_path_outside_a_gitignored_folder_is_refused_before_the_check(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(b1, "check", never)
    monkeypatch.setattr(b1, "ignored", lambda p, **k: False)
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", str(tmp_path / "sub" / "b1.err"),
                  "--raw-root", str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and "gitignored" in out.err and str(tmp_path) not in out.err
    assert not (tmp_path / "sub").exists()  # no folder is made before the check of the path


def test_the_defaults_are_the_grids_run_list_and_design_config(monkeypatch, tmp_path, capsys, calls):
    """The run list and design config have defaults; the raw root is the required --raw-root, passed through."""
    monkeypatch.setattr(pf, "check_inputs_complete", lambda d, k: {"passed": True})
    rc, _, _ = run_main(monkeypatch, tmp_path, capsys)
    raw_root, run_ids, configs, kw = calls["designed"]
    assert rc == 0 and raw_root == tmp_path / "raw" and run_ids == ["m2-f1-grid"] and kw == {}
    assert configs == [b1.REPO / "harness" / "configs" / "m2-f1-grid.json"] and configs[0].is_file()


def test_named_runs_configs_and_raw_root_pass_through(monkeypatch, tmp_path, capsys, calls):
    monkeypatch.setattr(pf, "check_inputs_complete", lambda d, k: {"passed": True})
    cfg = tmp_path / "c.json"
    rc, _, _ = run_main(monkeypatch, tmp_path, capsys, ["b1", "--result", str(tmp_path / "r.jsonl"), "--err",
                                                        str(tmp_path / "b1.err"), "--input-run", "a", "--input-run",
                                                        "b", "--design-config", str(cfg), "--raw-root",
                                                        str(tmp_path)])
    assert rc == 0 and calls["designed"][:3] == (tmp_path, ["a", "b"], [cfg])


# the review's tests: the real ignored(), the real post_freeze functions, an unwritable --err -----------------------
def test_ignored_on_a_temporary_repository(git_repo, tmp_path):
    ign = git_repo / "ign"
    (ign / "deep").mkdir()
    assert b1.ignored(ign) and b1.ignored(ign / "deep") and b1.ignored(ign / "not-made-yet", folder=True)
    assert b1.ignored(ign / "new.err")  # a file not made yet, in the ignored folder
    (git_repo / "kept").mkdir()
    assert not b1.ignored(ign / ".." / "kept") and not b1.ignored(ign / ".." / "kept" / "x.err")  # leaving it by '..'
    assert not b1.ignored(git_repo / "kept", folder=True)
    # a *.pkl file is ignored, but its tracked-or-not folder is not: the output rule checks the folder
    assert b1.ignored(git_repo / "kept" / "x.pkl") and not b1.ignored((git_repo / "kept" / "x.pkl").parent)
    forced = git_repo / "forced"
    forced.mkdir()
    (forced / "t.txt").write_text("tracked\n", encoding="utf-8")
    _git(git_repo, "add", "-f", "forced/t.txt")
    assert not b1.ignored(forced / "t.txt")  # a force-added tracked file inside an ignored folder
    assert not b1.ignored(forced)  # and its folder, which now holds a tracked file
    outside = tmp_path / "plain"
    outside.mkdir()
    assert not b1.ignored(outside) and not b1.ignored(outside / "x.err")  # outside any repository


def test_b1_passes_and_fails_through_the_real_post_freeze_functions(kit, git_repo, tmp_path, monkeypatch, capsys):
    """test_post_freeze's harness records (two done scripted loops on the fake sandbox) and its result files, through
    the real designed_edit_sets, result_keys and check_inputs_complete and the real ignored() (the fixture's loops need
    its loop filter and sample seed, passed to the real designed_edit_sets)."""
    from gate_fakes import SAMPLE_SEED

    s = _fixture_settings()
    real = pf.designed_edit_sets
    monkeypatch.setattr(pf, "designed_edit_sets", partial(real, settings=s, sample_seed=SAMPLE_SEED))
    designed = real(kit.roots.raw, [kit.run_id], [kit.design], settings=s, sample_seed=SAMPLE_SEED)
    base = ["--input-run", kit.run_id, "--design-config", str(kit.design), "--raw-root", str(kit.roots.raw)]

    def run(files, err):
        rc = b1.main(["b1", *[x for f in files for x in ("--result", str(f))], "--err", str(err), *base])
        return rc, capsys.readouterr()

    err = git_repo / "ign" / "pass.err"
    rc, out = run(_result_files(tmp_path / "complete", designed), err)
    assert (rc, out.out, out.err) == (0, "B1: pass\n", "") and not err.exists()
    k0 = designed["strata"]["pooled"]["sample"][0]
    err = git_repo / "ign" / "fail.err"
    rc, out = run(_result_files(tmp_path / "dropped", designed, drop={("occam_B32", *k0)}), err)
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    text = err.read_text(encoding="utf-8")
    assert text.startswith("Incomplete: B1: the inputs are not complete: ") and "occam_B32" in text and k0[0] in text


@pytest.mark.parametrize("name", ["exists.err", "a-folder", "NUL", "nul.txt", "Con", "aux.err.txt", "COM3", "lpt9.log",
                                  "a:b.err"])
def test_an_unwritable_or_reserved_err_is_refused_before_the_check(git_repo, tmp_path, monkeypatch, capsys, name):
    ign = git_repo / "ign"
    (ign / "exists.err").write_text("keep\n", encoding="utf-8")
    (ign / "a-folder").mkdir()
    monkeypatch.setattr(b1, "check", never)
    # the path as text: on Windows, pathlib would read a joined "a:b.err" as a drive
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", f"{ign}{os.sep}{name}", "--raw-root",
                  str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and out.err.startswith("refused: ") and out.err.count("\n") == 1
    assert str(ign) not in out.err and name not in out.err
    assert (ign / "exists.err").read_text(encoding="utf-8") == "keep\n" and (ign / "a-folder").is_dir()


def test_an_err_that_is_a_result_or_the_design_config_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(b1, "ignored", lambda p, **k: True)
    monkeypatch.setattr(b1, "check", never)
    r, c = tmp_path / "r.jsonl", tmp_path / "c.json"
    for argv in (["b1", "--result", str(r), "--err", str(r)],
                 ["b1", "--result", str(tmp_path / "x.jsonl"), "--err", str(c), "--design-config", str(c)],
                 ["b1", "--result", str(tmp_path / "x.jsonl"), "--err", str(b1.DESIGN_CONFIGS[0])]):
        rc = b1.main(argv + ["--raw-root", str(tmp_path / "raw")])
        out = capsys.readouterr()
        assert rc == 2 and out.out == "" and "input files" in out.err
    assert not r.exists() and not c.exists()


def test_a_failed_write_of_the_failure_text_leaks_nothing(monkeypatch, tmp_path, capsys, calls):
    monkeypatch.setattr(b1, "ignored", lambda p, **k: True)
    err = tmp_path / "b1.err"

    def incomplete_and_err_gone(d, k):  # the err file becomes a folder before the text is written
        err.unlink()
        err.mkdir()
        incomplete(d, k)

    monkeypatch.setattr(pf, "check_inputs_complete", incomplete_and_err_gone)
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", str(err), "--raw-root", str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert (rc, out.out, out.err) == (1, "B1: fail\n", "")
    assert b1.check([tmp_path / "r.jsonl"], err) is False and capsys.readouterr() == ("", "")


def test_a_missing_git_refuses_with_exit_2(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(b1, "GIT", "no-such-git-for-b1-check")
    monkeypatch.setattr(b1, "check", never)
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", str(tmp_path / "e" / "b1.err"), "--raw-root",
                  str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and out.err.startswith("refused: git could not be run")
    assert not (tmp_path / "e").exists()


def test_an_unexpected_error_prints_a_fixed_line_and_removes_what_was_made(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(b1, "ignored", lambda p, **k: True)

    def boom(results, err, **kw):
        raise RuntimeError(f"planted {PLANTED_LOOP} {PLANTED_COUNT}")

    monkeypatch.setattr(b1, "check", boom)
    err = tmp_path / "new" / "deeper" / "b1.err"
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", str(err), "--raw-root", str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert (rc, out.out) == (2, "") and not _leaks(out.out + out.err)
    assert out.err == "refused: the command stopped on an unexpected error, whose text is not printed\n"
    assert not (tmp_path / "new").exists()  # the empty file, then the two folders made for it


@pytest.mark.parametrize("module", ["analysis.post_freeze", "gates.evaluate", "bottomless.seeds"])
def test_another_checkouts_code_is_refused(monkeypatch, tmp_path, capsys, module):
    mod = importlib.import_module(module)
    monkeypatch.setattr(mod, "__file__", str(tmp_path / "elsewhere" / Path(*module.split("."))) + ".py")
    monkeypatch.setattr(b1, "check", never)
    rc = b1.main(["b1", "--result", str(tmp_path / "r.jsonl"), "--err", str(tmp_path / "b1.err"), "--raw-root",
                  str(tmp_path / "raw")])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and "not this checkout's code" in out.err and not (tmp_path / "b1.err").exists()


OWN_FOLDER = "refused: run it from this checkout's root folder (the commands' paths are relative); nothing ran\n"


def test_the_script_run_from_another_folder_imports_this_checkouts_code(tmp_path):
    """``python analysis/b1_check.py``: the checkout comes first on sys.path, so analysis, gates and bottomless are
    this checkout's even where the venv's editable .pth names another checkout. Run from another folder, a command
    refuses with the working-folder line; run from the checkout's root, it gets as far as its output rule (a path
    outside any repository is refused there, not as another checkout's code). The command names a synthetic raw root,
    design config and run, so even a regression past the output rule could read only tmp_path."""
    script = REPO / "analysis" / "b1_check.py"
    code = (f"import runpy; runpy.run_path({str(script)!r}); import bottomless.seeds, gates.evaluate; "
            "from analysis import post_freeze; "
            "print(post_freeze.__file__); print(gates.evaluate.__file__); print(bottomless.seeds.__file__)")
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(Path(f).resolve().is_relative_to(REPO) for f in p.stdout.split())
    argv = [sys.executable, str(script), "b1", "--result", str(tmp_path / "r.jsonl"), "--err",
            str(tmp_path / "plain" / "b1.err"), "--raw-root", str(tmp_path / "raw"), "--design-config",
            str(tmp_path / "c.json"), "--input-run", "syn"]
    for cwd, want in ((tmp_path, OWN_FOLDER), (REPO, None)):
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=600,
                           env={**os.environ, "BLL_MACHINE": "n100"})
        assert p.returncode == 2 and p.stdout == "" and p.stderr.startswith("refused: ")
        if want:
            assert p.stderr == want
        else:
            assert "gitignored" in p.stderr and "not this checkout's code" not in p.stderr
        assert not (tmp_path / "plain").exists() and not (tmp_path / "raw").exists()
        assert not (tmp_path / "c.json").exists()


# the constants -----------------------------------------------------------------------------------------------------
def _git_show(rev: str, path: str) -> bytes:
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], capture_output=True)
    if p.returncode != 0:
        pytest.skip(f"git show {rev}:{path} is not available here")
    return p.stdout


@pytest.fixture
def has_git():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")


def test_the_frozen_constants_are_the_freeze_records_and_the_gates_own(has_git):
    from gates import judge, occam, replay
    from harness.runner import RUN_ID_RE

    rec = json.loads(_git_show("HEAD", "results/prereg-freeze/prereg-freeze-record-20261018/record.json"))
    st = rec["settings"]
    assert b1.FROZEN_SETTINGS_SHA256 == {
        "judge": st["gates.judge run"]["settings_sha256"], "occam": st["gates.occam run"]["settings_sha256"],
        "fresh-seed": st["gates.replay run --gate fresh-seed"]["settings_sha256"],
        "train-cv": st["gates.replay run --gate train-cv"]["settings_sha256"]}
    assert b1.FROZEN_PREREG_SHA256 == FROZEN == pf.FROZEN_PREREG_SHA256
    assert b1.FROZEN_SETTINGS_SHA256["occam"] == pf.OCCAM_SETTINGS_SHA256
    assert rec["analysis"]["sha256"] == b1.FROZEN_ANALYSIS_SHA256
    # the gates' own names, and the committed settings files' (and the replays' defaults') settings_hash
    assert (judge.GATE, occam.GATE, *replay.GATES) == tuple(b1.FROZEN_SETTINGS_SHA256)
    assert set(b1.SAMPLED) == {occam.GATE, *replay.GATES} and set(b1.SETTINGS_ONLY) == set(replay.GATES)
    cfg = REPO / "harness" / "configs" / "gates"
    js = json.loads((cfg / "m2-judge-settings.json").read_text(encoding="utf-8"))
    oc = json.loads((cfg / "m2-occam-settings.json").read_text(encoding="utf-8"))
    assert common.settings_hash(judge.settings_from_json(js)) == b1.FROZEN_SETTINGS_SHA256["judge"]
    assert common.settings_hash(occam.settings_from_json(oc)) == b1.FROZEN_SETTINGS_SHA256["occam"]
    for g in replay.GATES:
        assert common.settings_hash(replay.settings_from_json(g, None)) == b1.FROZEN_SETTINGS_SHA256[g]
    assert b1.SAFE_ID.pattern == RUN_ID_RE.pattern
    assert list(b1.STATE_FIELDS) == [f.name for f in dataclasses.fields(pf.LoopState) if f.name != "runs"]


def test_each_code_constant_is_its_files_sha256_at_the_code_commit(has_git):
    every = {**b1.GATES_SHA256, **b1.POST_FREEZE_SHA256, **b1.FROZEN_ANALYSIS_SHA256, **b1.PREREG_FILE_SHA256,
             **b1.GRID_CONFIG_SHA256}
    assert len(every) == 18
    for path, want in every.items():
        assert sha(_git_show(b1.CODE_COMMIT, path)) == want, path
    names = subprocess.run(["git", "-C", str(REPO), "ls-tree", "--name-only", b1.CODE_COMMIT, "gates/"],
                           capture_output=True, text=True, check=True).stdout.split()
    assert sorted(n for n in names if n.endswith(".py")) == sorted(b1.GATES_SHA256)
    tree = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{b1.CODE_COMMIT}:gates"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert tree == b1.GATES_TREE
    assert set(b1.PINNED) == {"gates", "analysis/b1_check.py", *(k for k in every if not k.startswith("gates/"))}


# step1 ---------------------------------------------------------------------------------------------------------------
GATE_RUNS = {"judge": "m2-judge", "occam": "m2-occam", "fresh-seed": "m2-fresh-seed", "train-cv": "m2-train-cv"}
STEP1_NAMES = ("nothing pending", "frozen PREREG in decisions", "frozen settings in decisions", "gate name", "run id",
               "no sampled loop not done or not started", "source runs exactly m2-f1-grid",
               "frozen PREREG in every session", "frozen settings in every session")


def _gate_run(root: Path, gate: str, *, run_id=None, pending=0, prereg=FROZEN, settings=None, not_done=(),
              not_started=(), source_runs=("m2-f1-grid",), sessions=(None,), decisions_gate=None) -> Path:
    """A decided gate run as the gates write it: meta.json through ``common.GateRun`` (one session per entry of
    ``sessions``, each the settings sha256 it records, None: ``settings``) and decisions.meta.json through
    ``common.write_decisions``, with planted counts, times and a loop id."""
    run_id = run_id or GATE_RUNS[gate]
    settings = settings or b1.FROZEN_SETTINGS_SHA256[gate]
    run = common.GateRun(root, run_id, gate, {"gate": gate, "settings": {"planted": PLANTED_COUNT},
                                              "source_runs": list(source_runs), "source_root": PLANTED_LOOP})
    for ss in sessions:
        run.start({"prereg_sha256": prereg, "settings_sha256": ss or settings, "edits": PLANTED_COUNT,
                   "units": PLANTED_COUNT, "loop_sample_status": {"not_done": [PLANTED_LOOP]}})
        run.finish("completed", planted_utc=PLANTED_TIME)
    if not sessions:
        run.dir.mkdir(parents=True, exist_ok=True)
        (run.dir / "meta.json").write_text(json.dumps({"gate": gate, "run_id": run_id, "sessions": [], "params": {
            "source_runs": list(source_runs)}}), encoding="utf-8")
    info = {"gate": decisions_gate or gate, "run_id": run_id, "pending": pending, "prereg_sha256": prereg,
            "settings_sha256": settings, "planted_utc": PLANTED_TIME}
    if gate in b1.SAMPLED:
        info["loop_sample"] = {"sampled": PLANTED_COUNT, "done": PLANTED_COUNT, "not_done": list(not_done),
                               "not_started": list(not_started)}
    common.write_decisions(run.dir, [], [], info)
    return run.dir


SETTINGS_LINES = ("frozen settings in decisions", "frozen settings in every session")


def _step1_lines(run_id: str, gate: str, false=()) -> list[str]:
    """step1's lines for one run: the replays' two settings lines alone (section 11's item 1 approved only the
    settings check for them), the judge's eight (it records no loop sample) and Occam's nine."""
    if gate in ("fresh-seed", "train-cv"):
        names = SETTINGS_LINES
    else:
        names = [n for n in STEP1_NAMES if gate == "occam" or n != "no sampled loop not done or not started"]
    return [f"{run_id}: {n}: {'false' if n in false else 'true'}" for n in names]


def test_step1_is_true_on_four_decided_runs_and_prints_nothing_else(git_repo, tmp_path, capsys):
    root = tmp_path / "gates"
    argv = ["step1"]
    for g in GATE_RUNS:
        argv += ["--run", str(_gate_run(root, g)), "--gate", g]
    err = git_repo / "ign" / "step1.err"
    rc = b1.main(argv + ["--err", str(err)])
    out = capsys.readouterr()
    want = [line for g, rid in GATE_RUNS.items() for line in _step1_lines(rid, g)] + ["step1: pass"]
    assert (rc, out.out, out.err) == (0, "".join(f"{line}\n" for line in want), "")
    started = json.loads((root / "m2-occam" / "meta.json").read_text(encoding="utf-8"))["sessions"][0]["started_utc"]
    assert not _leaks(out.out + out.err, started) and not err.exists()
    assert len(want) - 1 == 8 + 9 + 2 + 2  # the judge records no loop sample; the replays get the settings lines


def test_step1_names_each_false_and_reads_no_planted_value(git_repo, tmp_path, capsys):
    root = tmp_path / "gates"
    runs = {"judge": _gate_run(root, "judge", source_runs=("m2-f1-grid", "m2-controls"), prereg="0" * 64),
            "occam": _gate_run(root, "occam", pending=3, not_done=[PLANTED_LOOP], sessions=(None, "1" * 64)),
            "fresh-seed": _gate_run(root, "fresh-seed", settings=b1.FROZEN_SETTINGS_SHA256["train-cv"],
                                    not_started=[PLANTED_LOOP], decisions_gate="train-cv"),
            "train-cv": _gate_run(root, "train-cv", sessions=())}
    (runs["train-cv"] / "decisions.meta.json").unlink()  # its one decisions check raises
    argv = ["step1"]
    for g, d in runs.items():
        argv += ["--run", str(d), "--gate", g]
    err = git_repo / "ign" / "step1.err"
    rc = b1.main(argv + ["--err", str(err)])
    out = capsys.readouterr()
    want = (_step1_lines("m2-judge", "judge", {"frozen PREREG in decisions", "source runs exactly m2-f1-grid",
                                               "frozen PREREG in every session"})
            + _step1_lines("m2-occam", "occam", {"nothing pending", "no sampled loop not done or not started",
                                                 "frozen settings in every session"})
            + _step1_lines("m2-fresh-seed", "fresh-seed", set(SETTINGS_LINES))  # its gate name, sample: not read
            + _step1_lines("m2-train-cv", "train-cv", set(SETTINGS_LINES))
            + ["step1: fail"])
    assert (rc, out.out, out.err) == (1, "".join(f"{line}\n" for line in want), "")
    assert not _leaks(out.out + out.err)
    text = err.read_text(encoding="utf-8")  # only the exceptions' texts: the missing file, once
    assert text.count("FileNotFoundError") == 1
    assert text.splitlines()[0].startswith("m2-train-cv frozen settings in decisions: ")
    assert PLANTED_LOOP not in text


def test_step1_checks_only_the_settings_of_the_replays(git_repo, tmp_path, capsys):
    """fresh-seed and train-cv print exactly their two settings lines: a false planted in every field only the wider
    check reads (pending, the PREREG, the gate name, the run id, the loop sample, the source runs) changes nothing,
    and the settings lines still go false on a wrong settings sha256, in decisions or in a session."""
    root, err = tmp_path / "gates", git_repo / "ign" / "step1.err"

    def step1(runs) -> tuple[int, str]:
        argv = ["step1", *[x for d, g in runs for x in ("--run", str(d), "--gate", g)], "--err", str(err)]
        rc = b1.main(argv)
        out = capsys.readouterr()
        assert out.err == "" and not err.exists() and not _leaks(out.out)
        return rc, out.out

    planted = {}
    for g in b1.SETTINGS_ONLY:
        d = _gate_run(root / "planted", g, pending=3, prereg="0" * 64, not_done=[PLANTED_LOOP],
                      not_started=[PLANTED_LOOP], source_runs=("m2-f1-grid", "m2-controls"), decisions_gate="judge")
        dm = json.loads((d / "decisions.meta.json").read_text(encoding="utf-8"))
        (d / "decisions.meta.json").write_text(json.dumps({**dm, "run_id": "m2-other"}), encoding="utf-8")
        planted[g] = d
    rc, out = step1([(d, g) for g, d in planted.items()])
    want = [*_step1_lines("m2-fresh-seed", "fresh-seed"), *_step1_lines("m2-train-cv", "train-cv"), "step1: pass"]
    assert (rc, out) == (0, "".join(f"{line}\n" for line in want))
    assert want[:2] == [f"m2-fresh-seed: {n}: true" for n in SETTINGS_LINES]
    wrong = {"fresh-seed": _gate_run(root / "wrong", "fresh-seed", settings=b1.FROZEN_SETTINGS_SHA256["judge"]),
             "train-cv": _gate_run(root / "wrong", "train-cv", sessions=(None, "1" * 64))}
    rc, out = step1([(d, g) for g, d in wrong.items()])
    want = [*_step1_lines("m2-fresh-seed", "fresh-seed", set(SETTINGS_LINES)),
            *_step1_lines("m2-train-cv", "train-cv", {"frozen settings in every session"}), "step1: fail"]
    assert (rc, out) == (1, "".join(f"{line}\n" for line in want))


@pytest.mark.parametrize("argv, why", [
    (["--run", "{d}", "--gate", "llm_judge"], "--gate"),
    (["--run", "{d}", "--run", "{d}", "--gate", "judge"], "each --run"),
    (["--gate", "judge"], "each --run"),
    (["--run", "{bad}", "--gate", "judge"], "not a run id"),
    (["--run", "{d}", "--gate", "judge", "--run", "{d}", "--gate", "occam"], "named twice"),
])
def test_step1_refusals(git_repo, tmp_path, capsys, argv, why):
    d = _gate_run(tmp_path / "gates", "judge")
    bad = tmp_path / "gates" / "a bad name"
    shutil.copytree(d, bad)
    err = git_repo / "ign" / "step1.err"
    rc = b1.main(["step1", *[a.format(d=d, bad=bad) for a in argv], "--err", str(err)])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and why in out.err and not err.exists()


def test_step1_refuses_an_err_outside_an_ignored_folder(tmp_path, capsys, has_git):
    d = _gate_run(tmp_path / "gates", "judge")
    rc = b1.main(["step1", "--run", str(d), "--gate", "judge", "--err", str(d / "step1.err")])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and "gitignored" in out.err and not (d / "step1.err").exists()


# loop-states -------------------------------------------------------------------------------------------------------
def test_the_committed_grid_configs_rebuilt_list_is_360_loops_all_done_with_a_pinned_sha256():
    from bottomless.draws import N_DRAWS

    rows = b1.rebuilt_states(b1.DESIGN_CONFIGS, "m2-f1-grid")
    assert sha(b1.DESIGN_CONFIGS[0].read_bytes()) == b1.GRID_CONFIG_SHA256["harness/configs/m2-f1-grid.json"]
    assert len(rows) == 360 == b1.GRID_LOOPS and len({r["loop_id"] for r in rows}) == 360
    assert all(r["state"] == "done" and r["run_id"] == "m2-f1-grid" and r["namespace"] == "main" for r in rows)
    assert [r["loop_id"] for r in rows] == sorted(r["loop_id"] for r in rows)
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["instance_id"], r["n"]), []).append((r["draw"], r["in_sample"]))
    assert len(cells) == 36 and all(sorted(d for d, _ in c) == list(range(N_DRAWS["main"])) for c in cells.values())
    assert all(sum(s for _, s in c) == 5 for c in cells.values())  # 5 of the 10 draws in each (instance, n)
    data = b1.state_lines(rows)
    assert data.count(b"\n") == 360 and b"\r" not in data and data.endswith(b"\n")
    first = json.loads(data.splitlines()[0])
    assert list(first) == sorted(b1.STATE_FIELDS) and data.splitlines()[0] == json.dumps(
        first, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert sha(data) == GRID_LIST_SHA256
    assert _independent_list(json.loads(b1.DESIGN_CONFIGS[0].read_text(encoding="utf-8"))) == data


def _independent_list(cfg: dict) -> bytes:
    """A second implementation of the all-done list, from the config's JSON alone: loop ids as
    ``harness.config.LoopSpec.loop_id`` writes them, and the loop sample by ``gates.common.loop_sample``'s documented
    rule (per (instance, n), the draws ranked by sha256(seed | instance | n | draw), the first half taken, one more for
    an odd count when the cell's own hash is odd)."""
    rank = lambda *parts: sha("|".join(["bottomless-gates-loop-sample-v1", *map(str, parts)]).encode("utf-8"))  # noqa
    rows = []
    for g in cfg["groups"]:
        for inst in g["instances"]:
            for n in g["n_val"]:
                ranked = sorted(g["draws"], key=lambda d: rank(inst, n, d))
                chosen = set(ranked[:len(ranked) // 2 + (len(ranked) % 2 and int(rank("cell", inst, n)[-1], 16) % 2)])
                rows += [{"loop_id": f"{cfg['namespace']}-{inst}-d{d}-n{n}-{arm}-{cfg['disclosure']}-K{cfg['K']}-"
                                     f"{cfg['proposer']['label']}", "run_id": "m2-f1-grid", "instance_id": inst,
                          "namespace": cfg["namespace"], "draw": d, "n": n, "in_sample": d in chosen, "state": "done"}
                         for d in g["draws"] for arm in cfg["arms"]]
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in sorted(rows, key=lambda r: r["loop_id"])).encode("utf-8")


@pytest.fixture
def syn_grid(tmp_path):
    """A synthetic luna-grid config (the committed grid's settings: F1, D1, K = 100, gpt-6-luna; the pilot namespace's
    two draws of two instances at the grid's three n: 12 loops) and a raw root holding every one of its loops, done,
    in a run named m2-f1-grid (hand-written spec.json, loop.json and an empty proposals.jsonl each)."""
    from harness import config

    d = json.loads((REPO / "harness" / "configs" / "m2-f1-grid.json").read_text(encoding="utf-8"))
    d.pop("comment")
    d["namespace"] = "pilot"
    d["groups"] = [{**d["groups"][0], "experiment": "syn", "instances": ["syn-a", "syn-b"], "draws": [0, 1]}]
    cfg = tmp_path / "design" / "syn-grid.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(d), encoding="utf-8")
    raw = tmp_path / "raw"
    loops = []
    for spec in config.load_config(cfg).loops:
        ld = raw / "m2-f1-grid" / "loops" / spec.loop_id
        ld.mkdir(parents=True)
        (ld / "spec.json").write_text(json.dumps(spec.to_json()), encoding="utf-8")
        (ld / "loop.json").write_text(json.dumps({"done": True, "planted": PLANTED_COUNT}), encoding="utf-8")
        (ld / "proposals.jsonl").write_text("", encoding="utf-8")
        loops.append(spec.loop_id)
    return SimpleNamespace(config=cfg, raw=raw, loops=sorted(loops))


def _loop_states(git_repo, syn_grid, monkeypatch, capsys, grid_loops=12):
    """loop-states on the synthetic grid: only the length check is patched (``GRID_LOOPS``, 12 here); the printed
    lines are the command's own fixed text."""
    monkeypatch.setattr(b1, "DESIGN_CONFIGS", (syn_grid.config,))
    monkeypatch.setattr(b1, "GRID_LOOPS", grid_loops)
    out, err = git_repo / "ign" / "loops.jsonl", git_repo / "ign" / "loops.err"
    rc = b1.main(["loop-states", "--out", str(out), "--err", str(err), "--raw-root", str(syn_grid.raw)])
    return rc, capsys.readouterr(), out, err


def test_loop_states_prints_fixed_lines():
    assert b1.LOOP_STATES_HEAD == "all 360 done in m2-f1-grid" == f"all {b1.GRID_LOOPS} done in {b1.INPUT_RUNS[0]}"


def test_loop_states_all_done_prints_exactly_the_two_lines(git_repo, syn_grid, monkeypatch, capsys):
    rc, o, out, err = _loop_states(git_repo, syn_grid, monkeypatch, capsys)
    data = out.read_bytes()
    assert (rc, o.out, o.err) == (0, f"all 360 done in m2-f1-grid: true\nper-loop list sha256: {sha(data)}\n", "")
    assert data == b1.state_lines(b1.rebuilt_states([syn_grid.config], "m2-f1-grid")) and not err.exists()
    assert data == _independent_list(json.loads(syn_grid.config.read_text(encoding="utf-8")))
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    assert [r["loop_id"] for r in rows] == syn_grid.loops and all(set(r) == set(b1.STATE_FIELDS) for r in rows)
    assert all(r["state"] == "done" and r["run_id"] == "m2-f1-grid" for r in rows)
    assert sum(r["in_sample"] for r in rows) == 6  # one of the two draws in each (instance, n)
    assert not _leaks(o.out, *syn_grid.loops)


@pytest.mark.parametrize("how", ["not done", "not started"])
def test_loop_states_a_loop_not_done_or_not_started_prints_only_false(git_repo, syn_grid, monkeypatch, capsys, how):
    victim = syn_grid.loops[3]
    ld = syn_grid.raw / "m2-f1-grid" / "loops" / victim
    if how == "not done":
        (ld / "loop.json").write_text(json.dumps({"done": False}), encoding="utf-8")
    else:
        shutil.rmtree(ld)
    rc, o, out, err = _loop_states(git_repo, syn_grid, monkeypatch, capsys)
    assert (rc, o.out, o.err) == (1, "all 360 done in m2-f1-grid: false\n", "") and not err.exists()
    rows = {r["loop_id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert rows[victim]["state"] == how and len(rows) == 12  # the record keeps every loop's state
    assert not _leaks(o.out + o.err, *syn_grid.loops)


def test_loop_states_records_an_exception_as_false_and_refuses_a_grid_of_another_size(git_repo, syn_grid, monkeypatch,
                                                                                      capsys):
    (syn_grid.raw / "m2-f1-grid" / "loops" / syn_grid.loops[0] / "proposals.jsonl").write_text(
        "{not json\n", encoding="utf-8")
    rc, o, out, err = _loop_states(git_repo, syn_grid, monkeypatch, capsys)
    assert (rc, o.out, o.err) == (1, "all 360 done in m2-f1-grid: false\n", "")
    assert not out.exists() and "RecordsDamaged" in err.read_text(encoding="utf-8")
    err.unlink()
    monkeypatch.setattr(pf, "designed_edit_sets", never)
    rc, o, out, err = _loop_states(git_repo, syn_grid, monkeypatch, capsys, grid_loops=360)
    assert (rc, o.out) == (2, "")
    assert o.err == "refused: the committed config's grid is not 360 loops; no record was read\n"
    assert not out.exists() and not err.exists()


# pre-eval ------------------------------------------------------------------------------------------------------------
CODE = {"gates/__init__.py": b"# g0\n", "gates/evaluate.py": b"# g1\n", "analysis/post_freeze.py": b"# pf\n",
        "analysis/inference.py": b"# a1\n", "analysis/mixed_model.py": b"# a2\n", "analysis/loop_summary.py": b"# a3\n",
        "analysis/loop_replay.py": b"# a4\n", "PREREG.md": b"# prereg\n", "harness/configs/m2-f1-grid.json": b"{}\n"}
# the B6 entry's --sums files, relative to the checkout, and the labels pre-eval prints for them
ENTRY_SUMS = {"m2-judge": "results/raw/g2-285h/decide-judge/hold/SHA256SUMS",
              "m2-occam": "results/raw/g2-285h/decide-occam/hold/SHA256SUMS"}
JUDGE_SUMS = "decide outputs equal their local hashes (decide-judge)"
OCCAM_SUMS = "decide outputs equal their local hashes (decide-occam)"
CODE_LINES = ("gates/*.py equal the entry's sha256", "analysis/post_freeze.py equals the entry's sha256",
              "the four frozen analysis files equal the entry's sha256", "PREREG.md equals the entry's sha256",
              "harness/configs/m2-f1-grid.json equals the entry's sha256")
UNMODIFIED = "those paths unmodified against HEAD, no untracked file in gates/"


def _code_lines(tree: str) -> list[str]:
    """pre-eval's (c) lines, which post-eval prints too, in their order."""
    return [*CODE_LINES, f"gates/ tree at HEAD is {tree}", UNMODIFIED]


def _frozen_inputs(repo: Path) -> None:
    """A synthetic file where harness.gitstate looks for its frozen run input
    (results/delta/delta-floor-20261004/delta_floor.csv), so that ``git_state`` finds it tracked once committed."""
    from harness.gitstate import FROZEN_INPUTS

    for rel in FROZEN_INPUTS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"synthetic\n")


def _make_checkout(repo: Path, monkeypatch, copy_bytes: dict[str, bytes] | None = None) -> SimpleNamespace:
    """A temporary checkout as ``REPO`` and the working folder: synthetic pinned files committed (the constants are
    their sha256) with a synthetic frozen run input (``_frozen_inputs``, so its git state is clean), the five copies
    under results/raw/gates-eval/m2-eval-scm/inputs/ (``copy_bytes``, or planted rows), two decide outputs per gate
    run and their sha256sum files where the entry keeps them (results/raw/g2-285h/decide-judge/hold/SHA256SUMS and
    decide-occam's: one with relative paths and '*', one with absolute paths and two spaces)."""
    for rel, data in CODE.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(data)
    _frozen_inputs(repo)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "pinned")
    monkeypatch.setattr(b1, "REPO", repo)
    monkeypatch.setattr(b1, "_own_code", lambda: None)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(b1, "GATES_SHA256", {k: sha(v) for k, v in CODE.items() if k.startswith("gates/")})
    for name, keys in (("POST_FREEZE_SHA256", ["analysis/post_freeze.py"]), ("PREREG_FILE_SHA256", ["PREREG.md"]),
                       ("FROZEN_ANALYSIS_SHA256", list(b1.FROZEN_ANALYSIS_SHA256)),
                       ("GRID_CONFIG_SHA256", ["harness/configs/m2-f1-grid.json"])):
        monkeypatch.setattr(b1, name, {k: sha(CODE[k]) for k in keys})
    tree = _git(repo, "rev-parse", "HEAD:gates").stdout.decode().strip()
    monkeypatch.setattr(b1, "GATES_TREE", tree)
    copies = {}
    for rel in b1.COPIES_SHA256:
        p = repo / "results" / "raw" / "gates-eval" / "m2-eval-scm" / "inputs" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(copy_bytes[rel] if copy_bytes else (json.dumps(
            {"planted": PLANTED_COUNT, "loop_id": PLANTED_LOOP, "copy": rel}) + "\n").encode("utf-8"))
        copies[rel] = sha(p.read_bytes())
    monkeypatch.setattr(b1, "COPIES_SHA256", copies)
    sums = []
    for run, star in (("m2-judge", True), ("m2-occam", False)):
        lines = []
        for name in ("decisions.jsonl", "results.jsonl"):
            p = repo / "results" / "raw" / "gates" / run / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{run} {name} {PLANTED_COUNT}\n", encoding="utf-8")
            where = f"*results/raw/gates/{run}/{name}" if star else f" {p}"
            lines.append(f"{sha(p.read_bytes())} {where}\n")
        s = repo / ENTRY_SUMS[run]
        s.parent.mkdir(parents=True, exist_ok=True)
        s.write_text("".join(lines), encoding="utf-8")
        sums.append(s)
    head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    return SimpleNamespace(repo=repo, sums=sums, seen=[], head=head, tree=tree)


@pytest.fixture
def checkout(git_repo, monkeypatch):
    """``_make_checkout``'s, with B1's check recorded, not run."""
    ck = _make_checkout(git_repo, monkeypatch)

    def b1_check(results, err, **kw):
        ck.seen.append((list(results), err, kw))
        return True

    monkeypatch.setattr(b1, "check", b1_check)
    return ck


def _pre_eval(ck, capsys):
    err, b1_err = ck.repo / "ign" / "pre.err", ck.repo / "ign" / "pre-b1.err"
    argv = ["pre-eval", *[x for s in ck.sums for x in ("--sums", str(s))], "--err", str(err), "--b1-err", str(b1_err)]
    return b1.main(argv), capsys.readouterr(), err, b1_err


def _pre_eval_lines(ck, false=(), b1_ok=True) -> str:
    names = [JUDGE_SUMS, OCCAM_SUMS, "the five input copies equal the entry's sha256", *_code_lines(ck.tree)]
    ok = not false and b1_ok
    return "".join([f"{n}: {'false' if n in false else 'true'}\n" for n in names] + [
        f"commit: {ck.head}\n", f"B1 on the copies: {'pass' if b1_ok else 'fail'}\n",
        f"pre-eval: {'pass' if ok else 'fail'}\n"])


def test_pre_eval_passes_and_prints_no_local_hash(checkout, capsys):
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out, o.err) == (0, _pre_eval_lines(checkout), "")
    local = [line.split()[0] for s in checkout.sums for line in s.read_text(encoding="utf-8").splitlines()]
    assert len(local) == 4 and not any(h in o.out for h in local) and not _leaks(o.out)
    copies = checkout.repo / "results" / "raw" / "gates-eval" / "m2-eval-scm" / "inputs"
    (results, e, kw), = checkout.seen  # B1 once, by b1's code path with its defaults, on the four results.jsonl copies
    assert results == [copies / r for r in ("m2-judge/results.jsonl", "m2-occam/results.jsonl",
                                            "m2-fresh-seed/results.jsonl", "m2-train-cv/results.jsonl")]
    assert e == b1_err and kw == {} and not err.exists() and not b1_err.exists()


def test_pre_eval_names_each_false_group(checkout, capsys, monkeypatch):
    repo = checkout.repo
    (repo / "results" / "raw" / "gates" / "m2-occam" / "results.jsonl").write_text("changed\n", encoding="utf-8")
    (repo / "results" / "raw" / "gates-eval" / "m2-eval-scm" / "inputs" / "m2-occam" / "decisions.jsonl").write_text(
        "changed\n", encoding="utf-8")
    (repo / "gates" / "evaluate.py").write_bytes(b"# changed\n")
    (repo / "PREREG.md").write_bytes(b"# changed\n")
    monkeypatch.setattr(b1, "check", lambda results, err, **kw: False)
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    false = {OCCAM_SUMS, "the five input copies equal the entry's sha256", "gates/*.py equal the entry's sha256",
             "PREREG.md equals the entry's sha256", UNMODIFIED}
    assert (rc, o.out, o.err) == (1, _pre_eval_lines(checkout, false, b1_ok=False), "")
    assert not err.exists()  # every false here is a value, not an exception


def test_pre_eval_an_untracked_gates_file_and_a_missing_listed_file(checkout, capsys):
    repo = checkout.repo
    (repo / "gates" / "extra.py").write_bytes(b"# untracked\n")
    (repo / "results" / "raw" / "gates" / "m2-judge" / "decisions.jsonl").unlink()
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    false = {JUDGE_SUMS, "gates/*.py equal the entry's sha256", UNMODIFIED}
    assert (rc, o.out, o.err) == (1, _pre_eval_lines(checkout, false), "")
    text = err.read_text(encoding="utf-8")
    assert "FileNotFoundError" in text and not _leaks(o.out + o.err)


def _occam_outputs(ck) -> list[Path]:
    return [ck.repo / "results" / "raw" / "gates" / "m2-occam" / n for n in ("decisions.jsonl", "results.jsonl")]


def _sums_bytes(ck, form: str) -> bytes:
    """m2-occam's sha256sum file in one of the forms the 285H's tools write."""
    files = _occam_outputs(ck)
    if form == "escaped":  # Git Bash's sha256sum on a Windows path: '\' first, each '\' of the path doubled
        return "".join(f"\\{sha(p.read_bytes())} *{str(p).replace(chr(92), chr(92) * 2)}\n" for p in files).encode()
    text = "".join(f"{sha(p.read_bytes()).upper() if form == 'upper' else sha(p.read_bytes())}  {p}\r\n"
                   if form in ("crlf", "upper", "bom", "utf16") else f"{sha(p.read_bytes())}  {p}\n" for p in files)
    if form == "bom":
        return codecs.BOM_UTF8 + text.encode("utf-8")
    if form == "utf16":
        return text.encode("utf-16")  # a BOM first, as PowerShell 5.1's Out-File writes
    return text.encode("utf-8")


@pytest.mark.parametrize("form", ["bom", "utf16", "escaped", "upper", "crlf", "blank lines"])
def test_pre_eval_reads_the_sums_forms_the_tools_write(checkout, capsys, form):
    data = _sums_bytes(checkout, form)
    if form == "blank lines":
        data = b"\n  \n" + data.replace(b"\n", b"\n\n")
    checkout.sums[1].write_bytes(data)
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out, o.err) == (0, _pre_eval_lines(checkout), "") and not err.exists()
    (_occam_outputs(checkout)[1]).write_text("changed\n", encoding="utf-8")
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out, o.err) == (1, _pre_eval_lines(checkout, {OCCAM_SUMS}), "")


SUMS_FORM = ("refused: a --sums file is not sha256sum's lines ('<sha256>  <path>', '<sha256> *<path>' or their "
             "escaped form) in UTF-8 or UTF-16 with a BOM; nothing ran\n")
ROOTED = ("refused: a --sums path is rooted with no drive (an MSYS path such as /c/...: write C:/...) or has a drive "
          "and no root; nothing ran\n")


@pytest.mark.parametrize("case, why", [
    ("a bad line", SUMS_FORM), ("a bad escape", SUMS_FORM), ("a short hash", SUMS_FORM), ("not utf-8", SUMS_FORM),
    ("empty", "refused: a --sums file lists no file; nothing ran\n"),
    ("missing", "refused: a --sums file cannot be read; nothing ran\n"),
    pytest.param("msys", ROOTED, marks=pytest.mark.skipif(os.name != "nt", reason="a Windows path rule")),
    pytest.param("drive-relative", ROOTED, marks=pytest.mark.skipif(os.name != "nt", reason="a Windows path rule")),
])
def test_pre_eval_refuses_a_sums_file_in_another_form_before_any_sha256(checkout, capsys, monkeypatch, case, why):
    monkeypatch.setattr(b1, "_sha_file", never)
    good = checkout.sums[1].read_text(encoding="utf-8")
    h = good.split()[0]
    p = _occam_outputs(checkout)[0]
    data = {"a bad line": (good + "not a sha256 line\n").encode(), "a bad escape": f"\\{h}  a\\tb\n".encode(),
            "a short hash": f"{h[:-1]}  {p}\n".encode(), "not utf-8": good.encode() + b"\xff\xfe\xfd\n",
            "empty": b"\n\n", "msys": f"{h}  /c/{p.relative_to(p.anchor).as_posix()}\n".encode(),
            "drive-relative": f"{h}  {p.drive}{p.relative_to(p.anchor)}\n".encode()}.get(case)
    if data is None:
        checkout.sums[1].unlink()
    else:
        checkout.sums[1].write_bytes(data)
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out, o.err) == (2, "", why) and h not in o.err
    assert not err.exists() and not b1_err.exists() and not checkout.seen


def test_pre_eval_refuses_a_sums_folder_name_that_is_not_a_run_id(checkout, capsys):
    odd = checkout.repo / "results" / "raw" / "g2-285h" / "a name" / "hold" / "SHA256SUMS"  # its label: "a name"
    odd.parent.mkdir(parents=True)
    shutil.copy(checkout.sums[0], odd)
    checkout.sums[0] = odd
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out) == (2, "") and "folder name" in o.err and not err.exists() and not checkout.seen


def test_pre_eval_labels_the_entrys_sums_files_by_their_decide_folders(checkout, capsys):
    """The entry's --sums paths, .../decide-judge/hold/SHA256SUMS and .../decide-occam/hold/SHA256SUMS, print as
    decide-judge and decide-occam, so a false can be traced to its decide; 'hold' is skipped in any case, and the
    nearest other folder is the label."""
    assert [p.relative_to(checkout.repo).as_posix() for p in checkout.sums] == list(ENTRY_SUMS.values())
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert rc == 0 and o.out.splitlines()[:2] == [f"{JUDGE_SUMS}: true", f"{OCCAM_SUMS}: true"]
    assert "(hold)" not in o.out
    r = checkout.repo
    assert b1.sums_label(r / "a" / "decide-occam" / "HOLD" / "Hold" / "SHA256SUMS") == "decide-occam"
    assert b1.sums_label(r / "decide-judge" / "SHA256SUMS") == "decide-judge"  # no hold folder: the parent
    assert b1.sums_label(r / "hold-x" / "hold" / "SHA256SUMS") == "hold-x"


@pytest.mark.parametrize("other", [
    "results/raw/g2-285h/again/decide-judge/hold/SHA256SUMS", "results/raw/g2-285h/decide-judge/SHA256SUMS",
    pytest.param("results/raw/g2-285h/again/DECIDE-JUDGE/hold/SHA256SUMS",  # one label under normcase only
                 marks=pytest.mark.skipif(os.name != "nt", reason="normcase folds case on Windows only")),
])
def test_pre_eval_refuses_two_sums_files_with_one_label_before_any_sha256(checkout, capsys, monkeypatch, other):
    monkeypatch.setattr(b1, "_sha_file", never)
    twin = checkout.repo / other
    twin.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(checkout.sums[0], twin)
    checkout.sums[1] = twin  # two files, both labelled decide-judge (os.path.normcase)
    rc, o, err, b1_err = _pre_eval(checkout, capsys)
    assert (rc, o.out) == (2, "")
    assert o.err == ("refused: two --sums files have one folder name (their nearest folder not named hold); nothing "
                     "ran\n")
    assert not err.exists() and not b1_err.exists() and not checkout.seen


def test_a_refusal_on_a_later_output_removes_the_folder_made_for_an_earlier_one(checkout, capsys):
    ign = checkout.repo / "ign"
    (ign / "exists.err").write_text("keep\n", encoding="utf-8")
    err = ign / "new1" / "deep" / "pre.err"  # vetted, then made with its two folders; then --b1-err is refused
    argv = ["pre-eval", *[x for s in checkout.sums for x in ("--sums", str(s))], "--err", str(err), "--b1-err",
            str(ign / "exists.err")]
    rc = b1.main(argv)
    o = capsys.readouterr()
    assert (rc, o.out, o.err) == (2, "", "refused: an output path exists already or cannot be created; nothing ran\n")
    assert not (ign / "new1").exists() and (ign / "exists.err").read_text(encoding="utf-8") == "keep\n"
    assert not checkout.seen


def test_pre_eval_runs_the_real_b1_check_on_the_copies(kit, git_repo, tmp_path, monkeypatch, capsys):
    """pre-eval's (d) through b1's real code path (``check`` with its defaults, the real post_freeze functions) on
    copies holding test_post_freeze's result rows (its harness records; the defaults patched to the fixture's run,
    design config and raw root): a pass, then a dropped row, whose text goes to --b1-err only."""
    from gate_fakes import SAMPLE_SEED
    from gates import evaluate as gev

    s = _fixture_settings()
    real = pf.designed_edit_sets
    designed = real(kit.roots.raw, [kit.run_id], [kit.design], settings=s, sample_seed=SAMPLE_SEED)

    def copy_bytes(drop=()):
        f = {p.parent.name.removeprefix("gate-"): p.read_bytes()
             for p in _result_files(tmp_path / f"res-{len(drop)}", designed, drop=drop)}
        assert set(f) == set(pf.EXTERNAL)
        return {"m2-judge/results.jsonl": f[pf.JUDGE], "m2-occam/decisions.jsonl": b"{}\n",
                "m2-occam/results.jsonl": f["occam_B32"] + f["fresh_agent_recovery"],
                "m2-fresh-seed/results.jsonl": f["fresh_seed"], "m2-train-cv/results.jsonl": f["train_cv"]}

    ck = _make_checkout(git_repo, monkeypatch, copy_bytes())
    monkeypatch.setattr(b1, "INPUT_RUNS", (kit.run_id,))
    monkeypatch.setattr(b1, "DESIGN_CONFIGS", (kit.design,))
    monkeypatch.setattr(gev, "RAW_ROOT", kit.roots.raw)
    monkeypatch.setattr(pf, "designed_edit_sets", partial(real, settings=s, sample_seed=SAMPLE_SEED))
    rc, o, err, b1_err = _pre_eval(ck, capsys)
    assert (rc, o.out, o.err) == (0, _pre_eval_lines(ck), "") and not err.exists() and not b1_err.exists()
    k0 = designed["strata"]["pooled"]["sample"][0]
    rel = "m2-train-cv/results.jsonl"
    data = copy_bytes(drop={("train_cv", *k0)})[rel]
    (ck.repo / b1._INPUTS / rel).write_bytes(data)
    monkeypatch.setitem(b1.COPIES_SHA256, rel, sha(data))  # the copy is the entry's; its rows are not complete
    rc, o, err, b1_err = _pre_eval(ck, capsys)
    assert (rc, o.out, o.err) == (1, _pre_eval_lines(ck, b1_ok=False), "") and not err.exists()
    text = b1_err.read_text(encoding="utf-8")
    assert text.startswith("Incomplete: B1: the inputs are not complete: ") and "train_cv" in text and k0[0] in text
    assert k0[0] not in o.out + o.err


# post-eval -----------------------------------------------------------------------------------------------------------
def _evaluation(root: Path, *, prereg=FROZEN, export_prereg=FROZEN, code=None, json_sha=None, git=None):
    """A hand-written evaluator run: meta.json and the export's replicates.json, with planted results and times;
    ``git``, when given, is the meta's ``git`` (as ``gates.evaluate._git_info`` writes it)."""
    out, rep = root / "out", root / "rep"
    out.mkdir(parents=True)
    rep.mkdir(parents=True)
    index = {"format": "bottomless-gate-replicates-v2", "run_id": "m2-eval-scm", "prereg_version": export_prereg,
             "prereg_sha256": export_prereg, "strata": {"n=200": {"loops": [PLANTED_LOOP], "gates": {
                 "llm_judge": {"n_edits": PLANTED_COUNT, "point": {"matched_dfpr": 0.0123}}}}}}
    (rep / "replicates.json").write_text(json.dumps(index), encoding="utf-8")
    meta = {"run_id": "m2-eval-scm", "started_utc": PLANTED_TIME, "prereg_version": prereg, "prereg_sha256": prereg,
            "code_sha256": dict(b1.GATES_SHA256) if code is None else code,
            "replicates": {"json_sha256": json_sha or sha((rep / "replicates.json").read_bytes()), "B": 20000},
            "loops": {"loops": PLANTED_COUNT, "skipped": {PLANTED_LOOP: 1}}}
    if git is not None:
        meta["git"] = git
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return out, rep


POST = ("the evaluator's meta.json records the frozen PREREG", "that run's replicates export records the frozen PREREG",
        "the evaluator's code_sha256 equals the entry's gates/*.py sha256")
RECORDED_COMMIT = "the evaluator's recorded commit is --commit's commit"
AT_COMMIT = "the checkout is at the evaluator's recorded commit, with no tracked edits"


def _post_eval(git_repo, out, rep, capsys, name="post.err", *, commit: str):
    """post-eval with ``--commit commit`` (pre-eval's printed commit)."""
    err = git_repo / "ign" / name
    rc = b1.main(["post-eval", "--commit", commit, "--err", str(err), "--eval-out", str(out), "--replicates-dir",
                  str(rep)])
    return rc, capsys.readouterr(), err


def _post_lines(tree: str, false=()) -> str:
    """post-eval's twelve lines: its three, pre-eval's code lines (``tree``: the checkout's gates/ tree), the two commit
    lines (``RECORDED_COMMIT`` right before ``AT_COMMIT``); then its verdict."""
    names = [*POST, *_code_lines(tree), RECORDED_COMMIT, AT_COMMIT]
    assert len(names) == 3 + 7 + 2 and b1.RECORDED_COMMIT == RECORDED_COMMIT and b1.AT_COMMIT == AT_COMMIT
    return "".join([f"{n}: {'false' if n in false else 'true'}\n" for n in names]
                   + [f"post-eval: {'fail' if false else 'pass'}\n"])


def _clean_at(ck) -> dict:
    return {"commit": ck.head, "dirty_tracked": False, "untracked_code": False}


@pytest.mark.parametrize("over, false", [
    ({}, ()),
    ({"prereg": "0" * 64}, (POST[0],)),
    ({"export_prereg": "0" * 64}, (POST[1],)),
    ({"json_sha": "1" * 64}, (POST[1],)),  # not the export this run's meta records
    ({"code": "an extra file"}, (POST[2],)),
    ({"code": "a file missing"}, (POST[2],)),
])
def test_post_eval_reads_only_its_fields(checkout, tmp_path, capsys, over, false):
    """On a temporary checkout as ``REPO`` (its defaults point nowhere real), whose code lines are true and whose
    HEAD the hand-written meta records, clean."""
    code = {"an extra file": {**b1.GATES_SHA256, "gates/extra.py": "2" * 64},
            "a file missing": {k: v for k, v in b1.GATES_SHA256.items() if k != "gates/evaluate.py"}}
    over = {**over, "code": code[over["code"]]} if "code" in over else over
    out, rep = _evaluation(tmp_path / "eval", git=_clean_at(checkout), **over)
    rc, o, err = _post_eval(checkout.repo, out, rep, capsys, commit=checkout.head)
    assert (rc, o.out, o.err) == (1 if false else 0, _post_lines(checkout.tree, false), "") and not err.exists()
    assert not _leaks(o.out, "0.0123")


def test_post_eval_prints_pre_evals_code_lines_in_its_order_and_text(checkout, tmp_path, capsys, monkeypatch):
    """The code lines post-eval prints are pre-eval's own, line for line, true and false alike."""
    out, rep = _evaluation(tmp_path / "eval", git=_clean_at(checkout))
    monkeypatch.setitem(b1.POST_FREEZE_SHA256, "analysis/post_freeze.py", "3" * 64)  # one code line false in both
    _, pre, _, _ = _pre_eval(checkout, capsys)
    _, post, err = _post_eval(checkout.repo, out, rep, capsys, commit=checkout.head)
    code = [line for line in pre.out.splitlines() if line.split(": ")[0] in _code_lines(checkout.tree)]
    assert len(code) == 7 and code == post.out.splitlines()[3:10]
    assert "analysis/post_freeze.py equals the entry's sha256: false" in code
    assert post.out.splitlines()[10:] == [f"{RECORDED_COMMIT}: true", f"{AT_COMMIT}: true", "post-eval: fail"]


@pytest.mark.parametrize("case", ["at HEAD, clean", "another commit", "HEAD moved after the run", "dirty_tracked true",
                                  "dirty_tracked None", "no dirty_tracked", "no git key", "git not a dict",
                                  "commit in upper case", "commit None"])
def test_post_eval_the_commit_line(checkout, tmp_path, capsys, case):
    """With --commit the checkout's first HEAD (pre-eval's): ``RECORDED_COMMIT`` is true only on the meta's ``git``
    naming --commit, and ``AT_COMMIT`` only on its naming HEAD with ``dirty_tracked`` exactly False; then
    ``post-eval: fail`` follows each false, an exception's text (a missing key) going to --err, line by line."""
    clean = _clean_at(checkout)
    git = {"at HEAD, clean": clean, "another commit": {**clean, "commit": "0123456789abcdef" * 2 + "01234567"},
           "HEAD moved after the run": clean, "dirty_tracked true": {**clean, "dirty_tracked": True},
           "dirty_tracked None": {**clean, "dirty_tracked": None},
           "no dirty_tracked": {k: v for k, v in clean.items() if k != "dirty_tracked"}, "no git key": None,
           "git not a dict": [checkout.head, False], "commit in upper case": {**clean, "commit": checkout.head.upper()},
           "commit None": {**clean, "commit": None}}[case]
    out, rep = _evaluation(tmp_path / "eval", git=git)
    tree = checkout.tree
    if case == "HEAD moved after the run":  # a second commit, touching no pinned file: only the commit line moves
        (checkout.repo / "notes.txt").write_text("later\n", encoding="utf-8")
        _git(checkout.repo, "add", "notes.txt")
        _git(checkout.repo, "commit", "-q", "-m", "later")
    rc, o, err = _post_eval(checkout.repo, out, rep, capsys, commit=checkout.head)
    recorded_false = case in ("another commit", "no git key", "git not a dict", "commit in upper case", "commit None")
    false = () if case == "at HEAD, clean" else ((RECORDED_COMMIT,) if recorded_false else ()) + (AT_COMMIT,)
    assert (rc, o.out, o.err) == (1 if false else 0, _post_lines(tree, false), "")
    raised = {"no dirty_tracked": [AT_COMMIT], "no git key": [RECORDED_COMMIT, AT_COMMIT]}.get(case, [])
    assert err.exists() == bool(raised)
    if raised:
        assert [ln.split(": ", 1)[0] for ln in err.read_text(encoding="utf-8").splitlines()] == raised
    assert checkout.head not in o.out


def test_post_eval_without_its_files_is_false_with_the_texts_in_err(checkout, tmp_path, capsys):
    rc, o, err = _post_eval(checkout.repo, tmp_path / "none", tmp_path / "none-rep", capsys, commit=checkout.head)
    assert (rc, o.out, o.err) == (1, _post_lines(checkout.tree, (*POST, RECORDED_COMMIT, AT_COMMIT)), "")
    assert err.read_text(encoding="utf-8").count("FileNotFoundError") == 5


POST_COMMIT = "refused: post-eval needs --commit, pre-eval's 40-hex commit line; nothing ran\n"
USAGE = "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"


@pytest.mark.parametrize("commit", [None, "", "{HEAD}", "{head39}", "{head}0", "{head} ", "{head}\n", "-{head39}"])
def test_post_eval_needs_pre_evals_commit_before_anything_is_made(checkout, tmp_path, capsys, monkeypatch, commit):
    """Section 14's item 5: no --commit is argparse's fixed line; one that is not 40 lower-case hex (empty, upper case,
    39 or 41 digits, a trailing space or newline, a leading '-') is the new fixed line; each exit 2, before any output
    path is vetted (``private_files`` is never reached) or any check computed, with no --err file left."""
    monkeypatch.setattr(b1, "private_files", never)
    monkeypatch.setattr(b1, "post_eval_checks", never)
    out, rep = _evaluation(tmp_path / "eval", git=_clean_at(checkout))
    err = checkout.repo / "ign" / "post.err"
    argv = ["post-eval", "--err", str(err), "--eval-out", str(out), "--replicates-dir", str(rep)]
    head = checkout.head
    if commit is None:
        with pytest.raises(SystemExit) as e:
            b1.main(argv)
        rc, want = e.value.code, USAGE
    else:
        value = commit.format(head=head, HEAD=head.upper(), head39=head[:39])
        rc, want = b1.main([*argv[:1], f"--commit={value}", *argv[1:]]), POST_COMMIT
    o = capsys.readouterr()
    assert (rc, o.out, o.err) == (2, "", want) and head not in o.err
    assert not err.exists() and not list((checkout.repo / "ign").iterdir())


def test_post_eval_the_recorded_commit_line(checkout, tmp_path, capsys):
    """Section 14's item 5: a commit during the run (touching no pinned file) that was not undone. The evaluator
    records HEAD at the run's end, the new commit, clean: with --commit pre-eval's commit, ``RECORDED_COMMIT`` alone
    is false (``AT_COMMIT`` is true, HEAD being the recorded commit) and post-eval fails; with --commit equal to the
    recorded commit, every line is true."""
    pre = checkout.head
    (checkout.repo / "notes.txt").write_text("during the run\n", encoding="utf-8")
    _git(checkout.repo, "add", "notes.txt")
    _git(checkout.repo, "commit", "-q", "-m", "during the run")
    mid = _head(checkout.repo)
    out, rep = _evaluation(tmp_path / "eval", git={"commit": mid, "dirty_tracked": False, "untracked_code": False})
    rc, o, err = _post_eval(checkout.repo, out, rep, capsys, commit=pre)
    assert (rc, o.out, o.err) == (1, _post_lines(checkout.tree, (RECORDED_COMMIT,)), "") and not err.exists()
    assert o.out.splitlines()[-3:] == [f"{RECORDED_COMMIT}: false", f"{AT_COMMIT}: true", "post-eval: fail"]
    rc, o, err = _post_eval(checkout.repo, out, rep, capsys, "post2.err", commit=mid)
    assert (rc, o.out, o.err) == (0, _post_lines(checkout.tree), "") and not err.exists()
    assert len(o.out.splitlines()) == 13 and o.out.splitlines()[-3:-1] == [f"{RECORDED_COMMIT}: true",
                                                                           f"{AT_COMMIT}: true"]
    assert pre not in o.out and mid not in o.out


def _checkout_at_code_commit(repo: Path, monkeypatch) -> str:
    """A temporary checkout as ``REPO`` and the working folder holding the entry's code (each pinned file's bytes at
    ``CODE_COMMIT``, by ``git show``, so the real constants are its sha256 and its gates/ tree is ``GATES_TREE``), a
    synthetic file where harness.gitstate looks for its frozen run input, and notes.txt, all committed; returns HEAD."""
    from harness.gitstate import FROZEN_INPUTS

    pinned = (*b1.GATES_SHA256, *b1.POST_FREEZE_SHA256, *b1.FROZEN_ANALYSIS_SHA256, *b1.PREREG_FILE_SHA256,
              *b1.GRID_CONFIG_SHA256)
    files = {**{rel: _git_show(b1.CODE_COMMIT, rel) for rel in pinned},
             **{rel: b"synthetic\n" for rel in FROZEN_INPUTS}, "notes.txt": b"notes\n"}
    for rel, data in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(data)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the entry's code")
    monkeypatch.setattr(b1, "REPO", repo)
    monkeypatch.setattr(b1, "_own_code", lambda: None)
    monkeypatch.chdir(repo)
    return _git(repo, "rev-parse", "HEAD").stdout.decode().strip()


def test_post_eval_on_a_real_evaluator_run_of_harness_records(kit, git_repo, tmp_path, monkeypatch, capsys):
    """gates.evaluate.run on test_post_freeze's harness records under the frozen PREREG (its own guard, without the
    git check, on the temporary checkout's own PREREG.md, the frozen file, since this checkout's is amended), with its replicates exported, its git state taken from a temporary checkout of the entry's code (the
    evaluator's ``REPO_ROOT`` patched to it): the check finds the PREREG sha256 where the evaluator records it, in
    meta.json and in the export's index; the meta's code_sha256 is the entry's gates/*.py; the code lines are true on
    the entry's code; and the commit line reads the ``git`` fields the evaluator writes, true at a clean HEAD and false
    once a tracked file is edited. What runs is the entry's ``gates/evaluate.py`` file, loaded from the temporary
    checkout, so the meta's code_sha256 hashes the entry's gates/*.py (this checkout's gates/ moved after the entry, by
    the before-M3 amendment's real-data path). Its imports (``gates.common``, ``gates.scores``, ``gates.prereg``) are
    this checkout's modules, so this tests post-eval's reading of a real evaluator run's files, not the entry's code
    end to end; ``tests/test_gates_real.py`` shows the SCM outputs of this checkout's gates/ equal to the entry tree's."""
    import importlib.util

    from gate_fakes import SAMPLE_SEED

    head = _checkout_at_code_commit(git_repo, monkeypatch)
    spec = importlib.util.spec_from_file_location("b1_entry_gates_evaluate", git_repo / "gates" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, ev)  # dataclasses look their module up while the class is made
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # no gates/__pycache__ in the checkout post-eval checks
    spec.loader.exec_module(ev)
    monkeypatch.setattr(ev, "REPO_ROOT", git_repo)  # only _git_info reads it at run time
    s = _fixture_settings()
    designed = pf.designed_edit_sets(kit.roots.raw, [kit.run_id], [kit.design], settings=s, sample_seed=SAMPLE_SEED)
    assert hashlib.sha256((git_repo / "PREREG.md").read_bytes()).hexdigest() == FROZEN  # the entry's commit: frozen
    ev.run("b1c-post", synthetic=False, input_runs=[kit.run_id], prereg_version=FROZEN, raw_root=kit.roots.raw,
           gate_results=_result_files(tmp_path / "in", designed), settings=s, check_git=False,
           prereg_path=git_repo / "PREREG.md",
           replicates_dir=tmp_path / "rep", out=tmp_path / "out")
    git = json.loads((tmp_path / "out" / "meta.json").read_text(encoding="utf-8"))["git"]
    assert git["commit"] == head and git["dirty_tracked"] is False
    rc, o, err = _post_eval(git_repo, tmp_path / "out", tmp_path / "rep", capsys, commit=head)
    assert (rc, o.out, o.err) == (0, _post_lines(b1.GATES_TREE), "")
    (git_repo / "notes.txt").write_text("edited\n", encoding="utf-8")  # a tracked edit outside results/
    ev.run("b1c-syn", synthetic=True, settings=s, replicates_dir=tmp_path / "rep2", out=tmp_path / "out2")
    rc, o, err = _post_eval(git_repo, tmp_path / "out2", tmp_path / "rep2", capsys, "post2.err", commit=head)
    # a synthetic run records no PREREG; its git state was taken with notes.txt edited (at the same commit, so the
    # recorded-commit line is true)
    assert (rc, o.out, o.err) == (1, _post_lines(b1.GATES_TREE, (*POST[:2], AT_COMMIT)), "")


# no command's output may be one of its input files -------------------------------------------------------------------
@pytest.mark.parametrize("case", ["b1 --result", "b1 --design-config", "step1 decisions.meta.json", "step1 meta.json",
                                  "pre-eval --sums", "pre-eval a listed file", "pre-eval a copy",
                                  "pre-eval the design config", "post-eval meta.json", "post-eval replicates.json"])
def test_no_output_may_be_one_of_the_commands_input_files(checkout, monkeypatch, capsys, case):
    """Every input file of every reading command, named as its --err or --b1-err (each in an ignored folder, so only
    the input rule refuses it), is refused before anything is made, and is left as it was."""
    monkeypatch.setattr(b1, "check", never)
    monkeypatch.setattr(b1, "_sha_file", never)
    ign, cmd, what = checkout.repo / "ign", *case.split(" ", 1)
    if cmd == "b1":
        victim = ign / "r.jsonl" if what == "--result" else ign / "c.json"
        argv = ["b1", "--result", str(ign / "r.jsonl"), "--design-config", str(ign / "c.json"), "--err", str(victim),
                "--raw-root", str(ign / "raw")]
    elif cmd == "step1":
        d = _gate_run(ign / "gates", "judge")
        victim = d / what
        argv = ["step1", "--run", str(d), "--gate", "judge", "--err", str(victim)]
    elif cmd == "pre-eval":
        victim = {"--sums": checkout.sums[0], "a listed file": _occam_outputs(checkout)[1],
                  "a copy": checkout.repo / b1._INPUTS / "m2-occam" / "decisions.jsonl",
                  "the design config": b1.DESIGN_CONFIGS[0]}[what]
        argv = ["pre-eval", *[x for s in checkout.sums for x in ("--sums", str(s))], "--err", str(ign / "pre.err"),
                "--b1-err", str(victim)]
    else:
        out, rep = _evaluation(ign / "eval")
        victim = out / "meta.json" if what == "meta.json" else rep / "replicates.json"
        argv = ["post-eval", "--commit", checkout.head, "--err", str(victim), "--eval-out", str(out),
                "--replicates-dir", str(rep)]
    before = victim.read_bytes() if victim.exists() else None
    rc = b1.main(argv)
    o = capsys.readouterr()
    assert (rc, o.out, o.err) == (2, "", "refused: an output path is one of the command's input files; nothing ran\n")
    assert (victim.read_bytes() if victim.exists() else None) == before and not (ign / "pre.err").exists()


# evaluate ------------------------------------------------------------------------------------------------------------
SPEC_COMMAND = (
    "uv run python -m gates.evaluate --run-id m2-eval-scm --input-run m2-f1-grid --prereg-version "
    "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c --seed-namespace scm --primary --replicates "
    "--gate-results results/raw/gates-eval/m2-eval-scm/inputs/m2-judge/results.jsonl "
    "--gate-results results/raw/gates-eval/m2-eval-scm/inputs/m2-occam/results.jsonl "
    "--gate-results results/raw/gates-eval/m2-eval-scm/inputs/m2-fresh-seed/results.jsonl "
    "--gate-results results/raw/gates-eval/m2-eval-scm/inputs/m2-train-cv/results.jsonl")
CHILD = ("import sys; sys.stdout.write('planted out {0}'); sys.stderr.write('planted err {1}'); sys.exit(3)"
         .format(PLANTED_COUNT, PLANTED_LOOP))


def test_the_confirmatory_command_is_the_recorded_text_token_for_token():
    assert list(b1.CONFIRMATORY) == SPEC_COMMAND.split(" ")
    paths = [b1.CONFIRMATORY[i + 1] for i, t in enumerate(b1.CONFIRMATORY) if t == "--gate-results"]
    assert paths == [f"results/raw/gates-eval/m2-eval-scm/inputs/{r}" for r in b1.COPIES_SHA256
                     if r.endswith("results.jsonl")]


def test_the_dry_run_keeps_every_output_under_results_raw():
    cmd = b1.dry_run_command("dry-1")
    assert cmd == ("uv", "run", "python", "-m", "gates.evaluate", "--run-id", "dry-1", "--synthetic", "--primary",
                   "--replicates", "--seed-namespace", "scm", "--out", "results/raw/gates-dry/dry-1/out",
                   "--replicates-dir", "results/raw/gates-dry/dry-1/replicates")
    assert not {"--input-run", "--gate-results", "--prereg-version", "--raw-root"} & set(cmd)
    assert "results/raw/" in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_run_child_records_only_the_exit_code_and_whether_stderr_is_empty(tmp_path):
    d = tmp_path / "status"
    d.mkdir()
    assert b1.run_child([sys.executable, "-c", CHILD], d, cwd=tmp_path) == (3, False)
    assert json.loads((d / "status.json").read_text(encoding="utf-8")) == {"exit_code": 3, "stderr_empty": False}
    assert (d / "started").read_text(encoding="utf-8") == b1.STARTED
    assert (d / "stdout.txt").read_bytes() == f"planted out {PLANTED_COUNT}".encode()
    assert (d / "stderr.txt").read_bytes() == f"planted err {PLANTED_LOOP}".encode()
    assert sorted(p.name for p in d.iterdir()) == ["started", "status.json", "stderr.txt", "stdout.txt"]
    d2 = tmp_path / "status2"
    d2.mkdir()
    quiet = "import sys; sys.exit(0 if sys.stdin.read() == '' else 5)"  # stdin is the null device
    assert b1.run_child([sys.executable, "-c", quiet], d2, cwd=tmp_path) == (0, True)
    assert json.loads((d2 / "status.json").read_text(encoding="utf-8")) == {"exit_code": 0, "stderr_empty": True}


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.decode().strip()


@pytest.fixture
def at_checkout(git_repo, monkeypatch):
    """A temporary repository with one commit (its .gitignore and a synthetic frozen run input, ``_frozen_inputs``, so
    its git state is clean) as REPO and the working folder (its results/raw/ is gitignored), its code lines stubbed
    true (they are pre-eval's, tested on ``_make_checkout``'s checkout: see the confirmatory guard's tests below)."""
    _frozen_inputs(git_repo)
    _git(git_repo, "add", "-A")
    _git(git_repo, "commit", "-q", "-m", "first")
    monkeypatch.setattr(b1, "REPO", git_repo)
    monkeypatch.setattr(b1, "_own_code", lambda: None)
    monkeypatch.setattr(b1, "code_checks", lambda repo: [("a stubbed code line", lambda: True)])
    monkeypatch.chdir(git_repo)
    return git_repo


@pytest.mark.parametrize("mode", ["confirmatory", "dry-run"])
def test_the_wrapper_prints_nothing_and_writes_the_status_folder(at_checkout, monkeypatch, capsys, mode):
    child = (sys.executable, "-c", CHILD)
    monkeypatch.setattr(b1, "CONFIRMATORY", child)
    monkeypatch.setattr(b1, "dry_run_command", lambda rid: child)
    status = at_checkout / "results" / "raw" / "g2" / "eval-status"
    argv = (["evaluate", "--confirmatory", "--commit", _head(at_checkout)] if mode == "confirmatory"
            else ["evaluate", "--dry-run", "--run-id", "dry-1"])
    rc = b1.main(argv + ["--status-dir", str(status)])
    out = capsys.readouterr()
    assert (rc, out.out, out.err) == (1, "", "")
    assert json.loads((status / "status.json").read_text(encoding="utf-8")) == {"exit_code": 3, "stderr_empty": False}
    monkeypatch.setattr(b1, "CONFIRMATORY", (sys.executable, "-c", "pass"))
    monkeypatch.setattr(b1, "dry_run_command", lambda rid: (sys.executable, "-c", "pass"))
    rc = b1.main((argv if mode == "confirmatory" else argv[:-1] + ["dry-2"]) + ["--status-dir", str(status) + "-2"])
    assert rc == 0 and capsys.readouterr() == ("", "")


NEEDS_COMMIT = "refused: --confirmatory needs --commit, pre-eval's 40-hex commit line; nothing ran\n"
NOT_HEAD = "refused: HEAD is not --commit's commit (or git cannot tell HEAD); nothing ran\n"
CODE_DIFFERS = "refused: the code differs from the entry's sha256 (pre-eval's code lines); nothing ran\n"


@pytest.mark.parametrize("argv, why", [
    (["--confirmatory", "--commit", "{head}", "--status-dir", "{raw}/exists"], "exists already"),
    (["--confirmatory", "--commit", "{head}", "--status-dir", "{repo}/kept/status"], "under results/raw/"),
    (["--confirmatory", "--commit", "{head}", "--status-dir", "{ign}/s"], "under results/raw/"),
    (["--dry-run", "--run-id", "dry-1", "--status-dir", "{ign}/s"], "under results/raw/"),
    (["--confirmatory", "--commit", "{head}", "--status-dir", "{repo}/results/raw"], "under results/raw/"),
    (["--confirmatory", "--commit", "{head}", "--run-id", "dry-1", "--status-dir", "{raw}/s"],
     "--run-id goes with --dry-run"),
    (["--confirmatory", "--status-dir", "{raw}/s"], NEEDS_COMMIT),
    (["--confirmatory", "--commit", "{HEAD}", "--status-dir", "{raw}/s"], NEEDS_COMMIT),  # upper case
    (["--confirmatory", "--commit", "{head39}", "--status-dir", "{raw}/s"], NEEDS_COMMIT),
    (["--confirmatory", "--commit", "{head}0", "--status-dir", "{raw}/s"], NEEDS_COMMIT),
    (["--confirmatory", "--commit", "{head} ", "--status-dir", "{raw}/s"], NEEDS_COMMIT),
    (["--confirmatory", "--commit", "", "--status-dir", "{raw}/s"], NEEDS_COMMIT),
    (["--confirmatory", "--commit", "0123456789abcdef" * 2 + "01234567", "--status-dir", "{raw}/s"], NOT_HEAD),
    (["--dry-run", "--run-id", "dry-1", "--commit", "{head}", "--status-dir", "{raw}/s"],
     "refused: --commit goes with --confirmatory only; nothing ran\n"),
    (["--dry-run", "--run-id", "dry-1", "--commit", "", "--status-dir", "{raw}/s"],
     "refused: --commit goes with --confirmatory only; nothing ran\n"),
    (["--dry-run", "--run-id", "m2-eval-scm", "--status-dir", "{raw}/s"], "not m2-eval-scm"),
    (["--dry-run", "--run-id", "M2-EVAL-SCM", "--status-dir", "{raw}/s"], "not m2-eval-scm"),
    (["--dry-run", "--run-id", "../x", "--status-dir", "{raw}/s"], "letters, digits"),
    (["--dry-run", "--status-dir", "{raw}/s"], "letters, digits"),
    (["--dry-run", "--run-id", "used", "--status-dir", "{raw}/s"], "has been used"),
])
def test_the_wrapper_refusals(at_checkout, monkeypatch, capsys, argv, why):
    started = []
    monkeypatch.setattr(b1, "run_child", lambda *a, **k: started.append(a))
    raw = at_checkout / "results" / "raw" / "g2"
    (raw / "exists").mkdir(parents=True)
    (at_checkout / "kept").mkdir()
    (at_checkout / "results" / "raw" / "gates-dry" / "used").mkdir(parents=True)
    head = _head(at_checkout)
    rc = b1.main(["evaluate", *[a.format(ign=at_checkout / "ign", repo=at_checkout, raw=raw, head=head,
                                         HEAD=head.upper(), head39=head[:39]) for a in argv]])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and why in out.err and out.err.count("\n") == 1 and not started
    assert head not in out.err and not (at_checkout / "ign" / "s").exists()
    assert not (at_checkout / "kept" / "status").exists() and not (raw / "s").exists()


def test_the_confirmatory_run_refuses_a_tree_that_differs_from_head(at_checkout, monkeypatch, capsys):
    monkeypatch.setattr(b1, "run_child", never)
    monkeypatch.setattr(b1, "_unmodified", lambda repo: False)  # e.g. CONFIRMATORY edited after pre-eval
    status = at_checkout / "results" / "raw" / "s"
    rc = b1.main(["evaluate", "--confirmatory", "--commit", _head(at_checkout), "--status-dir", str(status)])
    out = capsys.readouterr()
    assert rc == 2 and out.out == "" and "differs from HEAD" in out.err and out.err.count("\n") == 1
    assert not status.exists()


# the confirmatory run is tied to pre-eval's commit (section 12's item 3) --------------------------------------------
def _confirmatory(ck, capsys, commit: str, name: str = "eval-status"):
    """``evaluate --confirmatory --commit <commit>`` on the checkout ``ck``, with the child runner recorded, not run
    (``ck.started``); returns the exit code, the captured output and the status folder."""
    status = ck.repo / "results" / "raw" / "g2" / name
    rc = b1.main(["evaluate", "--confirmatory", "--commit", commit, "--status-dir", str(status)])
    return rc, capsys.readouterr(), status


@pytest.fixture
def guarded(checkout, monkeypatch):
    """``_make_checkout``'s checkout (its code lines all true at HEAD, the "pre-eval" commit), with the child runner
    recorded, ``private_files`` recorded (``vetted``) and the confirmatory command one that can be
    found."""
    checkout.started, checkout.vetted = [], []
    monkeypatch.setattr(b1, "run_child", lambda cmd, status, **k: checkout.started.append((cmd, status)) or (0, True))
    real = b1.private_files  # a status folder's vetting recorded, so a refusal is seen to come before it

    def vet(specs, **k):
        checkout.vetted.extend(p for p, folder in specs if folder)
        return real(specs, **k)

    monkeypatch.setattr(b1, "private_files", vet)
    monkeypatch.setattr(b1, "CONFIRMATORY", (sys.executable, "-c", "pass"))
    return checkout


def test_the_confirmatory_run_starts_at_pre_evals_commit_with_every_code_line_true(guarded, capsys):
    """The happy path, with the commit taken from pre-eval's own commit line on the same checkout."""
    rc, pre, _, _ = _pre_eval(guarded, capsys)
    commit = pre.out.splitlines()[-3].removeprefix("commit: ")
    assert rc == 0 and commit == guarded.head
    rc, o, status = _confirmatory(guarded, capsys, commit)
    assert (rc, o.out, o.err) == (0, "", "") and guarded.started == [(b1.CONFIRMATORY, status)] and status.is_dir()


@pytest.mark.parametrize("touch", ["gates/evaluate.py", "analysis/b1_check.py"])
def test_the_confirmatory_run_refuses_a_commit_after_pre_eval(guarded, capsys, touch):
    """A second commit after the "pre-eval" commit (a pull, a merge), the tree clean again: once touching a file in
    gates/, once touching only this script (whose CONFIRMATORY is the command run, and which has no sha256 of its
    own). With --commit the pre-eval commit, both refuse, no status folder made and no child started. With --commit
    the new HEAD, the gates/ change is caught by the code lines; this script's change only by the commit tie."""
    repo = guarded.repo
    (repo / "analysis" / "b1_check.py").write_bytes(b"CONFIRMATORY = ('uv', 'run', 'python', '-m', 'gates.evaluate')\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "pre-eval")
    pre = _head(repo)
    rc, o, _, _ = _pre_eval(guarded, capsys)
    assert rc == 0 and f"commit: {pre}\n" in o.out  # every line true at the "pre-eval" commit
    (repo / touch).write_bytes((repo / touch).read_bytes() + b"# changed after pre-eval\n")
    _git(repo, "commit", "-q", "-am", "after pre-eval")
    assert b1._unmodified(repo)  # the tree is clean again
    rc, o, status = _confirmatory(guarded, capsys, pre)
    assert (rc, o.out, o.err) == (2, "", NOT_HEAD)
    assert not status.exists() and not guarded.vetted and not guarded.started
    rc, o, status = _confirmatory(guarded, capsys, _head(repo), "eval-status-2")
    if touch.startswith("gates/"):
        assert (rc, o.out, o.err) == (2, "", CODE_DIFFERS)
        assert not status.exists() and not guarded.vetted and not guarded.started
    else:  # only the commit tie stops it: the operator must give pre-eval's commit
        assert (rc, o.out, o.err) == (0, "", "") and len(guarded.started) == 1


def test_the_confirmatory_run_refuses_a_false_code_line_at_head(guarded, capsys, monkeypatch):
    """--commit is HEAD and the tree is clean, but a gates/*.py file is not the entry's sha256."""
    monkeypatch.setitem(b1.GATES_SHA256, "gates/evaluate.py", "4" * 64)
    rc, o, status = _confirmatory(guarded, capsys, guarded.head)
    assert (rc, o.out, o.err) == (2, "", CODE_DIFFERS)
    assert not status.exists() and not guarded.vetted and not guarded.started


@pytest.mark.parametrize("where", ["a code line", "building the code lines"])
def test_the_confirmatory_run_refuses_a_code_line_that_raises_and_prints_nothing_of_it(guarded, capsys, monkeypatch,
                                                                                       where):
    def boom(*a, **k):
        print(f"planted {PLANTED_LOOP}")
        raise common.Refused(f"planted {PLANTED_COUNT} {PLANTED_LOOP}")  # a SystemExit

    monkeypatch.setattr(b1, "_sha_file" if where == "a code line" else "code_checks", boom)
    rc, o, status = _confirmatory(guarded, capsys, guarded.head)
    assert (rc, o.out, o.err) == (2, "", CODE_DIFFERS)
    assert not status.exists() and not guarded.vetted and not guarded.started
    assert not list((guarded.repo / "ign").iterdir())  # evaluate has no --err: nothing of it is written


@pytest.mark.parametrize("fails", ["git", "_unmodified raises"])
def test_the_confirmatory_run_refuses_when_git_cannot_tell(guarded, capsys, monkeypatch, fails):
    if fails == "git":
        monkeypatch.setattr(b1, "GIT", "no-such-git-for-b1-check")
        want = NOT_HEAD
    else:
        monkeypatch.setattr(b1, "_unmodified", never)
        want = ("refused: this script, gates/ or a pinned file differs from HEAD, or gates/ holds an untracked file; "
                "nothing ran\n")
    rc, o, status = _confirmatory(guarded, capsys, guarded.head)
    assert (rc, o.out, o.err) == (2, "", want)
    assert not status.exists() and not guarded.vetted and not guarded.started


# the guard refuses a tracked edit anywhere and untracked code (section 14's items 3 and 4) --------------------------
NOT_CLEAN = ("refused: a tracked file differs from HEAD outside results/, or a run input or results/costs.csv breaks "
             "the git-state rule (harness.gitstate); nothing ran\n")
UNTRACKED_CODE = "refused: untracked importable code is present (harness.gitstate's git_untracked_code); nothing ran\n"


def _at_pre_eval(ck, capsys) -> str:
    """A tracked harness/runner.py (outside every pinned path) committed as the "pre-eval" commit, at which pre-eval
    passes and the guard holds (it raises nothing); returns that commit."""
    (ck.repo / "harness" / "runner.py").write_bytes(b"# runner\n")
    _git(ck.repo, "add", "-A")
    _git(ck.repo, "commit", "-q", "-m", "pre-eval")
    pre = _head(ck.repo)
    rc, o, _, _ = _pre_eval(ck, capsys)
    assert rc == 0 and f"commit: {pre}\n" in o.out
    b1.confirmatory_guard(ck.repo, pre)
    assert capsys.readouterr() == ("", "")
    return pre


def _refused_before_the_status_folder(ck, capsys, commit: str, want: str) -> None:
    rc, o, status = _confirmatory(ck, capsys, commit)
    assert (rc, o.out, o.err) == (2, "", want)
    assert not status.exists() and not ck.vetted and not ck.started


@pytest.mark.parametrize("edit", ["harness/runner.py", "results/delta/delta-floor-20261004/delta_floor.csv"])
def test_the_confirmatory_run_refuses_a_tracked_edit_outside_the_pinned_paths(guarded, capsys, edit):
    """Item 3: an uncommitted edit to a tracked file outside every pinned path (harness/runner.py; and the frozen run
    input, under results/), which pre-eval's lines and ``_unmodified`` do not see, is refused with item 3's text."""
    pre = _at_pre_eval(guarded, capsys)
    f = guarded.repo / edit
    f.write_bytes(f.read_bytes() + b"# edited after pre-eval\n")
    rc, o, _, _ = _pre_eval(guarded, capsys)
    assert rc == 0 and b1._unmodified(guarded.repo)  # every pre-eval line still true
    _refused_before_the_status_folder(guarded, capsys, pre, NOT_CLEAN)


@pytest.mark.parametrize("planted", ["analysis/inference/__init__.py", "numpy.py"])
def test_the_confirmatory_run_refuses_untracked_importable_code(guarded, capsys, planted):
    """Item 4: an untracked analysis/inference/ package (the N100's probe: it would shadow the frozen
    analysis/inference.py, whose sha256 line stays true) and a root numpy.py are each refused with item 4's text."""
    pre = _at_pre_eval(guarded, capsys)
    f = guarded.repo / planted
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x = 1\n")
    rc, o, _, _ = _pre_eval(guarded, capsys)
    assert rc == 0 and b1._unmodified(guarded.repo)  # every pre-eval line still true
    _refused_before_the_status_folder(guarded, capsys, pre, UNTRACKED_CODE)


def test_the_confirmatory_run_refuses_a_tracked_edit_before_untracked_code(guarded, capsys):
    """With both a tracked edit and untracked code present, item 3's check comes first."""
    pre = _at_pre_eval(guarded, capsys)
    (guarded.repo / "harness" / "runner.py").write_bytes(b"# edited after pre-eval\n")
    (guarded.repo / "numpy.py").write_bytes(b"x = 1\n")
    _refused_before_the_status_folder(guarded, capsys, pre, NOT_CLEAN)


NOT_UNMODIFIED = ("refused: this script, gates/ or a pinned file differs from HEAD, or gates/ holds an untracked file; "
                  "nothing ran\n")


@pytest.mark.parametrize("plant, flag", [("harness/runner.py", NOT_CLEAN), ("numpy.py", UNTRACKED_CODE)])
@pytest.mark.parametrize("case", ["another commit", "a gates/ edit", "a false code line"])
def test_the_git_state_checks_come_after_head_and_unmodified_and_before_the_code_lines(guarded, capsys, monkeypatch,
                                                                                         case, plant, flag):
    """The guard's order: HEAD; ``_unmodified``; item 3; item 4; the code lines. With item 3's flag true (the tracked
    harness/runner.py edited) or item 4's alone (an untracked root numpy.py), a --commit that is not HEAD refuses with
    HEAD's text, an edit to gates/evaluate.py with ``_unmodified``'s, and a false code line with that flag's own."""
    pre = _at_pre_eval(guarded, capsys)
    (guarded.repo / plant).write_bytes(b"x = 1\n")
    commit, want = pre, flag
    if case == "another commit":
        commit, want = "0123456789abcdef" * 2 + "01234567", NOT_HEAD
    elif case == "a gates/ edit":
        f = guarded.repo / "gates" / "evaluate.py"
        f.write_bytes(f.read_bytes() + b"# edited after pre-eval\n")
        want = NOT_UNMODIFIED
    else:
        monkeypatch.setitem(b1.GATES_SHA256, "gates/evaluate.py", "4" * 64)
    _refused_before_the_status_folder(guarded, capsys, commit, want)


@pytest.mark.parametrize("state, want", [({"git_dirty_tracked": None, "git_untracked_code": False}, NOT_CLEAN),
                                         ({"git_dirty_tracked": 0, "git_untracked_code": False}, NOT_CLEAN),
                                         ({"git_dirty_tracked": False, "git_untracked_code": None}, UNTRACKED_CODE),
                                         ({"git_dirty_tracked": False, "git_untracked_code": []}, UNTRACKED_CODE)])
def test_each_git_state_flag_must_be_exactly_false(guarded, capsys, monkeypatch, state, want):
    """Items 3 and 4 hold only on a flag that is exactly False: a falsy None, 0 or [] refuses with that flag's text."""
    import harness.gitstate as gs

    monkeypatch.setattr(gs, "git_state", lambda repo, *a, **k: dict(state))
    _refused_before_the_status_folder(guarded, capsys, guarded.head, want)


@pytest.mark.parametrize("how", ["git_state raises", "harness.gitstate cannot be imported"])
def test_the_confirmatory_run_refuses_when_the_git_state_cannot_be_taken(guarded, capsys, monkeypatch, how):
    """An exception in ``git_state`` (a GitStateError, printing first) or in importing it refuses with item 3's text,
    nothing of it printed or written."""
    import harness.gitstate as gs

    calls = []

    def boom(*a, **k):
        calls.append(a)
        print(f"planted {PLANTED_LOOP}")
        raise gs.GitStateError(f"planted {PLANTED_COUNT} {PLANTED_LOOP}")

    if how == "git_state raises":
        monkeypatch.setattr(gs, "git_state", boom)
    else:
        monkeypatch.setitem(sys.modules, "harness.gitstate", None)
    _refused_before_the_status_folder(guarded, capsys, guarded.head, NOT_CLEAN)
    assert len(calls) == (1 if how == "git_state raises" else 0)  # called once, not again for item 4
    assert not list((guarded.repo / "ign").iterdir())  # evaluate has no --err: nothing of it is written


def test_the_guard_takes_the_git_state_once_for_both_flags(guarded, capsys, monkeypatch):
    """Items 3 and 4 read one ``git_state`` result of ``REPO``: the guard holds at the "pre-eval" commit with a
    single call."""
    import harness.gitstate as gs

    real, calls = gs.git_state, []
    monkeypatch.setattr(gs, "git_state", lambda repo, *a, **k: calls.append(Path(repo)) or real(repo, *a, **k))
    rc, o, status = _confirmatory(guarded, capsys, guarded.head)
    assert (rc, o.out, o.err) == (0, "", "") and len(guarded.started) == 1
    assert calls == [guarded.repo]


# every command runs from its own checkout (the N100 session's review of 2026-11-02, point 2) ------------------------
def _argv(cmd: str, ign: Path) -> list[str]:
    """A well-formed command line of ``cmd``, its outputs in the ignored folder ``ign``."""
    return {"b1": ["b1", "--result", str(ign / "r.jsonl"), "--err", str(ign / "b1.err"), "--raw-root", str(ign)],
            "step1": ["step1", "--run", str(ign / "m2-judge"), "--gate", "judge", "--err", str(ign / "s.err")],
            "loop-states": ["loop-states", "--out", str(ign / "l.jsonl"), "--err", str(ign / "l.err"), "--raw-root",
                            str(ign)],
            "pre-eval": ["pre-eval", "--sums", str(ign / "hold" / "SHA256SUMS"), "--err", str(ign / "p.err"),
                         "--b1-err", str(ign / "pb.err")],
            "post-eval": ["post-eval", "--commit", "0" * 40, "--err", str(ign / "q.err"), "--eval-out", str(ign),
                          "--replicates-dir", str(ign)],
            "evaluate": ["evaluate", "--dry-run", "--run-id", "dry-1", "--status-dir",
                         str(ign.parent / "results" / "raw" / "s")]}[cmd]


@pytest.mark.parametrize("where", ["another folder", "a folder inside the checkout"])
@pytest.mark.parametrize("cmd", ["b1", "step1", "loop-states", "pre-eval", "post-eval", "evaluate"])
def test_every_command_refuses_another_working_folder(git_repo, tmp_path, monkeypatch, capsys, cmd, where):
    """Each of the six commands refuses from any working folder but REPO's root, with the fixed line, before its
    own-code check, its command or any output path is reached; nothing is made."""
    assert set(b1.COMMANDS) == {"b1", "step1", "loop-states", "pre-eval", "post-eval", "evaluate"}
    monkeypatch.setattr(b1, "REPO", git_repo)
    monkeypatch.setattr(b1, "_own_code", never)  # reached, it would print the unexpected-error line
    monkeypatch.setattr(b1, "private_files", never)
    for name in b1.COMMANDS:
        monkeypatch.setitem(b1.COMMANDS, name, never)
    ign = git_repo / "ign"
    monkeypatch.chdir(tmp_path if where == "another folder" else ign)
    rc = b1.main(_argv(cmd, ign))
    out = capsys.readouterr()
    assert (rc, out.out, out.err) == (2, "", OWN_FOLDER)
    assert not list(ign.iterdir()) and not (git_repo / "results").exists()


@pytest.mark.parametrize("cmd", ["b1", "loop-states"])
def test_b1_and_loop_states_without_a_raw_root_are_a_usage_error(git_repo, monkeypatch, capsys, cmd):
    """--raw-root is required, so that the recorded command names the records it read."""
    monkeypatch.setattr(b1, "REPO", git_repo)
    monkeypatch.chdir(git_repo)
    argv = _argv(cmd, git_repo / "ign")
    i = argv.index("--raw-root")
    with pytest.raises(SystemExit) as e:
        b1.main(argv[:i] + argv[i + 2:])
    out = capsys.readouterr()
    assert e.value.code == 2 and out.out == ""
    assert out.err == "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"
    assert not list((git_repo / "ign").iterdir())


def test_unmodified_covers_this_script(git_repo):
    """pre-eval's clean-tree line and the confirmatory run's refusal see an edit to this script."""
    for rel in b1.PINNED:
        f = git_repo / rel / "__init__.py" if rel == "gates" else git_repo / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x = 1\n", encoding="utf-8")
    _git(git_repo, "add", "-A")
    _git(git_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    assert b1._unmodified(git_repo)
    (git_repo / "analysis" / "b1_check.py").write_text("x = 2\n", encoding="utf-8")
    assert not b1._unmodified(git_repo)


@pytest.mark.parametrize("argv", [
    ["b1", "--result", "r.jsonl", "--err", "e.err", "--raw-root", "raw", "C:/planted/SECRET-PATH-123"],
    ["evaluate", "--confirmatory=C:/planted/SECRET-PATH-789", "--status-dir", "s"],
    ["no-such-command", "C:/planted/SECRET-PATH-456"],
    ["step1", "--run"],
])
def test_a_usage_error_is_one_fixed_line_that_echoes_no_argument(capsys, argv):
    with pytest.raises(SystemExit) as e:
        b1.main(argv)
    out = capsys.readouterr()
    assert e.value.code == 2 and out.out == ""
    assert out.err == "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"


def test_a_failure_during_the_cleanup_prints_no_chained_text(monkeypatch, capsys):
    def boom(a, made):
        raise RuntimeError(f"{PLANTED_LOOP} count {PLANTED_COUNT}")

    def interrupted(made):
        raise KeyboardInterrupt

    monkeypatch.setattr(b1, "_own_code", lambda: None)
    monkeypatch.setitem(b1.COMMANDS, "b1", boom)
    monkeypatch.setattr(b1, "_unmake", interrupted)
    assert b1.main(["b1", "--result", "r.jsonl", "--err", "e.err", "--raw-root", "raw"]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == "refused: the command stopped on an unexpected error, whose text is not printed\n"
    assert not _leaks(out.err)
