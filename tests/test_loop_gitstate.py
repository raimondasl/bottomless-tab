"""The git-state rule shared by the runner and the red-team (harness/gitstate.py; design §8.7)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from harness import gitstate

FILES = {
    ".gitattributes": "* text=auto eol=lf\n",
    ".gitignore": "__pycache__/\n*.py[cod]\ndata/\nbuild/\ndrafts/\n.venv/\n",  # as the repository's own
    "harness/x.py": "X = 1\n",
    "harness/configs/m1-test.json": "{}\n",
    "pyproject.toml": "[project]\n",
    "results/costs.csv": "timestamp_utc,run_id,cost_usd_list\n2026-10-04T00:00:00+00:00,smoke,0.001\n",
    "results/delta/delta-floor-20261004/delta_floor.csv": "instance_id,card_hash\npool-000,abc\n",
    "results/loops/old/summary.md": "old\n",
    "results/inputs/selection.txt": "pilot-pool-000-d0-n200-F1-D1-K100-ds\n",
    "docs/notes.md": "notes\n",
}


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    r = tmp_path_factory.mktemp("gitstate") / "repo"
    for rel, text in FILES.items():
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_bytes(text.encode())
    _git(r.parent, "-c", "init.defaultBranch=main", "init", "-q", str(r))
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid"), ("core.autocrlf", "false"),
                 ("commit.gpgsign", "false")):
        _git(r, "config", k, v)
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "init")
    return r


@pytest.fixture
def repo(template, tmp_path):
    return Path(shutil.copytree(template, tmp_path / "repo"))


def _write(repo, rel, text, mode="w"):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open(mode + "b") as f:
        f.write(text.encode())


def _state(repo, inputs=()):
    s = gitstate.git_state(repo, inputs)
    return s["git_dirty_tracked"], s["git_untracked_code"]


def test_clean_tree(repo):
    s = gitstate.git_state(repo)
    assert (s["git_dirty_tracked"], s["git_untracked_code"]) == (False, False)
    assert s["git_commit"] == _git(repo, "rev-parse", "HEAD").strip() and not s["dirty_reasons"]


def test_costs_appends_and_results_loops_changes_are_clean(repo):
    _write(repo, "results/costs.csv", "2026-10-05T00:00:00+00:00,pilot,0.07\n", mode="a")
    _write(repo, "results/loops/old/summary.md", "rewritten\n")
    _write(repo, "results/loops/pilot-f1/meta.json", "{}\n")
    _write(repo, "results/ref-hpo/ref-hpo-20261004/pairs.jsonl", "{}\n")  # untracked results: clean
    assert _state(repo) == (False, False)
    assert gitstate.git_dirty_tracked(repo) is False and gitstate.git_untracked_code(repo) is False


@pytest.mark.parametrize("new_text", [
    "timestamp_utc,run_id,cost_usd_list\n2026-10-04T00:00:00+00:00,smoke,0.000\n",  # an edited row
    "timestamp_utc,run_id,cost_usd_list\n",  # a removed row
    "timestamp_utc,run_id,cost_usd_list\r\n2026-10-04T00:00:00+00:00,smoke,0.001\r\n",  # rewritten line ends
])
def test_a_non_append_change_to_costs_csv_is_dirty(repo, new_text):
    _write(repo, "results/costs.csv", new_text)
    dirty, untracked = _state(repo)
    assert dirty and not untracked


def test_deleted_costs_csv_is_dirty(repo):
    (repo / "results/costs.csv").unlink()
    assert _state(repo) == (True, False)


def test_run_inputs_under_results_are_frozen(repo):
    _write(repo, "results/delta/delta-floor-20261004/delta_floor.csv", "\npool-002,def\n", mode="a")
    assert _state(repo) == (True, False)  # the frozen δ floor is always a run input
    _git(repo, "checkout", "--", "results/delta")
    _write(repo, "results/inputs/selection.txt", "another-loop\n", mode="a")
    assert _state(repo) == (False, False)  # not named by the config: an ordinary results change
    assert _state(repo, ["results/inputs/selection.txt"]) == (True, False)
    assert _state(repo, [repo / "results/inputs/selection.txt"]) == (True, False)  # absolute paths too
    _write(repo, "results/inputs/new.txt", "x\n")  # an input git does not track cannot be pinned
    assert _state(repo, ["results/inputs/new.txt"]) == (True, False)
    assert _state(repo, [repo.parent / "elsewhere.txt"]) == (True, False)


def test_tracked_code_changes_are_dirty(repo):
    _write(repo, "harness/x.py", "X = 2\n")
    assert _state(repo) == (True, False)
    _git(repo, "add", "harness/x.py")  # staged counts as well
    assert _state(repo) == (True, False)
    _git(repo, "reset", "-q", "--hard")
    _write(repo, "docs/notes.md", "edited\n")  # any tracked path outside results/
    assert _state(repo) == (True, False)
    _git(repo, "reset", "-q", "--hard")
    _git(repo, "mv", "harness/x.py", "harness/y.py")
    assert _state(repo) == (True, False)
    _git(repo, "reset", "-q", "--hard")
    (repo / "harness/configs/m1-test.json").unlink()
    assert _state(repo) == (True, False)


@pytest.mark.parametrize("rel", [
    "harness/new.py", "controls/c9.py", "bottomless/x.py", "analysis/a.py", "tests/test_new.py",
    "instances/pool-999.json", "uv.lock", "harness/configs/m1-new.json",
    "real/draws2.py", "gates/effect_size.py",  # packages the runner imports (real/ is tracked; gates/ comes in M2)
    "numpy.py", "results/loops/helper.py",  # importable anywhere: `python -m` puts the root first on sys.path
    "harness/data/__init__.py", "bottomless/build/x.py",  # hidden by .gitignore inside a code folder
    "numpy.pyd", "harness/fast.cp312-win_amd64.pyd",  # an ignored extension module (*.py[cod])
])
def test_untracked_code_is_flagged(repo, rel):
    _write(repo, rel, "x\n")
    s = gitstate.git_state(repo)
    assert (s["git_dirty_tracked"], s["git_untracked_code"], s["untracked_code"]) == (False, True, [rel])
    assert gitstate.git_untracked_code(repo) is True


def test_untracked_non_code_and_ignored_files_are_not_code(repo):
    _write(repo, "docs/new.md", "x\n")
    _write(repo, "harness/__pycache__/x.cpython-312.pyc", "x")
    _write(repo, "harness/__pycache__/x.py", "x")  # whatever lands in a bytecode cache
    _write(repo, "nested/pyproject.toml", "x\n")
    _write(repo, "data/openml/42.csv", "x\n")
    _write(repo, "drafts/post.py", "x\n")  # ignored and not importable from the root as a top-level module
    _write(repo, ".venv/Lib/site-packages/numpy/__init__.py", "x\n")
    _write(repo, "results/ref-hpo/ref-hpo-20261004/pairs.jsonl", "{}\n")
    assert _state(repo) == (False, False)


def test_not_a_repository_raises(tmp_path):
    with pytest.raises(gitstate.GitStateError):
        gitstate.git_state(tmp_path)


def _untracked_code_old_rule(repo):
    """The rule before this change (on main until #186 merges on M3 day), kept as the reference the faster one must
    equal: the root's ignored files were found with the pathspec ``:(glob)*<suffix>``, which made git walk every ignored
    folder."""
    split, git = gitstate._split_z, gitstate._git
    others = split(git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *gitstate.CODE_DIRS,
                       *gitstate.CODE_FILES, *(f":(glob)**/*{s}" for s in gitstate.IMPORTABLE)))
    ignored = split(git(repo, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--",
                        *gitstate.CODE_DIRS,
                        *(f":(glob)*{s}" for s in gitstate.IMPORTABLE)))
    ignored = [p for p in ignored if p.endswith(gitstate.IMPORTABLE) and "__pycache__" not in p.split("/")]
    return sorted(set(others) | set(ignored))


ROOT_LAYOUT = {  # ignored by the fixture's .gitignore plus the extra patterns below (.git/info/exclude)
    "numpy.pyd": True, "fast.so": True, ".hidden.py": True, "a[1].py": True, "b*.py": True,  # root: flagged
    "x.pyc": False, "notes.pyw": False,  # root, ignored, not importable suffixes
    "odd.py/inner.py": False, "odd.so/deep/m.py": False,  # under an ignored root folder named like a module
    "data/deep/z.py": False, "build/lib/y.so": False, ".venv/Lib/site-packages/q.py": False,  # ignored folders
    "results/raw/loops/r1/attempts/a0001/helper.py": False,  # ignored results/raw (the 285H's slow walk)
    "harness/data/__init__.py": True, "bottomless/build/x.py": True, "gates/cache/g.pyd": True,  # ignored in code dirs
    "docs/build/d.py": False,  # ignored, outside the code folders, not at the root
}
EXTRA_IGNORES = "*.so\n.hidden.py\na[[]1].py\nb[*].py\nodd.py/\nodd.so/\nresults/raw/\ncache/\n*.pyw\n"


def test_root_walk_matches_the_old_rule(repo):
    with (repo / ".git/info/exclude").open("a", encoding="utf-8") as f:
        f.write(EXTRA_IGNORES)
    for rel in ROOT_LAYOUT:
        if rel == "b*.py" and not _can_name(repo, rel):
            continue
        _write(repo, rel, "x\n")
    got = gitstate._untracked_code(repo)
    assert got == _untracked_code_old_rule(repo)
    want = sorted(r for r, flagged in ROOT_LAYOUT.items() if flagged and (repo / r).exists())
    assert got == want
    assert gitstate.git_state(repo)["untracked_code"] == want


def _can_name(repo, rel):  # Windows forbids * in file names
    try:
        (repo / rel).touch()
        (repo / rel).unlink()
        return True
    except OSError:
        return False


def test_root_walk_names_no_root_wildcard(repo, monkeypatch):
    """git is never handed a root-level wildcard with --ignored, which it could not prune (the 285H's 2026-11-13
    timeout)."""
    calls, real = [], gitstate._git
    monkeypatch.setattr(gitstate, "_git", lambda r, *a: calls.append(a) or real(r, *a))
    _write(repo, "numpy.pyd", "x\n")
    assert gitstate._untracked_code(repo) == ["numpy.pyd"]
    ignored_calls = [a for a in calls if "--ignored" in a]
    assert len(ignored_calls) == 1
    specs = ignored_calls[0][ignored_calls[0].index("--") + 1:]
    assert ":(literal)numpy.pyd" in specs
    assert not [s for s in specs if s.startswith(":(glob)") or "*" in s]


def test_root_listing_failure_is_a_git_state_error(repo, monkeypatch):
    def boom(_):
        raise PermissionError("denied")
    monkeypatch.setattr(gitstate.os, "scandir", boom)
    with pytest.raises(gitstate.GitStateError):
        gitstate.git_state(repo)
