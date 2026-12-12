"""analysis/h1h2_launch.py, the H1/H2 run's launcher (section 15 item 1, step 2), on temporary git repositories with
the launcher's and the runner's roots pointed into them: no loop record is read, and no run is started on one. The
child commands of the exit-code tests are stand-ins (``sys.executable -c ...``); the two real commands are asserted as
tuples and never run. Tests that would set the pytest process's own priority replace ``set_idle``; the real call and
the child's inheritance of Idle are tested in a fresh process.

Needs #158's ``analysis/b1_check.py`` (the wrapper the launcher reuses); until #158 merges, this file is skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

b1 = pytest.importorskip("analysis.b1_check", reason="#158's analysis/b1_check.py is not merged yet")

from analysis import h1h2 as H  # noqa: E402
from analysis import h1h2_launch as L  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402
from harness.gitstate import FROZEN_INPUTS, GitStateError  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FROZEN_PREREG = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
IDLE, NORMAL = 0x40, 0x20  # kernel32's IDLE_PRIORITY_CLASS and NORMAL_PRIORITY_CLASS
REAL_SET_IDLE, REAL_RUN_CHILD = L.set_idle, b1.run_child  # before any fixture replaces them
GIT = ("git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "core.autocrlf=false")


# a temporary repository, the launcher's and the runner's roots in it --------------------------------------------------
def git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          timeout=120).stdout.strip()


def make_repo(root: Path, *, ignore_raw: bool = True) -> tuple[Path, str]:
    """A git repository holding what the runner's clean-tree rule reads: the two configs (run inputs), the frozen run
    input, results/costs.csv and one tracked .py file; results/raw/ gitignored unless ``ignore_raw`` is false.
    Returns (the repository, its HEAD)."""
    repo = root / "repo"
    files = {".gitignore": ("results/raw/\n" if ignore_raw else "") + "__pycache__/\n*.py[cod]\n",
             "harness/configs/m2-f1-grid.json": "{}\n", "harness/configs/m2-controls.json": "{}\n",
             "results/costs.csv": "timestamp_utc,run_id\n", "analysis/tracked.py": "x = 1\n",
             **{p: "frozen\n" for p in FROZEN_INPUTS}}
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "fixture")
    return repo, git(repo, "rev-parse", "HEAD")


def point_roots(monkeypatch, repo: Path) -> None:
    monkeypatch.setattr(L, "REPO", repo)
    monkeypatch.setattr(H, "REPO", repo)
    monkeypatch.setattr(H, "CONFIGS", {H.LUNA_RUN: repo / "harness" / "configs" / "m2-f1-grid.json",
                                       H.CONTROLS_RUN: repo / "harness" / "configs" / "m2-controls.json"})
    monkeypatch.setattr(H, "OUT_ROOT", repo / "results" / "raw" / "h1h2")
    monkeypatch.setattr(H, "SYNTHETIC_ROOT", repo / "results" / "raw" / "h1h2-synthetic")
    monkeypatch.setattr(H, "STATES_ROOT", repo / "results" / "raw" / "h1h2-states")


@pytest.fixture(autouse=True)
def _from_repo(monkeypatch):
    """The launcher refuses unless run from its checkout's root (section 16 item 3): each test starts there, as in
    #158's tests; those that test another working folder change to it after this."""
    monkeypatch.chdir(b1.REPO)


class Env:
    def __init__(self, repo: Path, head: str, calls: list):
        self.repo, self.head, self.calls = repo, head, calls
        self.status = repo / "results" / "raw" / "h1h2-launch" / "m2-h1h2-interim"


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    """A temporary repository at a clean HEAD, the roots in it, ``set_idle`` and ``run_child`` replaced by
    recorders (the child is not started, and the pytest process's priority is not touched)."""
    repo, head = make_repo(tmp_path)
    point_roots(monkeypatch, repo)
    calls: list = []
    monkeypatch.setattr(L, "set_idle", lambda: calls.append(("idle",)))

    def child(cmd, status_dir, *, cwd=None):
        calls.append(("child", tuple(cmd), Path(status_dir), cwd))
        return 0, True
    monkeypatch.setattr(b1, "run_child", child)
    return Env(repo, head, calls)


def call(capsys, argv) -> tuple[int, str, str]:
    code = L.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def interim_argv(e: Env, **over) -> list[str]:
    a = {"--commit": e.head, "--status-dir": str(e.status), **over}
    return ["interim", *[x for k, v in a.items() if v is not None for x in (k, v)]]


def dry_argv(e: Env, run_id: str = "dry-rehearsal", **over) -> list[str]:
    a = {"--commit": e.head, "--run-id": run_id, "--status-dir": str(e.status.parent / run_id), **over}
    return ["dry-run", *[x for k, v in a.items() if v is not None for x in (k, v)]]


# the two commands, from constants -------------------------------------------------------------------------------------
def test_the_two_commands_are_built_from_constants():
    hexa = "a" * 40
    assert (L.INTERIM_RUN_ID, pf.FROZEN_PREREG_SHA256) == ("m2-h1h2-interim", FROZEN_PREREG)
    assert L.interim_command(hexa) == ("uv", "run", "python", "-m", "analysis.h1h2", "interim", "--input-run",
                                       "m2-f1-grid", "--input-run", "m2-controls", "--prereg-version", FROZEN_PREREG,
                                       "--run-id", "m2-h1h2-interim", "--commit", hexa)
    assert L.dry_run_command("dry-x") == ("uv", "run", "python", "-m", "analysis.h1h2", "interim", "--synthetic",
                                          "--run-id", "dry-x")


def test_the_runner_takes_both_commands_as_they_are(tmp_path, monkeypatch):
    """The runner's own command-line checks accept both commands (its roots in tmp_path): the interim's as a real
    run at B = 20,000, the dry run's as a dry run."""
    for name in ("OUT_ROOT", "SYNTHETIC_ROOT", "STATES_ROOT"):
        monkeypatch.setattr(H, name, tmp_path / name)
    real = H._parser().parse_args(list(L.interim_command("a" * 40)[5:]))
    assert H._check_arguments(real) == (H.PRIMARY_B, tmp_path / "OUT_ROOT" / "m2-h1h2-interim")
    dry = H._parser().parse_args(list(L.dry_run_command("dry-x")[5:]))
    assert H._check_arguments(dry) == (H.PRIMARY_B, tmp_path / "OUT_ROOT" / "dry-x")


@pytest.mark.parametrize("which", ["interim", "dry-run"])
def test_the_child_gets_exactly_the_constant_command_and_nothing_else(env, capsys, which):
    argv = interim_argv(env) if which == "interim" else dry_argv(env)
    code, out, err = call(capsys, argv)
    assert (code, out, err) == (0, "", "")
    (_, cmd, status, cwd), = [c for c in env.calls if c[0] == "child"]
    want = L.interim_command(env.head) if which == "interim" else L.dry_run_command("dry-rehearsal")
    assert cmd == want and cwd == env.repo
    assert str(status) not in cmd and (which == "interim") == (env.head in cmd)  # the dry child gets no commit


# Idle, then the child -------------------------------------------------------------------------------------------------
def test_idle_is_set_after_the_checks_and_before_the_child(env, capsys):
    assert call(capsys, interim_argv(env))[0] == 0
    assert [c[0] for c in env.calls] == ["idle", "child"]
    assert env.status.is_dir()  # made by private_files before Idle and the child


CHILD = r"""
import ctypes, json, subprocess, sys
from ctypes import wintypes
k = ctypes.WinDLL("kernel32")
k.GetCurrentProcess.restype = wintypes.HANDLE
k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = (wintypes.HANDLE,), wintypes.DWORD
mine = k.GetPriorityClass(k.GetCurrentProcess())
grand = subprocess.run([sys.executable, "-c", "import ctypes; from ctypes import wintypes; "
                        "k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = wintypes.HANDLE; "
                        "k.GetPriorityClass.argtypes = (wintypes.HANDLE,); "
                        "k.GetPriorityClass.restype = wintypes.DWORD; "
                        "print(k.GetPriorityClass(k.GetCurrentProcess()))"], capture_output=True, text=True)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump({"child": mine, "grandchild": int(grand.stdout.strip())}, f)
"""

LAUNCH = r"""
import ctypes, json, sys
from ctypes import wintypes
from pathlib import Path
from analysis import h1h2 as H
from analysis import h1h2_launch as L
k = ctypes.WinDLL("kernel32")
k.GetCurrentProcess.restype = wintypes.HANDLE
k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = (wintypes.HANDLE,), wintypes.DWORD
before = k.GetPriorityClass(k.GetCurrentProcess())
args = json.loads(sys.argv[1])
repo = Path(args["repo"])
L.REPO = H.REPO = repo
H.CONFIGS = {H.LUNA_RUN: repo / "harness/configs/m2-f1-grid.json",
             H.CONTROLS_RUN: repo / "harness/configs/m2-controls.json"}
H.OUT_ROOT, H.SYNTHETIC_ROOT = repo / "results/raw/h1h2", repo / "results/raw/h1h2-synthetic"
L.interim_command = lambda commit: (sys.executable, "-c", args["child"], args["report"])
code = L.main(["interim", "--commit", args["head"], "--status-dir", args["status"]])
Path(args["code"]).write_text(json.dumps({"code": code, "before": before}), encoding="utf-8")
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Idle is kernel32's priority class (Windows only)")
def test_in_a_fresh_process_the_launcher_sets_idle_and_the_child_and_its_child_inherit_it(tmp_path):
    """The real ``set_idle``, in a fresh process (so the pytest process's priority is untouched) started at Normal
    priority whatever pytest's own is (so a launcher that sets nothing cannot pass by inheriting an Idle that pytest
    was run at), with a stand-in child that reports its own priority class through ctypes, and that of a process it
    starts, into a tmp file: the launcher Normal before ``main``, both children Idle; the launcher prints nothing and
    exits 0, and run_child's status.json says exit 0 with an empty stderr."""
    repo, head = make_repo(tmp_path)
    status = repo / "results" / "raw" / "h1h2-launch" / "fresh"
    args = {"repo": str(repo), "head": head, "status": str(status), "child": CHILD,
            "report": str(tmp_path / "priority.json"), "code": str(tmp_path / "code.json")}
    p = subprocess.run([sys.executable, "-c", LAUNCH, json.dumps(args)], cwd=REPO, capture_output=True, text=True,
                       timeout=300, env={**os.environ, "BLL_MACHINE": "n100"},
                       creationflags=subprocess.NORMAL_PRIORITY_CLASS)
    assert (p.returncode, p.stdout, p.stderr) == (0, "", ""), p.stderr[-2000:]
    assert json.loads((tmp_path / "code.json").read_text(encoding="utf-8")) == {"code": 0, "before": NORMAL}
    assert json.loads((tmp_path / "priority.json").read_text(encoding="utf-8")) == {"child": IDLE, "grandchild": IDLE}
    assert json.loads((status / "status.json").read_text(encoding="utf-8")) == {"exit_code": 0, "stderr_empty": True}


class FakeKernel32:
    def __init__(self, set_ok: bool, reads: int):
        self.set_ok, self.reads, self.set_to = set_ok, reads, None

    def GetCurrentProcess(self):  # noqa: N802 - kernel32's name
        return -1

    def SetPriorityClass(self, h, cls):  # noqa: N802
        self.set_to = cls
        return 1 if self.set_ok else 0

    def GetPriorityClass(self, h):  # noqa: N802
        return self.reads


@pytest.mark.skipif(sys.platform != "win32", reason="Idle is kernel32's priority class (Windows only)")
@pytest.mark.parametrize("set_ok,reads", [(False, IDLE), (True, NORMAL)], ids=["set-fails", "read-back-not-idle"])
def test_a_failed_idle_refuses_before_the_child_and_removes_the_status_folder(env, capsys, monkeypatch, set_ok,
                                                                               reads):
    fake = FakeKernel32(set_ok, reads)
    monkeypatch.setattr(L, "set_idle", REAL_SET_IDLE)
    monkeypatch.setattr(L, "_kernel32", lambda: fake)
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.NOT_IDLE}\n")
    assert fake.set_to == IDLE and not [c for c in env.calls if c[0] == "child"]
    assert not (env.repo / "results" / "raw").exists()  # the folders it made, removed (#158's _unmake)


def test_off_windows_idle_refuses(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(b1.Refusal) as e:
        REAL_SET_IDLE()
    assert str(e.value) == L.NOT_IDLE


# exit codes, status.json, nothing printed -----------------------------------------------------------------------------
@pytest.mark.parametrize("script,child,code,empty", [("import sys; sys.exit(0)", 0, 0, True),
                                                     ("import sys; sys.exit(1)", 1, 1, True),
                                                     ("import sys; sys.exit(3)", 3, 1, True),
                                                     ("import sys; sys.stderr.write('x'); sys.exit(0)", 0, 1, False)],
                         ids=["exit-0", "exit-1", "exit-3", "stderr-written"])
def test_exit_codes_and_the_status_json_run_child_writes(env, capsys, monkeypatch, script, child, code, empty):
    """The real ``run_child`` on a stand-in child: the launcher exits 0 only for a child's exit 0 with an empty
    stderr, else 1; DIR holds run_child's started, stdout.txt, stderr.txt and status.json; nothing is printed."""
    monkeypatch.setattr(b1, "run_child", REAL_RUN_CHILD)
    monkeypatch.setattr(L, "interim_command", lambda commit: (sys.executable, "-c", script))
    rc, out, err = call(capsys, interim_argv(env))
    assert (rc, out, err) == (code, "", "")
    assert sorted(p.name for p in env.status.iterdir()) == ["started", "status.json", "stderr.txt", "stdout.txt"]
    assert json.loads((env.status / "status.json").read_text(encoding="utf-8")) == \
        {"exit_code": child, "stderr_empty": empty}
    assert (env.status / "started").read_text(encoding="utf-8") == b1.STARTED


# refusals: exit 2, one fixed line, nothing started --------------------------------------------------------------------
def assert_refused(e: Env, capsys, argv, text: str, *, secrets=()) -> None:
    code, out, err = call(capsys, argv)
    assert (code, out, err) == (2, "", f"refused: {text}\n")
    for s in (e.head, str(e.repo), str(e.status), *secrets):  # no path, hash or value
        assert s not in err
    assert not [c for c in e.calls if c[0] in ("idle", "child")]
    assert not e.status.exists() and not (e.repo / "results" / "raw" / "h1h2-launch").exists()


@pytest.mark.parametrize("argv", [
    lambda e: [], lambda e: ["interim"], lambda e: ["evaluate", "--commit", e.head],
    lambda e: interim_argv(e, **{"--status-dir": None}), lambda e: interim_argv(e, **{"--commit": None}),
    lambda e: [*interim_argv(e), "--run-id", "dry-x"], lambda e: [*interim_argv(e), "--bogus"],
    lambda e: [*interim_argv(e), "--help"], lambda e: ["--help"], lambda e: dry_argv(e, **{"--run-id": None}),
    lambda e: [*interim_argv(e), "--status", "x"],
])
def test_a_command_line_not_of_the_form_refuses(env, capsys, argv):
    assert_refused(env, capsys, argv(env), L.FORM)


@pytest.mark.parametrize("bad", ["abc", "A" * 40, "g" * 40, "a" * 39, "a" * 41, "a" * 40 + "\n", ""])
@pytest.mark.parametrize("which", ["interim", "dry-run"])
def test_a_commit_that_is_not_40_lower_case_hex_refuses(env, capsys, bad, which):
    argv = interim_argv(env, **{"--commit": bad}) if which == "interim" else dry_argv(env, **{"--commit": bad})
    assert_refused(env, capsys, argv, L.BAD_COMMIT)


@pytest.mark.parametrize("run_id", ["x", "Dry-x", "dryx", "m2-h1h2-interim", "dry-../x", "dry-x\n", "dry-" + "a" * 80,
                                    "dry-x y"])
def test_a_dry_run_id_that_is_not_the_runners_with_the_dry_prefix_refuses(env, capsys, run_id):
    argv = dry_argv(env, run_id, **{"--status-dir": str(env.status)})
    assert_refused(env, capsys, argv, L.BAD_DRY_ID)


@pytest.mark.parametrize("where", [lambda e: e.repo.parent / "elsewhere" / "status",
                                   lambda e: e.repo / "results" / "raw",
                                   lambda e: e.repo / "results" / "status",
                                   lambda e: e.repo / "results" / "raw" / ".." / "status",
                                   lambda e: e.repo / "results" / "raw" / "status",
                                   lambda e: e.repo / "results" / "raw" / "h1h2-launch",
                                   lambda e: e.repo / "results" / "raw" / "h1h2-launch" / "x" / "..",
                                   lambda e: e.repo / "results" / "raw" / "h1h2-launch" / "a" / "b",
                                   lambda e: e.repo / "results" / "raw" / "h1h2-launch" / "a" / ".." / ".." / "x",
                                   lambda e: e.repo / "results" / "raw" / "h1h2" / "h1h2-launch" / "x",
                                   lambda e: e.repo / "results" / "raw" / "loops" / "m2-f1-grid" / "loops" /
                                   "pool-000-d0-n2000-f1" / "h1h2-launch" / "x",
                                   lambda e: e.repo.parent / "elsewhere" / "results" / "raw" / "h1h2-launch" / "x"])
@pytest.mark.parametrize("which", ["interim", "dry-run"])
def test_a_status_folder_not_directly_under_h1h2_launch_refuses(env, capsys, where, which):
    """Section 16 item 2: DIR must be a new folder directly under results/raw/h1h2-launch/, for the real run and the
    dry run alike."""
    over = {"--status-dir": str(where(env))}
    assert_refused(env, capsys, interim_argv(env, **over) if which == "interim" else dry_argv(env, **over),
                   L.STATUS_DIR)


def test_the_slip_to_the_runs_own_output_folder_refuses_and_uses_up_no_run_id(env, capsys):
    """Section 16 item 2's first slip: the run's own output folder (results/raw/h1h2/m2-h1h2-interim, one word from
    the entry's DIR) as DIR refuses before anything is made, so the run's output folder is never made."""
    slip = Path(H.OUT_ROOT) / L.INTERIM_RUN_ID
    assert slip == env.repo / "results" / "raw" / "h1h2" / "m2-h1h2-interim"
    assert_refused(env, capsys, interim_argv(env, **{"--status-dir": str(slip)}), L.STATUS_DIR)
    assert not slip.exists() and not (env.repo / "results" / "raw").exists()
    assert call(capsys, interim_argv(env))[0] == 0  # the run id is still free: the entry's DIR then launches


def test_the_slip_into_a_loops_folder_refuses_before_anything_is_made(env, capsys):
    """Section 16 item 2's second slip: a folder inside a loops folder (held loop records) as DIR refuses, and the
    loops folder gets nothing."""
    loop = env.repo / "results" / "raw" / "loops" / "m2-f1-grid" / "loops" / "pool-000-d0-n2000-f1"
    loop.mkdir(parents=True)
    before = sorted(p.name for p in loop.iterdir())
    for slip in (loop / "h1h2-launch", loop / "m2-h1h2-interim"):
        assert_refused(env, capsys, interim_argv(env, **{"--status-dir": str(slip)}), L.STATUS_DIR)
    assert sorted(p.name for p in loop.iterdir()) == before == []


@pytest.mark.skipif(sys.platform != "win32", reason="a junction (mklink /J) is Windows'")
def test_a_link_made_at_h1h2_launch_refuses(env, capsys):
    """Claude's reading of "directly under results/raw/h1h2-launch/" (under the folder of that name itself, not under
    a folder that a link of that name points to): results/raw/h1h2-launch made beforehand as a junction to
    results/raw/h1h2 refuses the entry's DIR (which would be the run's own output folder) and the slip, and makes
    nothing there."""
    target = Path(H.OUT_ROOT)
    target.mkdir(parents=True)
    link = env.repo / "results" / "raw" / "h1h2-launch"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True,
                   timeout=60)
    try:
        for status in (env.status, target / L.INTERIM_RUN_ID):
            code, out, err = call(capsys, interim_argv(env, **{"--status-dir": str(status)}))
            assert (code, out, err) == (2, "", f"refused: {L.STATUS_DIR}\n") and not env.calls
        assert list(target.iterdir()) == []
    finally:
        os.rmdir(link)  # the junction only, not its target


@pytest.mark.skipif(sys.platform != "win32", reason="a junction (mklink /J) is Windows'")
def test_a_dangling_link_at_the_status_folder_refuses(env, capsys):
    """DIR must be new: a junction already at DIR, whose target under results/raw/h1h2-launch/ does not exist, refuses
    (os.path.lexists on DIR as given, not exists), and its target is not made."""
    gone = env.status.parent / "gone"
    env.status.parent.mkdir(parents=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(env.status), str(gone)], check=True, capture_output=True,
                   timeout=60)
    try:
        code, out, err = call(capsys, interim_argv(env))
        assert (code, out, err) == (2, "", f"refused: {L.STATUS_DIR}\n") and not env.calls and not gone.exists()
    finally:
        os.rmdir(env.status)  # the junction only


@pytest.mark.parametrize("spell", [str.upper, lambda s: s.replace("\\", "/"), lambda s: s[0].lower() + s[1:]],
                         ids=["upper-case", "forward-slashes", "lower-case-drive"])
def test_other_spellings_of_the_entrys_status_folder_launch(env, capsys, spell):
    """The DIR rule compares normcase'd resolved paths: another spelling of the entry's DIR launches."""
    assert call(capsys, interim_argv(env, **{"--status-dir": spell(str(env.status))}))[0] == 0
    assert env.status.is_dir()


@pytest.mark.skipif(sys.platform != "win32", reason="a junction (mklink /J) is Windows'")
def test_a_results_raw_that_is_a_link_is_followed(env, capsys):
    """results/raw itself a junction (to a folder git ignores): the entry's DIR still launches, into the target."""
    target = env.repo / "results" / "raw-target"
    target.mkdir()
    with open(env.repo / ".git" / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
        f.write("results/raw-target/\n")
    link = env.repo / "results" / "raw"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True, timeout=60)
    try:
        code, out, err = call(capsys, interim_argv(env))
        assert (code, out, err) == (0, "", "")
        assert (target / "h1h2-launch" / "m2-h1h2-interim").is_dir()
    finally:
        os.rmdir(link)  # the junction only


def test_the_status_folder_check_comes_before_the_tree_check(env, capsys):
    """The docstring's order: the DIR rule refuses before the HEAD and tree check runs (a dirty tree, and the slip)."""
    _edit_tracked(env)
    assert_refused(env, capsys, interim_argv(env, **{"--status-dir": str(Path(H.OUT_ROOT) / L.INTERIM_RUN_ID)}),
                   L.STATUS_DIR)


def test_the_dry_runs_own_output_folder_as_its_status_folder_refuses(env, capsys):
    for root in (H.OUT_ROOT, H.SYNTHETIC_ROOT):
        slip = Path(root) / "dry-rehearsal"
        assert_refused(env, capsys, dry_argv(env, **{"--status-dir": str(slip)}), L.STATUS_DIR)
        assert not slip.exists()


def test_a_relative_status_folder_resolves_from_the_working_folder(env, capsys, monkeypatch, tmp_path):
    """The entry's relative ``--status-dir``: directly under results/raw/h1h2-launch/ only when run from the
    checkout's root. (The launcher refuses any other working folder first, section 16 item 3; that check is the own-
    checkout tests' and is replaced here, so that the path rule is seen on its own.)"""
    monkeypatch.setattr(L, "own_checkout", lambda: None)
    rel = "results/raw/h1h2-launch/m2-h1h2-interim"
    monkeypatch.chdir(tmp_path)
    assert_refused(env, capsys, interim_argv(env, **{"--status-dir": rel}), L.STATUS_DIR)
    monkeypatch.chdir(env.repo)
    assert call(capsys, interim_argv(env, **{"--status-dir": rel}))[0] == 0 and env.status.is_dir()


def test_an_existing_status_folder_refuses(env, capsys):
    env.status.mkdir(parents=True)
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.STATUS_DIR}\n")
    assert not env.calls and sorted(p.name for p in env.status.parent.iterdir()) == [env.status.name]


def test_an_existing_status_file_refuses(env, capsys):
    env.status.parent.mkdir(parents=True)
    env.status.write_text("", encoding="utf-8")
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.STATUS_DIR}\n") and not env.calls
    assert env.status.is_file()


# section 16 item 3: the working folder, the launcher's, #158's script's and the runner's checkouts are one ------------
def _elsewhere(tmp_path: Path) -> Path:
    other = tmp_path / "other-checkout"
    (other / "analysis").mkdir(parents=True, exist_ok=True)
    return other


def test_the_four_folders_are_one_here(env, capsys):
    """The tests run from this checkout's root, with this checkout's launcher, #158's script and runner."""
    assert os.path.normcase(str(Path.cwd().resolve())) == os.path.normcase(str(REPO))
    L.own_checkout()
    assert call(capsys, interim_argv(env))[0] == 0


def test_other_spellings_of_this_checkout_are_one_folder(env, capsys, monkeypatch):
    """own_checkout compares resolved, normcase'd folders: '..' and case in a module's path name the same checkout."""
    monkeypatch.setattr(L, "__file__", str(REPO / "analysis" / ".." / "analysis" / "h1h2_launch.py").upper())
    monkeypatch.setattr(H, "__file__", str(REPO / "tests" / ".." / "analysis" / "h1h2.py"))
    assert call(capsys, interim_argv(env))[0] == 0


def _cwd_elsewhere(monkeypatch, tmp_path):
    monkeypatch.chdir(_elsewhere(tmp_path))


def _launcher_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(L, "__file__", str(_elsewhere(tmp_path) / "analysis" / "h1h2_launch.py"))


def _b1_elsewhere(monkeypatch, tmp_path):
    # #158's script from another checkout, and the working folder that checkout (so its own _own_folder passes)
    other = _elsewhere(tmp_path)
    monkeypatch.setattr(b1, "REPO", other.resolve())
    monkeypatch.chdir(other)


def _b1_only_elsewhere(monkeypatch, tmp_path):
    # #158's script from another checkout, the working folder, the launcher and the runner left here
    monkeypatch.setattr(b1, "REPO", _elsewhere(tmp_path).resolve())


def _runner_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "__file__", str(_elsewhere(tmp_path) / "analysis" / "h1h2.py"))


@pytest.mark.parametrize("move", [_cwd_elsewhere, _launcher_elsewhere, _b1_only_elsewhere, _b1_elsewhere,
                                  _runner_elsewhere],
                         ids=["working-folder", "launcher", "b1-check-only", "b1-check-and-working-folder",
                              "runner"])
@pytest.mark.parametrize("argv", [interim_argv, dry_argv, lambda e: ["--help"]], ids=["interim", "dry-run", "form"])
def test_one_folder_from_elsewhere_refuses_first_with_one_fixed_line(env, capsys, monkeypatch, tmp_path, move,
                                                                     argv):
    """Each of the four from another checkout (and #158's script together with the working folder, so that its own
    ``_own_folder`` passes) refuses with the one fixed line, before the other checks (a command line not of the form
    included) and before anything is made or started."""
    move(monkeypatch, tmp_path)
    assert_refused(env, capsys, argv(env), L.NOT_OWN, secrets=(str(tmp_path),))


def test_a_status_folder_git_does_not_ignore_refuses(tmp_path, monkeypatch, capsys):
    repo, head = make_repo(tmp_path, ignore_raw=False)
    point_roots(monkeypatch, repo)
    calls: list = []
    monkeypatch.setattr(L, "set_idle", lambda: calls.append("idle"))
    status = repo / "results" / "raw" / "h1h2-launch" / "x"
    code, out, err = call(capsys, ["interim", "--commit", head, "--status-dir", str(status)])
    assert (code, out, calls) == (2, "", [])
    assert err == "refused: an output path is not in a gitignored folder that holds no tracked file; nothing ran\n"
    assert not (repo / "results" / "raw").exists()


@pytest.mark.parametrize("which", ["interim", "dry-run"])
def test_head_not_the_commit_refuses(env, capsys, which):
    other = "0" * 40
    argv = interim_argv(env, **{"--commit": other}) if which == "interim" else dry_argv(env, **{"--commit": other})
    assert_refused(env, capsys, argv, L.TREE["commit"])


def _edit_tracked(e: Env) -> None:
    (e.repo / "analysis" / "tracked.py").write_text("x = 2\n", encoding="utf-8")


def _rewrite_costs(e: Env) -> None:
    (e.repo / "results" / "costs.csv").write_text("rewritten\n", encoding="utf-8")


def _untracked_code(e: Env) -> None:
    (e.repo / "analysis" / "stray.py").write_text("y = 1\n", encoding="utf-8")


def _untracked_root_module(e: Env) -> None:
    (e.repo / "numpy.py").write_text("", encoding="utf-8")


@pytest.mark.parametrize("plant,code", [(_edit_tracked, "dirty-tree"), (_rewrite_costs, "dirty-tree"),
                                        (_untracked_code, "untracked-code"),
                                        (_untracked_root_module, "untracked-code")])
@pytest.mark.parametrize("which", ["interim", "dry-run"])
def test_a_tree_that_is_not_clean_by_the_runners_rule_refuses(env, capsys, plant, code, which):
    plant(env)
    assert_refused(env, capsys, interim_argv(env) if which == "interim" else dry_argv(env), L.TREE[code])


def test_appended_cost_rows_and_changes_under_results_do_not_refuse(env, capsys):
    """The runner's rule: results/costs.csv may have rows appended, and changes under results/ are not edits."""
    with open(env.repo / "results" / "costs.csv", "a", encoding="utf-8", newline="\n") as f:
        f.write("2026-11-03T00:00:00Z,x\n")
    (env.repo / "results" / "notes.txt").write_text("x\n", encoding="utf-8")
    assert call(capsys, interim_argv(env))[0] == 0


def test_the_tree_check_is_the_runners_own_function(env, capsys, monkeypatch):
    seen = []
    real = H.check_tree

    def spy(commit):
        seen.append(commit)
        return real(commit)
    monkeypatch.setattr(H, "check_tree", spy)
    assert call(capsys, interim_argv(env))[0] == 0 and seen == [env.head]


def test_git_failing_refuses(env, capsys, monkeypatch):
    def boom():
        raise GitStateError("git status exited 128: a secret path")
    monkeypatch.setattr(H, "_git_state", boom)
    assert_refused(env, capsys, interim_argv(env), L.TREE["git"], secrets=("secret",))


def test_the_runs_output_folder_existing_refuses(env, capsys):
    (Path(H.OUT_ROOT) / L.INTERIM_RUN_ID).mkdir(parents=True)
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.RUN_USED}\n") and not env.calls
    assert not env.status.exists()


@pytest.mark.parametrize("root", ["OUT_ROOT", "SYNTHETIC_ROOT"])
def test_a_used_dry_run_id_refuses(env, capsys, root):
    (Path(getattr(H, root)) / "dry-rehearsal").mkdir(parents=True)
    code, out, err = call(capsys, dry_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.DRY_USED}\n") and not env.calls


def test_a_missing_program_refuses(env, capsys, monkeypatch):
    monkeypatch.setattr(L, "interim_command", lambda commit: ("no-such-program-h1h2-launch", "x"))
    assert_refused(env, capsys, interim_argv(env), L.NO_PROGRAM)


def test_a_child_that_cannot_start_refuses_and_leaves_started_without_status_json(env, capsys, monkeypatch):
    def cannot(cmd, status_dir, *, cwd=None):
        with open(Path(status_dir) / "started", "x", encoding="utf-8") as f:
            f.write(b1.STARTED)
        raise b1.Refusal("the evaluator's command could not be started; the status folder holds no status.json")
    monkeypatch.setattr(b1, "run_child", cannot)
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.NOT_STARTED}\n")
    assert sorted(p.name for p in env.status.iterdir()) == ["started"]


def test_an_unexpected_error_refuses_with_its_text_unprinted_and_removes_what_it_made(env, capsys, monkeypatch):
    def boom():
        raise RuntimeError("a secret value 987654.321")
    monkeypatch.setattr(L, "set_idle", boom)  # after private_files has made the status folder
    code, out, err = call(capsys, interim_argv(env))
    assert (code, out, err) == (2, "", f"refused: {L.UNEXPECTED}\n")
    assert not (env.repo / "results" / "raw").exists()


@pytest.mark.parametrize("args,line", [(("interim", "--bogus"), L.FORM), (("--help",), L.FORM), ((), L.FORM),
                                       (("interim", "--commit", "zzz", "--status-dir", "x"), L.BAD_COMMIT)])
def test_the_m_route_in_a_fresh_process_prints_one_fixed_line(args, line):
    """``python -m analysis.h1h2_launch`` in a fresh process: each refused at its command line, before any folder is
    read or made, with one fixed line on stderr and nothing on stdout."""
    p = subprocess.run([sys.executable, "-m", "analysis.h1h2_launch", *args], cwd=REPO, capture_output=True, text=True,
                       timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})
    assert (p.returncode, p.stdout, p.stderr) == (2, "", f"refused: {line}\n")


# section 15 item 13: the limits, named --------------------------------------------------------------------------------
LIMITS = ("``.pyc``", "``__pycache__``", "``.pyw``", "``__init__``", ".git/info/exclude", "-X pycache_prefix",
          "read-only probe")


def test_the_docstring_names_item_13s_limits():
    text = " ".join(L.__doc__.split())
    assert "section 15 item 13" in text and all(x in text for x in LIMITS)
    # the review (section 15): #158's words, since harness.gitstate misses a .pyw in any folder outside the code
    # folders, a root folder's __init__.pyw included, not only at the root
    # and item 13's correction (2026-11-03): an ignored .pyw inside a code folder is missed too
    assert ("counts as code neither a ``.pyc`` file outside ``__pycache__`` nor a ``.pyw`` file that lies outside the "
            "code folders (at the root, or as a root folder's ``__init__``) or that git ignores inside them." in text)
    assert "``.pyw`` file at the repository root" not in text and "``__init__``) as code" not in text


# section 16 item 4: a program file in the root, named -----------------------------------------------------------------
def test_the_docstring_names_section_16_item_4s_route():
    text = " ".join(L.__doc__.split())
    assert "section 16 item 4" in text
    assert ("Nor do that rule and that probe see a program file in the checkout's root folder" in text)
    assert ("When ``cmd.exe`` or Python starts a program by name, Windows looks in the current folder before the "
            "system path" in text)
    assert all(x in text for x in ("``uv.exe``", "``uv.bat``", "``git.exe``", "``bottomless.detach``",
                                   "a fake ``git`` could make a changed tree look clean",
                                   "second read-only line, right after the probe",
                                   "a file placed after the check is not seen"))


# the 285H's wording on when the root is searched (its Nov 4 01:56 UTC post, difference 1) -----------------------------
def test_the_docstring_says_when_the_root_is_searched():
    text = " ".join(L.__doc__.split())
    assert ("Windows looks in the current folder before the system path, unless the environment sets "
            "``NoDefaultCurrentDirectoryInExePath``." in text)
    assert ("Such a job takes its environment from Windows' stored settings, not from the launching shell, and "
            "neither the 285H nor the N100 stores the variable there, so the job searches the root even when that "
            "shell sets it." in text)
    assert ("``states``, run in the foreground from the root, looks up ``git`` by name too, and searches the root "
            "only when its shell does not set the variable." in text)
    assert "(the tree checks', among others)" in text
    assert "in a job that ``bottomless.detach`` starts through WMI" in text
    assert ("The same holds for ``bottomless.detach`` itself, run in the foreground from the root: it starts "
            "``powershell`` (for ``start`` and ``alive()``, which ``stop`` and ``status`` also call) and "
            "``taskkill`` (for ``stop``) by name." in text)
    assert "the same way" not in text


# section 17 item 1: what the checks trust -----------------------------------------------------------------------------
def test_the_docstring_names_what_the_checks_trust():
    text = " ".join(L.__doc__.split())
    assert ("The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git "
            "ignores. Everything else is trusted, not checked, for example: the venv (its ``Scripts`` folder, "
            "first on ``PATH`` under ``uv run``, and its packages), uv's Python folder, every folder on ``PATH`` "
            "up to and including those that hold ``git``, ``uv``, ``docker`` and ``powershell``, and "
            "PowerShell's module folders. A program, script or module placed in any of them can run in place "
            "of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package "
            "there can change the code that runs (section 17 item 1)." in text)
