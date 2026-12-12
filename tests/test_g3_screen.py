"""analysis/g3_screen.py, G3's privacy screen (docs/g3-runbook.md section 1, item 7; Gap 6; 6.3, B1): it prints only
its fixed true-or-false lines, each kind planted in each group flips its own line alone, the strings that must stay
true do, nothing it matched or counted reaches its output, and every rule it states refuses with one fixed line and
nothing left behind.

On synthetic files under tmp_path only: a temporary git repository as the module's ``REPO`` and the working folder,
with a synthetic results/costs.csv (committed, then held rows appended), synthetic run folders and other text files,
a synthetic .env and terms file, and synthetic user-name sources (``getpass.getuser``, the environment, the home
folder, the repository's own git config and origin; git reads no global or system configuration). Every key variable
the runner names is removed from the environment or set to a synthetic value. No real file, key or record is read.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import b1_check as b1c
from analysis import g3_cost_check as gcc
from analysis import g3_screen as gs
from harness import llm, runner

REPO = Path(__file__).resolve().parents[1]
USER = "zqxuser"
GIT_NAME, GIT_EMAIL, OWNER, EXTRA_TERM = "Zqxfirst Zqxlast", "zqx.mail@example.org", "zqxowner", "zqxextra"
ENV_KEY, DOTENV_KEY = "envvalue-for-the-screen-01", "dotenvvalue-for-screen-02"  # synthetic key values
PLANTED_COUNT = "98765"
PLANTED_TEXT = "PLANTED-98765"
# strings that must stay true in every group (brief item 3; amendment E's two)
STAY_TRUE = [
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "4389560f4acc85374828fd72de5980da36e4b753",
    "2026-11-25T12:34:56.789012+00:00", "https://deepinfra.com/zai-org/GLM-5.3", "~/bottomless/results/raw",
    "results/raw/loops/x", "harness/configs/m3-real-greedy.json", "claude-haiku-5-5", "zai-org/GLM-5.3", "gpt-6-luna",
    "main-pool-000-d0-n200-F1-D1-K100-c2", "m3-real-judge-pilot", "input_tokens", "max_tokens", "[REDACTED]",
    "api_key=[REDACTED]", "Bearer [REDACTED]", "0.0012345678", PLANTED_COUNT, "~\\bottomless\\results\\raw",
    "results\\raw\\loops", "user", "n = 200 / 2,000 / 20,000", "F0/F3/C5", "a.b at example dot org",
]
GROUPS = ("held", "runs", "other")
RUNS = ("m3-real-greedy", "m2-controls")
ARGV = ["--held-costs", "--run-folder", "results/loops/m3-real-greedy", "--run-folder", "results/loops/m2-controls",
        "--tree", "results/g3-held", "--file", "notes/extra.txt", "--terms-file", "ign/terms.txt",
        "--err", "ign/screen.err"]
USAGE = "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"


def _git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


def crow(**kw) -> dict:
    r = dict.fromkeys(llm.COLUMNS, "")
    r.update(run_id="m3-real-judge", milestone="M3", experiment="gate-judge", arm="llm-judge", n_calls=PLANTED_COUNT,
             model_requested="claude-haiku-5-5", provider="anthropic", cost_usd_list="0.0012345678",
             git_commit="4389560f4acc85374828fd72de5980da36e4b753", timestamp_utc="2026-11-25T12:34:56+00:00")
    r.update(kw)
    return r


def meta(extra: dict | None = None) -> dict:
    return {"run_id": "m3-real-greedy", "accepted": int(PLANTED_COUNT), "final_incumbent": "a0042", "T_0": 0.5,
            "notes": STAY_TRUE, "messages": [{"role": "user", "content": "propose an edit"}],
            "input_tokens": 1, "max_tokens": 2, **(extra or {})}


def write_clean(w) -> None:
    """Every screened file in its clean form (the held rows: HEAD's bytes and one appended clean row)."""
    w.costs.write_bytes(w.head)
    llm.append_rows(w.costs, [crow(notes="; ".join(STAY_TRUE))])
    for run in RUNS:
        d = w.repo / "results" / "loops" / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(meta(), indent=1), encoding="utf-8")
        (d / "partition.json").write_text(json.dumps({"loops": STAY_TRUE[10:12], "machine": "h285"}), encoding="utf-8")
        lines = [json.dumps({"type": t, "utc": STAY_TRUE[2], "notes": STAY_TRUE}) for t in ("start", "end")]
        (d / "sessions.jsonl").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    held = w.repo / "results" / "g3-held" / "run1"
    held.mkdir(parents=True, exist_ok=True)
    (held / "summary.md").write_text("# held\n\n" + "\n".join(f"- {s}" for s in STAY_TRUE)
                                     + "\n- ~\\\\bottomless\\\\results\\\\raw and results\\\\raw\\\\loops\n",
                                     encoding="utf-8")
    (held / "out.json").write_text(json.dumps({"strings": STAY_TRUE, "role": "user"}), encoding="utf-8")
    (held / "rows.jsonl").write_text(json.dumps({"x": STAY_TRUE[:5]}) + "\n\n" + json.dumps({"y": 1}) + "\n",
                                     encoding="utf-8")
    (held / "SHA256SUMS").write_text(f"{STAY_TRUE[0]}  results/g3-held/run1/out.json\n", encoding="utf-8")
    (w.repo / "notes").mkdir(exist_ok=True)
    (w.repo / "notes" / "extra.txt").write_text("\n".join(STAY_TRUE) + "\n", encoding="utf-8")


@pytest.fixture
def w(tmp_path, monkeypatch):
    """The temporary checkout (see the module docstring), its clean files written, the module's ``REPO`` and the
    working folder set to it, the synthetic user-name sources and key values in place."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    (tmp_path / "gitconfig").write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    home = tmp_path / "home" / USER
    home.mkdir(parents=True)
    for v in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(v, str(home))
    for v in gs.USER_VARS:
        monkeypatch.setenv(v, USER)
    monkeypatch.setattr(getpass, "getuser", lambda: USER)
    for name in runner.key_names():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPINFRA_API_KEY", ENV_KEY)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for k, v in (("core.autocrlf", "false"), ("user.name", GIT_NAME), ("user.email", GIT_EMAIL)):
        _git(repo, "config", k, v)
    _git(repo, "remote", "add", "origin", f"https://github.com/{OWNER}/zz-repo.git")
    (repo / ".gitignore").write_text("ign/\nresults/raw/\n.env\nnotes/private/\n", encoding="utf-8")
    (repo / "ign").mkdir()
    (repo / "ign" / "terms.txt").write_text(f"{EXTRA_TERM}\n\n", encoding="utf-8")
    (repo / ".env").write_text(f"# synthetic\nexport OPENAI_API_KEY=\"{DOTENV_KEY}\"\nOTHER=x\n", encoding="utf-8")
    costs = repo / "results" / "costs.csv"
    llm.append_rows(costs, [crow(run_id="m2-f1-grid", milestone="M2", experiment="m2-f1-grid", arm="F1",
                                 notes="committed a.b@example.org C:\\Users\\qqq zqxuser")])
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    ns = SimpleNamespace(repo=repo, costs=costs, head=costs.read_bytes(), err=repo / "ign" / "screen.err")
    write_clean(ns)
    monkeypatch.setattr(gs, "REPO", repo)
    monkeypatch.setattr(gs, "_own_code", lambda: None)
    monkeypatch.chdir(repo)
    return ns


def screen(capsys, argv=None) -> tuple[int, str, str]:
    rc = gs.main(list(ARGV if argv is None else argv))
    o = capsys.readouterr()
    return rc, o.out, o.err


def expect(false=(), groups=GROUPS) -> str:
    out = [f"{gs.GROUPS[g]}: {k}: {'false' if (g, i) in false else 'true'}" for g in groups
           for i, k in enumerate(gs.KINDS)]
    return "".join(x + "\n" for x in out + [f"screen: {'false' if false else 'true'}"])


def tree(root: Path) -> list[tuple[str, ...]]:
    """Everything under ``root`` but .git: a file as (its path, the sha256 of its bytes), a folder as (its path,), so
    a before-and-after comparison covers contents too (a screened file edited in place shows)."""
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        out.append((rel.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file() else (rel.as_posix(),))
    return sorted(out)


def refused(text: str) -> str:
    return f"refused: {text}\n"


# the clean case --------------------------------------------------------------------------------------------------
def test_clean_inputs_print_sixteen_true_lines(w, capsys):
    """All three groups clean, the strings that must stay true in each (sha256 and commit hex, ISO times, a URL, the
    scrubbed home, relative paths, model, loop and run ids, JSON keys, ``"role": "user"``, ``[REDACTED]``, costs and
    counts, and amendment E's ``~\\bottomless\\results\\raw`` and ``results\\raw\\loops`` in JSON text)."""
    before = tree(w.repo)
    rc, out, err = screen(capsys)
    assert (rc, out, err) == (0, expect(), "")
    assert len(out.splitlines()) == 16 and out.endswith("screen: true\n")
    assert tree(w.repo) == before and not w.err.exists()


def test_each_group_alone_and_absolute_paths(w, capsys):
    assert screen(capsys, ["--held-costs", "--err", "ign/e.err"]) == (0, expect(groups=("held",)), "")
    assert screen(capsys, ["--run-folder", str(w.repo / "results" / "loops" / "m2-controls"), "--err",
                           str(w.repo / "ign" / "e.err")]) == (0, expect(groups=("runs",)), "")
    assert screen(capsys, ["--file", "results/g3-held/run1/out.json", "--err", "ign/e.err"]) == \
        (0, expect(groups=("other",)), "")


def test_running_it_twice_gives_the_same_lines(w, capsys):
    assert screen(capsys) == screen(capsys) == (0, expect(), "")


# each kind planted in each group ---------------------------------------------------------------------------------
PATHS, USERS, EMAILS, KEYS, RANDOM = range(5)
PLANTS = [  # (what, the planted text, the lines it flips)
    *((p, p, {PATHS}) for p in ("C:\\Users\\qqq\\x", "C:\\\\Users\\\\qqq\\\\x", "D:/data", "\\\\host\\share",
                                "\\\\?\\C:\\x", "/home/qqq/", "/Users/x/", "/c/Users/x", "file:///C:/x")),
    ("the user and a path", "C:\\Users\\zqxuser\\x", {PATHS, USERS}),
    *((t, t, {USERS}) for t in (USER, "ZqXuSeR", EXTRA_TERM, "Zqxlast", "Zqxfirst", GIT_NAME, "zqx.mail", OWNER)),
    ("an address", "a.b@example.org", {EMAILS}),
    ("the git address", GIT_EMAIL, {USERS, EMAILS}),
    *((k, k, {KEYS}) for k in ("sk-abcdefghijklmnopqrstuv", "sk-ant-api03-abcdefghijklmnopqr",
                               "sk-or-v1-abcdefghijklmnopqrst", "hf_abcdefghijklmnopqrstuv",
                               "ghp_abcdefghijklmnopqrstuvwxyz", "github_pat_abcdefghijklmnopqrstu",
                               "AKIAABCDEFGHIJKLMNOP", "AIza" + "a" * 35, "xoxb-abcdefghijklmnopqr",
                               "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln", "-----BEGIN RSA PRIVATE KEY-----",
                               "-----BEGIN PRIVATE KEY-----", "Bearer abcdefghijklmnopqrst",
                               "api_key=abcdefghijklmnop", "secret: abcdefghijklmnop", "token=abcdefghijklmnop",
                               "password=abcdefghijklmnop")),
    ("the environment's key value", ENV_KEY, {KEYS}),
    ("the .env file's key value", DOTENV_KEY, {KEYS}),
    ("a random-looking string", "Ab3" * 13 + "x", {RANDOM}),
]
# JSON-escaped forms, seen only once decoded: (what, raw JSON string body, the lines it flips)
ESCAPED = [
    ("an escaped user", "\\u007aqxuser", {USERS}),
    ("an escaped address", "a.b\\u0040example.org", {EMAILS}),
    ("an escaped key", "sk\\u002dabcdefghijklmnopqrstuv", {KEYS}),
    ("an escaped key value", ENV_KEY.replace("-", "\\u002d"), {KEYS}),
    ("an escaped UNC path", "\\\\\\\\host\\\\share", {PATHS}),
]


def plant(w, group: str, raw_text: str, escaped: bool = False) -> None:
    """``raw_text`` planted in ``group``'s inputs: a held row's notes, a run record's meta.json, or the other files
    (a .md file, or a .json file for an escaped form). An escaped form is written into the JSON text as it is."""
    if group == "held":
        llm.append_rows(w.costs, [crow(notes=f"x {raw_text} y")])
    elif group == "runs":
        p = w.repo / "results" / "loops" / "m2-controls" / "meta.json"
        text = json.dumps(meta())
        body = raw_text if escaped else json.dumps(raw_text)[1:-1]
        p.write_text(text[:-1] + f', "planted": "{body}"}}', encoding="utf-8")
    else:
        if escaped:
            p = w.repo / "results" / "g3-held" / "run1" / "deep" / "planted.json"
            p.parent.mkdir(exist_ok=True)
            p.write_text(f'{{"planted": "{raw_text}"}}', encoding="utf-8")
        else:
            with open(w.repo / "results" / "g3-held" / "run1" / "summary.md", "a", encoding="utf-8") as f:
                f.write(f"\nplanted: {raw_text}\n")


def reset(w) -> None:
    deep = w.repo / "results" / "g3-held" / "run1" / "deep"
    if deep.exists():
        shutil.rmtree(deep)
    write_clean(w)


@pytest.mark.parametrize("group", GROUPS)
def test_each_kind_planted_flips_its_own_line_alone(w, capsys, group):
    """Raw and (in the JSON inputs) JSON-escaped. The outputs are compared as booleans, so no planted value (the
    synthetic key values among them) appears in an assertion message."""
    cases = [(what, text, kinds, False) for what, text, kinds in PLANTS]
    if group != "held":
        cases += [(what, text, kinds, True) for what, text, kinds in ESCAPED]
    bad = []
    for what, text, kinds, escaped in cases:
        plant(w, group, text, escaped)
        rc, out, err = screen(capsys)
        ok = (rc, out, err) == (1, expect({(group, k) for k in kinds}), "") and not w.err.exists()
        leaked = any(s in out + err for s in (text, USER, ENV_KEY, DOTENV_KEY))
        if not ok or leaked:
            bad.append(what if what not in (ENV_KEY, DOTENV_KEY) else "a key value")
        reset(w)
    assert bad == []


def test_the_raw_json_text_is_not_path_screened_but_its_decoded_strings_are(w, capsys):
    """Amendment E: a .json file holding the escaped relative forms stays true; the decoded drive path is found."""
    p = w.repo / "results" / "g3-held" / "run1" / "out.json"
    p.write_text(json.dumps({"a": "~\\bottomless\\results\\raw", "b": "results\\raw\\loops", "c": "..\\..\\x"}),
                 encoding="utf-8")
    assert "\\\\bottomless" in p.read_text(encoding="utf-8")
    assert screen(capsys) == (0, expect(), "")
    p.write_text(json.dumps({"a": "C:\\x"}), encoding="utf-8")
    assert screen(capsys) == (1, expect({("other", PATHS)}), "")


def test_a_repeated_json_key_keeps_every_value(w, capsys):
    p = w.repo / "results" / "g3-held" / "run1" / "out.json"
    p.write_text('{"a": "C:\\\\x", "a": "fine"}', encoding="utf-8")
    assert screen(capsys) == (1, expect({("other", PATHS)}), "")


# leaks ---------------------------------------------------------------------------------------------------------------
def test_nothing_planted_reaches_the_output(w, capsys):
    every = [text for _, text, _ in PLANTS]
    for group in GROUPS:
        for text in every:
            plant(w, group, text)
    rc, out, err = screen(capsys)
    assert (rc, err) == (1, "")
    line = re.compile(r"(held cost rows|run records|other files): (no absolute paths|no user names|no e-mail "
                      r"addresses|no known key or token formats|no long random-looking strings): (true|false)"
                      r"|screen: (true|false)")
    assert [bool(line.fullmatch(x)) for x in out.splitlines()] == [True] * 16
    leaked = [i for i, s in enumerate(every + [PLANTED_COUNT, str(w.repo), USER, ENV_KEY, DOTENV_KEY])
              if s in out + err]
    assert leaked == [] and not w.err.exists()


# the held cost rows: only the appended part ----------------------------------------------------------------------
def test_held_costs_screens_only_the_appended_bytes(w, capsys):
    """HEAD's row holds an address, a path and the user term; the appended part does not, so every line is true."""
    assert b"a.b@example.org" in w.head and b"zqxuser" in w.head
    assert screen(capsys, ["--held-costs", "--err", "ign/e.err"]) == (0, expect(groups=("held",)), "")
    w.costs.write_bytes(w.costs.read_bytes().replace(b"m2-f1-grid", b"m2-f1-grie", 1))
    before = tree(w.repo)
    assert screen(capsys, ["--held-costs", "--err", "ign/e.err"]) == (2, "", refused(gcc.NOT_PREFIX))
    assert tree(w.repo) == before


# the refusals ----------------------------------------------------------------------------------------------------
def _junction(target: Path, link: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("a junction is Windows'")
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


def _symlink(target: Path, link: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this account cannot make symlinks")


def _run_dir(w, run="m2-controls") -> Path:
    return w.repo / "results" / "loops" / run


def _other_run_folder(w):
    d = w.repo / "results" / "other" / "m2-controls"
    shutil.copytree(_run_dir(w), d)
    return ["--run-folder", "results/other/m2-controls"]


def _bad_id(w):
    d = w.repo / "results" / "loops" / "-bad"
    shutil.copytree(_run_dir(w), d)
    return ["--run-folder", "results/loops/-bad"]


def _append_bytes(w, data: bytes) -> None:
    with open(w.costs, "ab") as f:
        f.write(data)


def _add(w, rel: str, data: bytes = b"{}") -> None:
    p = w.repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _tree_junction(w):
    target = w.repo / "results" / "g3-target"
    target.mkdir()
    (target / "x.json").write_text("{}", encoding="utf-8")
    _junction(target, w.repo / "results" / "g3-held" / "run1" / "linked")
    return []


def _file_through_junction(w):
    _junction(w.repo / "results" / "g3-held", w.repo / "results" / "g3-alias")
    return ["--file", "results/g3-alias/run1/out.json"]


def _run_folder_junction(w):
    target = w.repo / "results" / "elsewhere"
    shutil.copytree(_run_dir(w), target)
    _junction(target, _run_dir(w, "m3-zz-linked"))
    return ["--run-folder", "results/loops/m3-zz-linked"]


def _run_folder_symlinked_file(w):
    d = _run_dir(w)
    (d / "partition.json").rename(w.repo / "results" / "partition.json")
    _symlink(w.repo / "results" / "partition.json", d / "partition.json")
    return []


def _no_term(w, monkeypatch, tmp_path):
    def nobody():
        raise OSError("no account")
    monkeypatch.setattr(getpass, "getuser", nobody)
    for v in gs.USER_VARS:
        monkeypatch.delenv(v, raising=False)
    for v in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(v, tmp_path.anchor)
    for k in ("user.name", "user.email"):
        _git(w.repo, "config", "--unset", k)
    _git(w.repo, "remote", "remove", "origin")
    return [a for a in ARGV if a not in ("--terms-file", "ign/terms.txt")]


REFUSALS = {  # name: (what to do to the checkout, returning extra or replacement argv; the refusal)
    "torn last line": (lambda w, *_: _append_bytes(w, b"m3,M3"), gcc.TORN),
    "missing costs.csv": (lambda w, *_: w.costs.unlink(), gcc.TORN),
    "edited committed row": (lambda w, *_: w.costs.write_bytes(w.costs.read_bytes().replace(b"m2-f1", b"m2-f2", 1)),
                             gcc.NOT_PREFIX),
    "no appended row": (lambda w, *_: w.costs.write_bytes(w.head), gcc.NO_ROW),
    "held rows not utf-8": (lambda w, *_: _append_bytes(w, b"\xff\xfe,x\n"), gs.NOT_UTF8),
    "run folder outside results/loops": (lambda w, *_: _other_run_folder(w), gs.RUN_FOLDER),
    "run folder nested": (lambda w, *_: (_add(w, "results/loops/m2-controls/inner/meta.json"),
                                         ["--run-folder", "results/loops/m2-controls/inner"])[1], gs.RUN_FOLDER),
    "run folder id": (lambda w, *_: _bad_id(w), gs.RUN_FOLDER),
    "run folder missing": (lambda w, *_: ["--run-folder", "results/loops/m3-zz-none"], gs.RUN_FOLDER),
    "run folder missing a file": (lambda w, *_: (_run_dir(w) / "sessions.jsonl").unlink(), gs.RUN_FOLDER),
    "run folder with another file": (lambda w, *_: _add(w, "results/loops/m2-controls/loops.jsonl"), gs.RUN_FOLDER),
    "run folder with a subfolder": (lambda w, *_: (_run_dir(w) / "sub").mkdir(), gs.RUN_FOLDER),
    "run folder with a symlinked file": (lambda w, *_: _run_folder_symlinked_file(w), gs.RUN_FOLDER),
    "run folder holding a junction": (lambda w, *_: _junction(w.repo / "results" / "g3-held", _run_dir(w) / "x"),
                                      gs.RUN_FOLDER),
    "run folder a junction": (lambda w, *_: _run_folder_junction(w), gs.LINK),
    "file of another type": (lambda w, *_: (_add(w, "results/x.npz", b"\x00"), ["--file", "results/x.npz"])[1],
                             gs.FILE_TYPE),
    "tree holding another type": (lambda w, *_: _add(w, "results/g3-held/run1/a.npz", b"\x00"), gs.FILE_TYPE),
    "tree holding a file with no suffix": (lambda w, *_: _add(w, "results/g3-held/run1/README"), gs.FILE_TYPE),
    "file missing": (lambda w, *_: ["--file", "results/none.json"], gs.FILE_TYPE),
    "tree missing": (lambda w, *_: ["--tree", "results/none"], gs.FILE_TYPE),
    "empty tree": (lambda w, *_: ((w.repo / "results" / "g3-empty").mkdir(), ["--tree", "results/g3-empty"])[1],
                   gs.EMPTY_TREE),
    "tree holding only an empty subfolder": (
        lambda w, *_: ((w.repo / "results" / "g3-empty" / "sub").mkdir(parents=True),
                       ["--tree", "results/g3-empty"])[1], gs.EMPTY_TREE),
    "tree holding a junction": (lambda w, *_: _tree_junction(w), gs.LINK),
    "file through a junction": (lambda w, *_: _file_through_junction(w), gs.LINK),
    "file outside the checkout": (lambda w, mp, tp: (_add(w, "../outside.json"),
                                                     ["--file", str(tp / "outside.json")])[1], gs.OUTSIDE),
    "tree outside the checkout": (lambda w, mp, tp: ["--tree", str(tp / "home")], gs.OUTSIDE),
    "run folder outside the checkout": (lambda w, mp, tp: ["--run-folder", "../m2-controls"], gs.OUTSIDE),
    "file not utf-8": (lambda w, *_: _add(w, "results/g3-held/run1/bad.md", b"ok \xff\n"), gs.NOT_UTF8),
    "terms file not utf-8": (lambda w, *_: (w.repo / "ign" / "terms.txt").write_bytes(b"\xff\xfe\n"), gs.NOT_UTF8),
    "json does not parse": (lambda w, *_: _add(w, "results/g3-held/run1/bad.json", b"{"), gs.BAD_JSON),
    "jsonl line does not parse": (lambda w, *_: _add(w, "results/g3-held/run1/bad.jsonl", b"{}\n{\n"), gs.BAD_JSON),
    "run record does not parse": (lambda w, *_: (_run_dir(w) / "sessions.jsonl").write_bytes(b'{"a": 1}\nnope\n'),
                                  gs.BAD_JSON),
    "a short term from the environment": (lambda w, mp, tp: mp.setenv("USERNAME", "ab"), gs.TERMS),
    "a short term in the terms file": (lambda w, *_: (w.repo / "ign" / "terms.txt").write_text("ab\n",
                                                                                                 encoding="utf-8"),
                                       gs.TERMS),
    "a short git name": (lambda w, *_: _git(w.repo, "config", "user.name", "zq"), gs.TERMS),
    "no term at all": (lambda w, mp, tp: _no_term(w, mp, tp), gs.TERMS),
    "terms file not gitignored": (lambda w, *_: (_add(w, "notes/terms.txt", b"zqxextra\n"),
                                                 [*ARGV[:-4], "--terms-file", "notes/terms.txt", *ARGV[-2:]])[1],
                                  gs.TERMS_FILE),
    "terms file missing": (lambda w, *_: (w.repo / "ign" / "terms.txt").unlink(), gs.TERMS_FILE),
    "err file exists": (lambda w, *_: (w.err.write_text("", encoding="utf-8"), list(ARGV))[1],
                        "an output path exists already or cannot be created; nothing ran"),
    "err file not in a gitignored folder": (lambda w, *_: [*ARGV[:-1], "notes/screen.err"],
                                            "an output path is not in a gitignored folder that holds no tracked file; "
                                            "nothing ran"),
    "err file is an input": (lambda w, *_: [*ARGV[:-1], "ign/terms.txt"],
                             "an output path is one of the command's input files; nothing ran"),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_each_refusal_prints_one_fixed_line_and_leaves_nothing(w, capsys, monkeypatch, tmp_path, name):
    change, text = REFUSALS[name]
    extra = change(w, monkeypatch, tmp_path)
    if isinstance(extra, list) and "--err" in extra:
        argv = extra  # the case's own command line
    else:  # the case's extra inputs first; the err file in two new folders, which a refusal removes
        extra = extra if isinstance(extra, list) else []
        argv = [a if a != "ign/screen.err" else "ign/new/deeper/screen.err" for a in [*extra, *ARGV]]
    before = tree(w.repo)
    rc, out, err = screen(capsys, argv)
    assert (rc, out, err) == (2, "", refused(text))  # one fixed line: no path, no term, no planted value
    assert tree(w.repo) == before  # the err file and its new folders removed


def test_no_input_is_a_usage_refusal(w, capsys):
    with pytest.raises(SystemExit) as e:
        gs.main(["--terms-file", "ign/terms.txt", "--err", "ign/e.err"])
    o = capsys.readouterr()
    assert (e.value.code, o.out, o.err) == (2, "", USAGE)


@pytest.mark.parametrize("argv", [[], ["--held-costs"], ["--held-costs", "--err", "e", "--zz-planted-flag"]])
def test_usage_errors_are_one_fixed_line(capsys, argv):
    with pytest.raises(SystemExit) as e:
        gs.main(argv)
    o = capsys.readouterr()
    assert (e.value.code, o.out, o.err) == (2, "", USAGE)


def test_another_working_folder_refuses(w, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert screen(capsys, ["--held-costs", "--err", str(w.err)]) == (2, "", refused(gcc.NOT_HERE))
    assert not w.err.exists()


def test_its_own_code_check_passes_here_and_refuses_another_repo(tmp_path, monkeypatch):
    gs._own_code()
    monkeypatch.setattr(gs, "REPO", tmp_path)
    with pytest.raises(b1c.Refusal) as e:
        gs._own_code()
    assert str(e.value) == gs.NOT_MINE


def test_the_script_run_from_its_checkout_refuses_no_input_as_one_line():
    """As the operator runs it, with no input, so that nothing is read: the usage line, exit 2."""
    p = subprocess.run([sys.executable, str(REPO / "analysis" / "g3_screen.py"), "--err", "ign/x.err"], cwd=REPO,
                       capture_output=True, text=True, timeout=300)
    assert (p.returncode, p.stdout, p.stderr) == (2, "", USAGE)


# an exception inside a scan ----------------------------------------------------------------------------------------
def _boom(exc):
    def f(*a, **k):
        raise exc(PLANTED_TEXT)
    return f


@pytest.mark.parametrize("target, exc, label", [
    ("found", RuntimeError, "the scan"),
    ("json_docs", ValueError, "reading the inputs"),
    ("key_values", KeyError, "the key values"),
    ("_git_config", RuntimeError, "the user-name terms"),
])
def test_an_exception_leaves_its_type_and_stage_only(w, capsys, monkeypatch, target, exc, label):
    if target == "found":
        monkeypatch.setattr(gs.Screen, "found", _boom(exc))
    else:
        monkeypatch.setattr(gs, target, _boom(exc))
    rc, out, err = screen(capsys)
    assert (rc, out, err) == (2, "", refused(gcc.UNEXPECTED))
    assert w.err.read_text(encoding="utf-8") == f"{label}: {exc.__name__}\n"


# the pieces ----------------------------------------------------------------------------------------------------------
def test_the_terms_and_key_values_are_the_named_sources(w):
    terms = {t.casefold() for t in gs.user_terms(w.repo / "ign" / "terms.txt")}
    assert terms == {x.casefold() for x in (USER, GIT_NAME, "Zqxfirst", "Zqxlast", GIT_EMAIL, "zqx.mail", OWNER,
                                            EXTRA_TERM)}
    keys = gs.key_values()
    has_env, has_dot, n = ENV_KEY in keys, DOTENV_KEY in keys, len(keys)  # booleans first: no key value is printed
    assert (has_env, has_dot, n) == (True, True, 2)


@pytest.mark.parametrize("url, owner", [
    ("https://github.com/zqxowner/zz.git", "zqxowner"), ("git@github.com:zqxowner/zz.git", "zqxowner"),
    ("ssh://git@github.com/zqxowner/zz", "zqxowner"), ("https://zq@github.com/zqxowner/zz", "zqxowner"),
    ("https://gitlab.com/zqxowner/zz.git", None), ("", None), (None, None)])
def test_the_github_owner_parse(url, owner):
    assert gs.github_owner(url) == owner


def test_a_short_key_value_is_not_used(w, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "short")
    found = "short" in gs.key_values()  # a boolean first: no key value is printed
    assert found is False


def test_the_source_prints_only_through_say():
    src = (REPO / "analysis" / "g3_screen.py").read_text(encoding="utf-8")
    for word in ("print(", "loops.jsonl", "proposals.jsonl", "write_text", "write_bytes", "append_rows(", "unlink",
                 "rmtree"):
        assert word not in src, word
    assert src.count("b1c._say(") == 1 and "sys.stdout" not in src

