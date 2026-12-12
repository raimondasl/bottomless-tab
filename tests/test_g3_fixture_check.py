"""analysis/g3_fixture_check.py, check 1 (the fixture check), on G2's generated loops only.

- ``generate`` and ``rows`` are deterministic; ``rows`` gives the rows and replicate hashes the H1/H2 module would;
- ``compare`` with both sides at this worktree, on one generated folder (the committed configs' full design), prints
  both lines true, by subprocess under this checkout's own ``uv.lock``;
- a changed row prints false; a changed, missing or extra file in the generated folder prints both lines false; a rows
  file naming another package, or a rows run that fails, prints both lines false;
- the console carries the fixed lines only, in a fresh process too.

The in-process tests use small copies of the committed configs (``tests/test_g3_h1h2.py``'s) and a small B, with the
``rows`` subprocess replaced by an in-process call; the subprocess test uses the committed configs and B = 20,000.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from analysis import g3_fixture_check as FC
from analysis import g3_h1h2 as G
from analysis import h1h2 as H
from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parents[1]
B_TEST = 16
INST = ("fx-000", "fx-001", "fx-002")
DRAWS = (0, 1)
TRUE_LINES = [FC.LINE_ROWS.format("true"), FC.LINE_HASHES.format("true")]
FALSE_LINES = [FC.LINE_ROWS.format("false"), FC.LINE_HASHES.format("false")]


def small_configs(tmp: Path) -> dict:
    out = {}
    for run, name in ((H.LUNA_RUN, "m2-f1-grid.json"), (H.CONTROLS_RUN, "m2-controls.json")):
        obj = json.loads((REPO / "harness" / "configs" / name).read_text(encoding="utf-8"))
        for g in obj["groups"]:
            g["instances"], g["draws"] = list(INST), list(DRAWS)
        p = tmp / "configs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        out[run] = p
    return out


@pytest.fixture
def small(tmp_path, monkeypatch) -> Path:
    """Small configs and a small B, in process; returns the tmp folder."""
    monkeypatch.setattr(H, "CONFIGS", small_configs(tmp_path))
    n = len(INST) * len(DRAWS)
    monkeypatch.setattr(H, "DESIGN_COUNTS", {"luna": 3 * n, "tpe": n, "c2": n})
    monkeypatch.setattr(FC, "FIXTURE_B", B_TEST)
    monkeypatch.setattr(ls, "RAW_ROOT", tmp_path / "decoy-raw")
    monkeypatch.setattr(ls, "COMMITTED_ROOT", tmp_path / "decoy-committed")
    return tmp_path


def call(capsys, argv) -> tuple[int, list[str], str]:
    code = FC.main(argv)
    cap = capsys.readouterr()
    return code, cap.out.splitlines(), cap.err


def in_process_rows(monkeypatch, *, change_b=None) -> list:
    """``_run_rows`` replaced by an in-process ``rows`` (the test's small configs and B); ``change_b`` runs before
    the second (checkout b's) call. Returns the calls made."""
    calls = []

    def run(checkout, synthetic, out, err):
        calls.append(Path(checkout))
        if len(calls) == 2 and change_b is not None:
            change_b()
        code = FC.main(["rows", "--raw-root", str(Path(synthetic) / "raw"), "--committed-root",
                        str(Path(synthetic) / "committed"), "--out", str(out), "--err", str(err)])
        return code, "done\n" if code == 0 else "error\n", ""
    monkeypatch.setattr(FC, "_run_rows", run)
    return calls


def compare_argv(syn: Path, err: Path, a: Path = REPO, b: Path = REPO) -> list[str]:
    return ["compare", "--checkout-a", str(a), "--checkout-b", str(b), "--synthetic", str(syn), "--err", str(err)]


# constants ------------------------------------------------------------------------------------------------------------
def test_the_constants():
    assert FC.THREAD_ENV == H.THREAD_ENV
    assert FC.REPLICATE_KEYS == G.REPLICATE_KEYS
    assert FC.FIXTURE_B == 20_000 == inf.PRIMARY_BOOTSTRAP
    assert FC.LINE_ROWS == "loop rows equal under both checkouts: {}"
    assert FC.LINE_HASHES == "synthetic bootstrap replicate hashes equal under both locks: {}"


# generate and rows ----------------------------------------------------------------------------------------------------
def test_generate_is_deterministic_and_its_sums_cover_every_file(small, capsys):
    for name in ("a", "b"):
        code, out, err = call(capsys, ["generate", "--out", str(small / name), "--err", str(small / f"{name}.err")])
        assert (code, out, err) == (0, ["done"], "")
    a, b = (small / "a" / FC.SUMS).read_bytes(), (small / "b" / FC.SUMS).read_bytes()
    assert a == b and b"\r" not in a
    lines = a.decode("utf-8").splitlines()
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert all(re.fullmatch(r"[0-9a-f]{64}  (raw|committed)/\S+", ln) for ln in lines)
    assert paths == sorted(paths)
    files = sorted(p.relative_to(small / "a").as_posix() for p in (small / "a").rglob("*") if p.is_file())
    assert sorted(paths + [FC.SUMS]) == files
    for ln in lines:
        sha, rel = ln.split("  ", 1)
        assert pf._sha_file(small / "a" / rel) == sha == pf._sha_file(small / "b" / rel)
    assert FC.folder_ok(small / "a") and FC.folder_ok(small / "b")
    assert not (small / "a.err").exists()


def test_generate_refuses_an_existing_folder(small, capsys):
    (small / "gen").mkdir()
    code, out, err = call(capsys, ["generate", "--out", str(small / "gen"), "--err", str(small / "e.txt")])
    assert (code, out, err) == (3, ["error"], "")
    assert "FileExistsError" in (small / "e.txt").read_text(encoding="utf-8")


def test_rows_is_deterministic_and_gives_the_h1h2_modules_rows_and_hashes(small, capsys):
    FC.generate(small / "gen")
    raw, com = small / "gen" / "raw", small / "gen" / "committed"
    for name in ("r1.json", "r2.json"):
        code, out, err = call(capsys, ["rows", "--raw-root", str(raw), "--committed-root", str(com),
                                       "--out", str(small / name), "--err", str(small / "e.txt")])
        assert (code, out, err) == (0, ["done"], "")
    t1, t2 = (small / "r1.json").read_bytes(), (small / "r2.json").read_bytes()
    assert t1 == t2 and t1.endswith(b"}\n") and b"\r" not in t1
    f = json.loads(t1)
    assert set(f) == {"format", "rows", "rows_sha256", "B", "replicate_hashes", "analysis_package"}
    assert (f["format"], f["B"]) == (FC.FORMAT, B_TEST)
    assert FC._sha_bytes(FC.canonical(f["rows"]).encode("utf-8")) == f["rows_sha256"]
    assert Path(f["analysis_package"]) == REPO / "analysis"
    # the rows are the H1/H2 module's (G2's chain), and the hashes are six_calls' bootstrap side
    dz = H.design()
    _, states = H.loop_states(raw, dz)
    kept, _ = H.select([ls.load_run(r, raw, com) for r in H.INPUT_RUNS], dz)
    lines = H.lines_of(kept)
    H.check_lines(lines, states)
    rows = H.primary_rows(lines)
    assert f["rows"] == json.loads(FC.canonical(rows))
    assert len(f["rows"]["luna"]) == H.DESIGN_COUNTS["luna"] and len(f["rows"]["tpe"]) == H.DESIGN_COUNTS["tpe"]
    six = H.six_calls(rows["luna"], rows["tpe"], B_TEST)
    assert f["replicate_hashes"] == json.loads(json.dumps(H.replicate_hashes(six)))
    assert set(f["replicate_hashes"]) == set(FC.REPLICATE_KEYS)


def test_rows_refuses_an_existing_file_and_a_false_item_d(small, capsys):
    FC.generate(small / "gen")
    raw, com = small / "gen" / "raw", small / "gen" / "committed"
    (small / "taken.json").write_text("{}", encoding="utf-8")
    code, out, _ = call(capsys, ["rows", "--raw-root", str(raw), "--committed-root", str(com),
                                 "--out", str(small / "taken.json"), "--err", str(small / "e1.txt")])
    assert (code, out) == (3, ["error"])
    lid = H.design().loops["luna"][0]
    p = raw / H.LUNA_RUN / "loops" / lid / "loop.json"
    info = json.loads(p.read_text(encoding="utf-8"))
    info["done"] = False
    p.write_text(json.dumps(info), encoding="utf-8")
    code, out, _ = call(capsys, ["rows", "--raw-root", str(raw), "--committed-root", str(com),
                                 "--out", str(small / "new.json"), "--err", str(small / "e2.txt")])
    assert (code, out) == (3, ["error"]) and not (small / "new.json").exists()
    assert "item D" in (small / "e2.txt").read_text(encoding="utf-8")


# compare, in process --------------------------------------------------------------------------------------------------
def test_compare_in_process_on_one_folder_prints_both_lines_true(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    calls = in_process_rows(monkeypatch)
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out, err) == (0, TRUE_LINES, "")
    assert calls == [REPO, REPO]


def test_a_changed_row_prints_false(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    real = H.primary_rows

    def changed(lines):
        rows = real(lines)
        r = next(x for x in rows["luna"] if x["n_val"] == H.N200)
        r["O_SU"] = r["O_SU"] + 0.25  # one row's optimism in SU: H2's TPE contrast sees it
        return rows
    in_process_rows(monkeypatch, change_b=lambda: monkeypatch.setattr(H, "primary_rows", changed))
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out, err) == (3, FALSE_LINES, "")
    text = (small / "e.txt").read_text(encoding="utf-8")
    assert "loop rows differ" in text and "tpe_contrast.contrast" in text


def test_a_changed_row_outside_the_bootstraps_inputs_prints_the_rows_line_false_only(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    real = H.primary_rows

    def changed(lines):
        rows = real(lines)
        rows["tpe"][0]["machine"] = "elsewhere"  # a row field no bootstrap reads
        return rows
    in_process_rows(monkeypatch, change_b=lambda: monkeypatch.setattr(H, "primary_rows", changed))
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out) == (3, [FC.LINE_ROWS.format("false"), FC.LINE_HASHES.format("true")])


def _changes():
    def changed_raw(base):
        p = next((base / "raw" / H.LUNA_RUN / "loops").iterdir()) / "loop.json"
        p.write_bytes(p.read_bytes() + b" ")

    def changed_committed(base):
        p = base / "committed" / H.CONTROLS_RUN / "partition.json"
        p.write_bytes(p.read_bytes() + b"\n")

    def missing(base):
        (next((base / "raw" / H.CONTROLS_RUN / "loops").iterdir()) / "proposals.jsonl").unlink()

    def extra_in_raw(base):
        (base / "raw" / H.LUNA_RUN / "extra.json").write_text("{}", encoding="utf-8")

    def extra_beside(base):
        (base / "notes.txt").write_text("x", encoding="utf-8")

    def sums_edited(base):
        p = base / FC.SUMS
        p.write_bytes(p.read_bytes().replace(b"  raw/", b"  raw//", 1))

    def sums_missing(base):
        (base / FC.SUMS).unlink()
    return [changed_raw, changed_committed, missing, extra_in_raw, extra_beside, sums_edited, sums_missing]


@pytest.mark.parametrize("change", _changes(), ids=lambda f: f.__name__)
def test_a_changed_missing_or_extra_file_prints_both_lines_false(small, capsys, monkeypatch, change):
    FC.generate(small / "gen")
    change(small / "gen")
    monkeypatch.setattr(FC, "_run_rows", lambda *a: pytest.fail("rows runs only on a folder that matches its sums"))
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out, err) == (3, FALSE_LINES, "")
    assert "SHA256SUMS" in (small / "e.txt").read_text(encoding="utf-8")


def test_a_folder_changed_during_the_rows_runs_prints_both_lines_false(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    in_process_rows(monkeypatch, change_b=lambda: (small / "gen" / "raw" / "late.txt").write_text("x"))
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out) == (3, FALSE_LINES)
    assert "changed during the rows runs" in (small / "e.txt").read_text(encoding="utf-8")


def test_each_rows_file_must_name_its_own_checkouts_package(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    in_process_rows(monkeypatch)
    other = small / "other-checkout"
    (other / "analysis").mkdir(parents=True)
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt", a=REPO, b=other))
    assert (code, out) == (3, FALSE_LINES)
    assert "does not name that checkout's analysis package" in (small / "e.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("result", [(3, "error\n", ""), (0, "", ""), (0, "done\nextra\n", "")],
                         ids=["exit-3", "no-done", "extra-line"])
def test_a_rows_run_that_fails_prints_both_lines_false(small, capsys, monkeypatch, result):
    FC.generate(small / "gen")
    monkeypatch.setattr(FC, "_run_rows", lambda *a: result)
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out, err) == (3, FALSE_LINES, "")


def test_a_rows_file_at_another_b_prints_both_lines_false(small, capsys, monkeypatch):
    FC.generate(small / "gen")
    calls = []

    def run(checkout, synthetic, out, err):
        calls.append(1)
        FC.rows_file(Path(synthetic) / "raw", Path(synthetic) / "committed", out, B=B_TEST + len(calls) - 1)
        return 0, "done\n", ""
    monkeypatch.setattr(FC, "_run_rows", run)
    code, out, err = call(capsys, compare_argv(small / "gen", small / "e.txt"))
    assert (code, out) == (3, FALSE_LINES)


def test_compare_runs_rows_under_each_checkouts_own_uv_lock(small, monkeypatch):
    """The subprocess command: ``uv run --directory <checkout> --locked`` and the module, from the checkout, with the
    variables that would choose another environment removed and one thread."""
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return subprocess.CompletedProcess(cmd, 0, "done\n", "")
    monkeypatch.setattr(FC.shutil, "which", lambda name: "uv-path")
    monkeypatch.setattr(FC.subprocess, "run", fake_run)
    monkeypatch.setenv("VIRTUAL_ENV", "x")
    monkeypatch.setenv("PYTHONPATH", "x")
    FC._run_rows(REPO, small / "gen", small / "o.json", small / "e.txt")
    assert seen["cmd"][:6] == ["uv-path", "run", "--directory", str(REPO), "--locked", "python"]
    assert seen["cmd"][6:9] == ["-m", "analysis.g3_fixture_check", "rows"]
    assert seen["cwd"] == str(REPO)
    assert not set(FC.DROP_ENV) & set(seen["env"]) and all(seen["env"][v] == "1" for v in FC.THREAD_ENV)


# compare by subprocess, both sides this worktree ----------------------------------------------------------------------
def test_compare_with_both_sides_this_worktree_prints_both_lines_true(tmp_path, capsys):
    """The committed configs' full design, generated once, and ``rows`` run twice by subprocess under this
    checkout's own uv.lock at B = 20,000."""
    code, out, err = call(capsys, ["generate", "--out", str(tmp_path / "gen"), "--err", str(tmp_path / "g.err")])
    assert (code, out, err) == (0, ["done"], "")
    code, out, err = call(capsys, compare_argv(tmp_path / "gen", tmp_path / "c.err"))
    assert (code, out, err) == (0, TRUE_LINES, ""), (tmp_path / "c.err").read_text(encoding="utf-8")[-3000:] \
        if (tmp_path / "c.err").exists() else ""


# the console in a fresh process ---------------------------------------------------------------------------------------
def _module(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "analysis.g3_fixture_check", *args], cwd=REPO, capture_output=True,
                          text=True, timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})


def test_the_console_is_fixed_in_a_fresh_process(tmp_path):
    two_false = "".join(x + "\n" for x in FALSE_LINES)
    for args, want in ((("compare", "--bogus"), two_false), (("compare",), two_false),
                       (("compare", "--checkout-a", str(tmp_path), "--checkout-b", str(tmp_path), "--synthetic",
                         str(tmp_path / "none"), "--err", str(tmp_path / "c.err")), two_false),
                       (("generate",), "error\n"), (("rows", "--help"), "error\n"), ((), "error\n"),
                       (("rows", "--raw-root", str(tmp_path / "r"), "--committed-root", str(tmp_path / "c"),
                         "--out", str(tmp_path / "o.json"), "--err", str(tmp_path / "r.err")), "error\n")):
        p = _module(*args)
        assert (p.returncode, p.stdout, p.stderr) == (3, want, ""), args
    assert "SHA256SUMS" in (tmp_path / "c.err").read_text(encoding="utf-8")
    assert "Traceback" in (tmp_path / "r.err").read_text(encoding="utf-8")


def test_the_module_executes_no_text():
    import ast

    tree = ast.parse((REPO / "analysis" / "g3_fixture_check.py").read_text(encoding="utf-8"))
    banned = {"exec", "eval", "compile", "__import__", "exec_module", "run_path", "run_module", "import_module",
              "load_module", "spec_from_file_location"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            assert name not in banned, node.lineno
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            assert not any(m and m.split(".")[0] in ("runpy", "importlib") for m in mods)
