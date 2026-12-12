"""analysis/paper_numbers.py: spec loading, every locator and format, check, build (in a temporary git repository) and
fill. Synthetic fixtures under tmp_path only; nothing here reads a real result file."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from analysis import paper_numbers as pn

MINUS = "\u2212"

DOC = {
    "a": {"b": [10, 20.5]},
    "arms": {"F1/D1/K100/luna-flex": {"200": {"point": 0.3786, "ci95": [0.2192, 0.5435]}}},
    "tests": [{"name": "h2_share", "point": -1.1968}, {"name": "tpe", "point": -0.3976},
              {"name": "dup", "point": 1}, {"name": "dup", "point": 2}],
    "flags": [{"n": 1, "v": "one"}, {"n": True, "v": "true"}],
    "count": 12028,
    "label": "12 of 12",
    "half": 1.5,
}
CSV = ("arm,n,K,E1\n"
       "luna,200,100,0.38\n"
       "luna,2000,100,0.17\n"
       "c2,200,100,0.39\n"
       "c2,200,100,0.40\n")
MD_LINES = ["# Summary", "", "| row | value |", "|---|---|", "| E6 n = 200 | 0.8796 [0.8273, 0.9309] |",
            f"| E1 | {MINUS}0.05 ± 0.08 |", "| twice | 1.0 and 2.0 |"]
MD = "\n".join(MD_LINES) + "\n"


def _sha_line(n: int) -> str:
    return hashlib.sha256(MD_LINES[n - 1].encode("utf-8")).hexdigest()


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    return p


def _spec_text(entries: list, section: str = "T") -> str:
    return json.dumps({"format": pn.SPEC_FORMAT, "section": section, "entries": entries}, ensure_ascii=False, indent=1)


def _sources(root: Path) -> None:
    _write(root, "results/x/summary.json", json.dumps(DOC))
    _write(root, "results/x/table.csv", CSV)
    _write(root, "results/x/summary.md", MD)


def _run(capsys, argv: list[str], root: Path) -> tuple[int, str, str]:
    code = pn.main(argv, root=root)
    c = capsys.readouterr()
    return code, c.out, c.err


GOOD = [
    {"id": "C13.e1", "file": "results/x/summary.json", "json": ["arms", "F1/D1/K100/luna-flex", "200", "point"],
     "fmt": "fixed:2", "expect": "0.38"},
    {"id": "C13.lo", "file": "results/x/summary.json",
     "json": ["arms", "F1/D1/K100/luna-flex", "200", "ci95", 0], "fmt": "signed:2", "expect": "+0.22"},
    {"id": "C18.pt", "file": "results/x/summary.json",
     "json": ["tests", {"where": {"name": "h2_share"}}, "point"], "fmt": "fixed:4", "expect": f"{MINUS}1.1968"},
    {"id": "C15.csv", "file": "results/x/table.csv", "csv": {"row": {"arm": "luna", "n": "2000"}, "column": "E1"},
     "fmt": "raw", "expect": "0.17"},
    {"id": "C10.md", "file": "results/x/summary.md",
     "md": {"line": 5, "regex": r"\| E6 n = 200 \| ([0-9.]+) \[", "line_sha256": _sha_line(5)},
     "fmt": "fixed:2", "expect": "0.88"},
]


@pytest.fixture
def plain(tmp_path):
    """A source tree with one good spec file (no git)."""
    root = tmp_path / "repo"
    _sources(root)
    _write(root, "analysis/paper_numbers_spec/c10.json", _spec_text(GOOD, "C10-C25"))
    return root


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(plain):
    """The same tree as a committed git repository (drafts/ ignored, as the real repository's .gitignore)."""
    _write(plain, ".gitattributes", "* text=auto eol=lf\n")
    _write(plain, ".gitignore", "drafts/\nresults/raw/\n")
    _git(plain.parent, "-c", "init.defaultBranch=main", "init", "-q", str(plain))
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid"), ("core.autocrlf", "false"),
                 ("commit.gpgsign", "false")):
        _git(plain, "config", k, v)
    _git(plain, "add", "-A")
    _git(plain, "commit", "-q", "-m", "init")
    return plain


def _entry(**kw) -> pn.Entry:
    obj = {"id": "X", "file": "results/x/summary.json", "fmt": "raw", **kw}
    return pn._entry(obj, 1, "t.json")


# json locator ---------------------------------------------------------------------------------------------------------
def test_json_key_index_and_where(plain):
    src = pn.Sources(plain)
    assert pn.locate(_entry(json=["a", "b", 1]), src) == 20.5
    assert pn.locate(_entry(json=["tests", {"where": {"name": "tpe"}}, "point"]), src) == -0.3976
    assert pn.locate(_entry(json=["label"]), src) == "12 of 12"


def test_json_where_zero_and_several_matches_refused(plain):
    src = pn.Sources(plain)
    with pytest.raises(pn.Refused, match="0 matches"):
        pn.locate(_entry(json=["tests", {"where": {"name": "nope"}}, "point"]), src)
    with pytest.raises(pn.Refused, match="2 matches"):
        pn.locate(_entry(json=["tests", {"where": {"name": "dup"}}, "point"]), src)


def test_json_where_keeps_booleans_apart_from_numbers(plain):
    src = pn.Sources(plain)
    assert pn.locate(_entry(json=["flags", {"where": {"n": 1}}, "v"]), src) == "one"
    assert pn.locate(_entry(json=["flags", {"where": {"n": True}}, "v"]), src) == "true"


def test_json_bad_steps_refused(plain):
    src = pn.Sources(plain)
    with pytest.raises(pn.Refused, match="no key 'nope'"):
        pn.locate(_entry(json=["nope"]), src)
    with pytest.raises(pn.Refused, match='use "200"'):
        pn.locate(_entry(json=["arms", "F1/D1/K100/luna-flex", 200]), src)
    with pytest.raises(pn.Refused, match="out of range"):
        pn.locate(_entry(json=["a", "b", 2]), src)
    with pytest.raises(pn.Refused, match="not a list"):
        pn.locate(_entry(json=["a", {"where": {"k": 1}}]), src)
    for bad in ([True], [-1], [{"where": {}}], [{"where": {"a": 1}, "x": 2}], "a"):
        with pytest.raises(pn.Refused):
            _entry(json=bad)


# csv locator ----------------------------------------------------------------------------------------------------------
def test_csv_unique_row(plain):
    src = pn.Sources(plain)
    assert pn.locate(_entry(file="results/x/table.csv", csv={"row": {"arm": "luna", "n": "200"}, "column": "E1"}),
                     src) == "0.38"


def test_csv_zero_several_and_unknown_column_refused(plain):
    src = pn.Sources(plain)
    with pytest.raises(pn.Refused, match="0 matches"):
        pn.locate(_entry(file="results/x/table.csv", csv={"row": {"arm": "c5"}, "column": "E1"}), src)
    with pytest.raises(pn.Refused, match="2 matches"):
        pn.locate(_entry(file="results/x/table.csv", csv={"row": {"arm": "c2", "n": "200"}, "column": "E1"}), src)
    with pytest.raises(pn.Refused, match="no column"):
        pn.locate(_entry(file="results/x/table.csv", csv={"row": {"arm": "luna"}, "column": "E9"}), src)
    with pytest.raises(pn.Refused, match="string values"):
        _entry(file="results/x/table.csv", csv={"row": {"n": 200}, "column": "E1"})


def test_csv_ragged_or_repeated_header_refused(tmp_path):
    _write(tmp_path, "a.csv", "x,y\n1\n")
    _write(tmp_path, "b.csv", "x,x\n1,2\n")
    src = pn.Sources(tmp_path)
    loc = {"row": {"x": "1"}, "column": "x"}
    with pytest.raises(pn.Refused, match="a row has 1 fields"):
        pn.locate(_entry(file="a.csv", csv=loc), src)
    with pytest.raises(pn.Refused, match="repeats a column"):
        pn.locate(_entry(file="b.csv", csv=loc), src)


# md locator -----------------------------------------------------------------------------------------------------------
def test_md_value(plain):
    src = pn.Sources(plain)
    e = _entry(file="results/x/summary.md", fmt="fixed:2",
               md={"line": 6, "regex": r"\| E1 \| (\S+) ±", "line_sha256": _sha_line(6)})
    assert pn.resolve(e, src) == (f"{MINUS}0.05", f"{MINUS}0.05")


def test_md_line_sha256_drift_refused(plain):
    e = _entry(file="results/x/summary.md",
               md={"line": 5, "regex": r"\| E6 n = 200 \| ([0-9.]+) \[", "line_sha256": _sha_line(5)})
    assert pn.locate(e, pn.Sources(plain)) == "0.8796"
    _write(plain, "results/x/summary.md", "inserted line\n" + MD)  # line 5 is now another line
    with pytest.raises(pn.Refused, match="sha256"):
        pn.locate(e, pn.Sources(plain))


def test_md_crlf_line_endings_hash_the_same(plain):
    _write(plain, "results/x/summary.md", MD.replace("\n", "\r\n"))
    e = _entry(file="results/x/summary.md",
               md={"line": 5, "regex": r"\| E6 n = 200 \| ([0-9.]+) \[", "line_sha256": _sha_line(5)})
    assert pn.locate(e, pn.Sources(plain)) == "0.8796"


def test_md_regex_must_match_once_with_one_group(plain):
    src = pn.Sources(plain)
    twice = _entry(file="results/x/summary.md",
                   md={"line": 7, "regex": r"([0-9]\.[0-9])", "line_sha256": _sha_line(7)})
    with pytest.raises(pn.Refused, match="2 times"):
        pn.locate(twice, src)
    none = _entry(file="results/x/summary.md", md={"line": 7, "regex": r"(xyz)", "line_sha256": _sha_line(7)})
    with pytest.raises(pn.Refused, match="0 times"):
        pn.locate(none, src)
    past = _entry(file="results/x/summary.md", md={"line": 99, "regex": r"(x)", "line_sha256": _sha_line(7)})
    with pytest.raises(pn.Refused, match="past the end"):
        pn.locate(past, src)
    for rx in (r"[0-9]", r"(a)(b)", r"(unclosed"):
        with pytest.raises(pn.Refused, match="regex"):
            _entry(file="results/x/summary.md", md={"line": 7, "regex": rx, "line_sha256": _sha_line(7)})
    with pytest.raises(pn.Refused, match="line_sha256"):
        _entry(file="results/x/summary.md", md={"line": 7, "regex": "(a)", "line_sha256": "ABC"})


# formats --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value,fmt,want", [
    (0.8796, "raw", "0.8796"),
    (-0.05, "raw", "-0.05"),  # raw keeps the stored text: an ASCII hyphen
    (3, "raw", "3"),
    (3.148845006373595, "raw", "3.148845006373595"),
    ("12 of 12", "raw", "12 of 12"),
    (f"{MINUS}0.05", "raw", f"{MINUS}0.05"),
    (0.125, "fixed:2", "0.12"),  # half-even
    (0.375, "fixed:2", "0.38"),
    (2.5, "fixed:0", "2"),
    (3.5, "fixed:0", "4"),
    (0.8796, "fixed:4", "0.8796"),
    (-0.05, "fixed:2", f"{MINUS}0.05"),
    (-0.001, "fixed:2", "0.00"),  # rounds to zero: no sign
    (-0.0, "fixed:1", "0.0"),
    (12, "fixed:1", "12.0"),
    (1e-10, "fixed:10", "0.0000000001"),
    (1068.5512, "fixed_commas:2", "1,068.55"),
    (332.48, "fixed_commas:2", "332.48"),
    (-1234567.891, "fixed_commas:1", f"{MINUS}1,234,567.9"),
    (-0.001, "fixed_commas:2", "0.00"),
    (999.999, "fixed_commas:2", "1,000.00"),
    (0.38, "signed:2", "+0.38"),
    (-0.2, "signed:2", f"{MINUS}0.20"),
    (0.0, "signed:2", "0.00"),
    (-0.0, "signed:2", "0.00"),
    (0.001, "signed:2", "0.00"),
    (-0.004, "signed:2", "0.00"),
    (0.125, "signed:2", "+0.12"),
    (2834, "int", "2834"),
    (2834.0, "int", "2834"),
    (-7, "int", f"{MINUS}7"),
    (12028, "int_commas", "12,028"),
    (-1234567, "int_commas", f"{MINUS}1,234,567"),
    (999, "int_commas", "999"),
    (0.7022, "pct:1", "70.2%"),
    (0.88, "pct:0", "88%"),
    (-0.125, "pct:0", f"{MINUS}12%"),
    (3.5, "usd:2", "$3.50"),
    (12.345, "usd:0", "$12"),
    (-2.0, "usd:2", f"${MINUS}2.00"),
    ("0.125", "fixed:2", "0.12"),
    (f"{MINUS}0.05", "fixed:2", f"{MINUS}0.05"),
    ("+0.38", "signed:2", "+0.38"),
    ("12,028", "int_commas", "12,028"),
    ("12028", "int", "12028"),
    (" 0.17 ", "fixed:1", "0.2"),
    ("1e-3", "fixed:3", "0.001"),
])
def test_formats(value, fmt, want):
    assert pn.format_value(value, fmt) == want


@pytest.mark.parametrize("value,fmt", [
    (1.5, "int"), ("1.5", "int"), (1.5, "int_commas"),
    (True, "raw"), (True, "fixed:2"), (None, "raw"), (None, "fixed:2"), ([1], "raw"), ({"a": 1}, "fixed:1"),
    ("abc", "fixed:2"), ("1,23", "fixed:2"), ("12 of 12", "int"), ("--1", "fixed:1"),
    (float("nan"), "fixed:2"), (float("inf"), "raw"), ("nan", "fixed:2"),
])
def test_format_refusals(value, fmt):
    with pytest.raises(pn.Refused):
        pn.format_value(value, fmt)


@pytest.mark.parametrize("fmt", ["fixed:11", "fixed", "fixed:-1", "pct:x", "round:2", "", "RAW", "fixed:2 ", 2, None,
                                 "fixed:01", "usd:00"])
def test_bad_fmt_refused(fmt):
    with pytest.raises(pn.Refused, match="fmt"):
        pn.parse_fmt(fmt)


def test_fmt_n_range():
    assert pn.parse_fmt("fixed:0") == ("fixed", 0)
    assert pn.parse_fmt("usd:10") == ("usd", 10)
    assert pn.parse_fmt("int_commas") == ("int_commas", None)


# spec files -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change,match", [
    ({"id": "bad id"}, "id must match"),
    ({"id": ""}, "id must match"),
    ({"extra": 1}, "unknown key"),
    ({"csv": {"row": {"a": "1"}, "column": "b"}}, "exactly one locator"),
    ({"file": "../outside.json"}, "'..'"),
    ({"file": "/abs/x.json"}, "POSIX"),
    ({"file": "C:/x.json"}, "POSIX"),
    ({"file": "results\\x.json"}, "POSIX"),
    ({"file": "results//x.json"}, "empty"),
    ({"file": "private/master_seed"}, "never read"),
    ({"file": "results/raw/x.json"}, "never read"),
    ({"file": "Results/RAW/x.json"}, "never read"),
    ({"file": "results/raw./x.json"}, "dot or a space"),  # Windows opens results/raw/x.json for this
    ({"file": "private /master_seed"}, "dot or a space"),
    ({"file": "results/x/summary.json."}, "dot or a space"),
    ({"fmt": "fixed:99"}, "fmt"),
    ({"expect": 0.38}, "expect must be a string"),
])
def test_spec_entry_refusals(tmp_path, change, match):
    e = {"id": "A", "file": "results/x/summary.json", "json": ["count"], "fmt": "int", **change}
    p = _write(tmp_path, "s.json", _spec_text([e]))
    with pytest.raises(pn.Refused, match=match):
        pn.load_spec_file(p)


def test_spec_entry_without_locator_refused(tmp_path):
    p = _write(tmp_path, "s.json", _spec_text([{"id": "A", "file": "x.json", "fmt": "raw"}]))
    with pytest.raises(pn.Refused, match="exactly one locator"):
        pn.load_spec_file(p)


@pytest.mark.parametrize("text,match", [
    ('{"format": "other", "section": "T", "entries": []}', "format must be"),
    ('{"format": "bottomless-paper-numbers-spec-v1", "section": "", "entries": []}', "section"),
    ('{"format": "bottomless-paper-numbers-spec-v1", "section": "T", "entries": {}}', "entries must be"),
    ('{"format": "bottomless-paper-numbers-spec-v1", "section": "T", "entries": [], "x": 1}', "unknown key"),
    ('{"format": "bottomless-paper-numbers-spec-v1", "section": "T", "section": "U", "entries": []}',
     "repeats the key 'section'"),
    ('{"format": "bottomless-paper-numbers-spec-v1", "section": "T", "entries": [NaN]}', "NaN is not JSON"),
    ("[1, 2", "not JSON"),
])
def test_spec_file_refusals(tmp_path, text, match):
    p = _write(tmp_path, "s.json", text)
    with pytest.raises(pn.Refused, match=match):
        pn.load_spec_file(p)


def test_duplicate_ids_across_files_refused(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    _write(spec, "c26.json", _spec_text([dict(GOOD[0], fmt="raw", expect="0.3786")], "C26-C33"))
    code, out, err = _run(capsys, ["check", "--spec-dir", str(spec)], plain)
    assert code == 2 and out == ""
    assert err == "refused: duplicate id C13.e1 (in c10.json and c26.json)\n"


def test_duplicate_ids_in_one_file_refused(tmp_path):
    p = _write(tmp_path / "spec", "s.json", _spec_text([GOOD[0], GOOD[0]]))
    with pytest.raises(pn.Refused, match="duplicate id C13.e1"):
        pn.load_specs(p.parent)


# check ----------------------------------------------------------------------------------------------------------------
def test_check_ok(plain, capsys):
    code, out, err = _run(capsys, ["check", "--spec-dir", str(plain / "analysis/paper_numbers_spec")], plain)
    assert (code, err) == (0, "")
    assert out.splitlines() == [f"{e['id']}\t{e['expect']}\tok" for e in GOOD]


def test_check_default_spec_dir_is_under_root(plain, capsys):
    code, out, _ = _run(capsys, ["check"], plain)
    assert code == 0 and len(out.splitlines()) == len(GOOD)


def test_check_expect_mismatch_exits_2(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    _write(spec, "c10.json", _spec_text([GOOD[0], dict(GOOD[1], expect="+0.23")]))
    code, out, err = _run(capsys, ["check", "--spec-dir", str(spec)], plain)
    assert code == 2
    assert out.splitlines() == ["C13.e1\t0.38\tok", "C13.lo\t+0.22\tMISMATCH expected +0.23"]
    assert err.startswith("refused: 0 of 2 entries did not resolve and 1 do not match their expect (first: C13.lo)")
    assert err.count("\n") == 1


def test_check_unresolved_entry_listed_and_exits_2(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    bad = {"id": "Z", "file": "results/x/summary.json", "json": ["tests", {"where": {"name": "dup"}}], "fmt": "raw"}
    _write(spec, "c10.json", _spec_text([bad, GOOD[0]]))
    code, out, err = _run(capsys, ["check", "--spec-dir", str(spec)], plain)
    assert code == 2
    lines = out.splitlines()
    assert lines[0].startswith("Z\t\tREFUSED json step 2 where") and "2 matches" in lines[0]
    assert lines[1] == "C13.e1\t0.38\tok"
    assert err.startswith("refused: 1 of 2 entries did not resolve and 0 do not match")


def test_check_without_expect_prints_ok(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    e = {k: v for k, v in GOOD[0].items() if k != "expect"}
    _write(spec, "c10.json", _spec_text([e]))
    assert _run(capsys, ["check", "--spec-dir", str(spec)], plain)[:2] == (0, "C13.e1\t0.38\tok\n")


def test_check_only_reads_named_spec_files(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    _write(spec, "c99.json", "not json")
    code, out, _ = _run(capsys, ["check", "--spec-dir", str(spec), "--only", "c10.json"], plain)
    assert code == 0 and len(out.splitlines()) == len(GOOD)
    code, _, err = _run(capsys, ["check", "--spec-dir", str(spec)], plain)
    assert code == 2 and err.startswith("refused: spec c99.json is not JSON")
    code, _, err = _run(capsys, ["check", "--spec-dir", str(spec), "--only", "c11.json"], plain)
    assert code == 2 and err == "refused: --only: no spec file c11.json\n"


def test_check_reads_only_the_named_sources(plain, capsys, monkeypatch):
    seen = []
    real = pn.Sources.data

    def spy(self, rel):
        seen.append(rel)
        return real(self, rel)
    monkeypatch.setattr(pn.Sources, "data", spy)
    _write(plain, "results/other/ignored.json", "{")
    assert _run(capsys, ["check"], plain)[0] == 0
    assert set(seen) == {"results/x/summary.json", "results/x/table.csv", "results/x/summary.md"}


def _dir_link(link: Path, target: Path) -> None:
    """A directory symlink, or on Windows without the privilege a junction; skip the test if neither can be made."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if r.returncode == 0:
            return
    pytest.skip("no directory link can be made here")


def test_never_read_holds_for_the_resolved_path(tmp_path):
    root = tmp_path / "repo"
    _write(root, "results/raw/secret.json", '{"v": 1}')
    (root / "results" / "x").mkdir(parents=True)
    _dir_link(root / "results" / "x" / "j", root / "results" / "raw")
    with pytest.raises(pn.Refused, match="resolves to 'results/raw/secret.json'.*never read"):
        pn.Sources(root).data("results/x/j/secret.json")


def test_check_only_bare_name_is_the_spec_folders_file(plain, capsys, monkeypatch, tmp_path):
    cwd = tmp_path / "cwd"
    _write(cwd, "c10.json", "not json")  # a same-named file in the working folder is not read
    monkeypatch.chdir(cwd)
    spec = plain / "analysis/paper_numbers_spec"
    code, out, _ = _run(capsys, ["check", "--spec-dir", str(spec), "--only", "c10.json"], plain)
    assert code == 0 and len(out.splitlines()) == len(GOOD)
    code, _, err = _run(capsys, ["check", "--spec-dir", str(spec), "--only", str(cwd / "c10.json")], plain)
    assert code == 2 and err.startswith("refused: spec c10.json is not JSON")


def test_check_missing_source_is_refused_per_entry(plain, capsys):
    spec = plain / "analysis/paper_numbers_spec"
    _write(spec, "c10.json", _spec_text([dict(GOOD[0], file="results/x/missing.json")]))
    code, out, _ = _run(capsys, ["check", "--spec-dir", str(spec)], plain)
    assert code == 2 and out == "C13.e1\t\tREFUSED results/x/missing.json: no such file\n"


def test_no_spec_files_refused(tmp_path, capsys):
    (tmp_path / "spec").mkdir()
    code, _, err = _run(capsys, ["check", "--spec-dir", str(tmp_path / "spec")], tmp_path)
    assert code == 2 and err.startswith("refused: no spec files")


# errors ---------------------------------------------------------------------------------------------------------------
def test_internal_error_is_one_line_without_traceback(plain, capsys, monkeypatch):
    def boom(**_):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(pn, "run_check", boom)
    code, out, err = _run(capsys, ["check"], plain)
    assert (code, out, err) == (2, "", "refused: internal error (RuntimeError)\n")


def test_argument_errors_are_one_refused_line(plain, capsys):
    for argv in (["check", "--bogus"], [], ["build"], ["fill", "--numbers", "x"]):
        code, out, err = _run(capsys, argv, plain)
        assert code == 2 and out == "" and err.startswith("refused: ") and err.count("\n") == 1


# build ----------------------------------------------------------------------------------------------------------------
def test_build_writes_numbers_md_and_meta(repo, capsys):
    code, out, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert (code, err) == (0, "")
    d = repo / "results/paper-numbers/t1"
    lines = out.splitlines()
    for line, name in zip(lines, pn.OUTPUTS):
        sha = hashlib.sha256((d / name).read_bytes()).hexdigest()
        assert line == f"wrote results/paper-numbers/t1/{name} sha256 {sha}"
    assert lines[-1] == f"entries: {len(GOOD)}"
    doc = json.loads((d / "numbers.json").read_text(encoding="utf-8"))
    assert doc["format"] == pn.NUMBERS_FORMAT and doc["run_id"] == "t1"
    assert list(doc["numbers"]) == [e["id"] for e in GOOD]
    n = doc["numbers"]["C18.pt"]
    src_sha = hashlib.sha256((repo / "results/x/summary.json").read_bytes()).hexdigest()
    assert n == {"value": -1.1968, "text": f"{MINUS}1.1968", "file": "results/x/summary.json", "file_sha256": src_sha,
                 "locator": {"json": ["tests", {"where": {"name": "h2_share"}}, "point"]}, "fmt": "fixed:4"}
    assert doc["numbers"]["C10.md"]["value"] == "0.8796"
    assert doc["numbers"]["C15.csv"]["locator"] == {"csv": {"row": {"arm": "luna", "n": "2000"}, "column": "E1"}}
    md = (d / "numbers.md").read_text(encoding="utf-8")
    assert f"| C18.pt | {MINUS}1.1968 | `results/x/summary.json` |" in md
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["git"]["commit"] == _git(repo, "rev-parse", "HEAD").strip()
    assert meta["git"]["dirty_tracked"] is False
    assert meta["entries"] == len(GOOD) and meta["exit_reason"] == "done"
    assert meta["spec_files"] == [{"path": "analysis/paper_numbers_spec/c10.json", "sha256": hashlib.sha256(
        (repo / "analysis/paper_numbers_spec/c10.json").read_bytes()).hexdigest(), "section": "C10-C25",
        "entries": len(GOOD)}]
    assert [s["path"] for s in meta["source_files"]] == ["results/x/summary.json", "results/x/table.csv",
                                                         "results/x/summary.md"]
    assert meta["script_sha256"] == hashlib.sha256(Path(pn.__file__).read_bytes()).hexdigest()
    assert meta["command"] == "uv run python -m analysis.paper_numbers build --run-id t1"
    assert meta["outputs"]["numbers.json"] == lines[0].rsplit(" ", 1)[1]
    assert str(repo) not in (d / "meta.json").read_text(encoding="utf-8")


def test_build_dirty_flag_outside_results(repo, capsys):
    _write(repo, "notes.txt", "x\n")
    _write(repo, "results/x/other.txt", "y\n")  # tracked, but no entry's source
    _git(repo, "add", "notes.txt", "results/x/other.txt")
    _git(repo, "commit", "-q", "-m", "notes")
    _write(repo, "results/x/other.txt", "changed\n")  # a tracked change under results/ only: not dirty
    _write(repo, "untracked.txt", "z\n")  # untracked files never count
    assert _run(capsys, ["build", "--run-id", "t1"], repo)[0] == 0
    meta = json.loads((repo / "results/paper-numbers/t1/meta.json").read_text(encoding="utf-8"))
    assert meta["git"]["dirty_tracked"] is False and meta["git"]["dirty_tracked_paths"] == []
    _write(repo, "notes.txt", "changed\n")  # a tracked change outside results/
    assert _run(capsys, ["build", "--run-id", "t2"], repo)[0] == 0
    meta = json.loads((repo / "results/paper-numbers/t2/meta.json").read_text(encoding="utf-8"))
    assert meta["git"]["dirty_tracked"] is True and meta["git"]["dirty_tracked_paths"] == ["notes.txt"]


def test_git_state_counts_both_sides_of_a_rename(repo):
    _write(repo, "notes.txt", "x\n")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-q", "-m", "notes")
    (repo / "results/y").mkdir()
    _git(repo, "mv", "notes.txt", "results/y/notes.txt")  # staged: R  results/y/notes.txt <- notes.txt
    st = pn.git_state(repo)
    assert st["dirty_tracked"] is True and st["dirty_tracked_paths"] == ["notes.txt"]


def test_build_leaves_the_git_index_alone(repo, capsys):
    index = repo / ".git" / "index"
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    assert _run(capsys, ["build", "--run-id", "t1"], repo)[0] == 0
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


def test_build_refuses_untracked_spec(repo, capsys):
    _write(repo, "analysis/paper_numbers_spec/c26.json",
           _spec_text([dict(GOOD[0], id="C26.x")], "C26-C33"))
    code, out, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and out == ""
    assert err == "refused: analysis/paper_numbers_spec/c26.json is not tracked by git\n"
    assert not (repo / "results/paper-numbers/t1").exists()


def test_build_refuses_untracked_source(repo, capsys):
    _write(repo, "analysis/paper_numbers_spec/c26.json",
           _spec_text([dict(GOOD[0], id="C26.x", file="results/x/new.json")], "C26-C33"))
    _git(repo, "add", "analysis/paper_numbers_spec/c26.json")
    _git(repo, "commit", "-q", "-m", "spec")
    _write(repo, "results/x/new.json", json.dumps(DOC))  # on disk, never added
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and err == "refused: results/x/new.json is not tracked by git\n"


def test_build_refuses_staged_but_uncommitted_source(repo, capsys):
    _write(repo, "analysis/paper_numbers_spec/c26.json",
           _spec_text([dict(GOOD[0], id="C26.x", file="results/x/new.json")], "C26-C33"))
    _git(repo, "add", "analysis/paper_numbers_spec/c26.json")
    _git(repo, "commit", "-q", "-m", "spec")
    _write(repo, "results/x/new.json", json.dumps(DOC))
    _git(repo, "add", "results/x/new.json")
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and err == "refused: results/x/new.json is not in HEAD (commit it first)\n"


def test_build_refuses_modified_source_or_spec(repo, capsys):
    _write(repo, "results/x/table.csv", CSV + "c5,200,100,0.73\n")
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and err == "refused: results/x/table.csv: the working file differs from HEAD's (commit it first)\n"
    _git(repo, "checkout", "--", "results/x/table.csv")
    _write(repo, "analysis/paper_numbers_spec/c10.json", _spec_text(GOOD, "C10-C25 changed"))
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and "c10.json: the working file differs from HEAD's" in err


def test_build_refuses_existing_out_and_bad_run_id(repo, capsys):
    (repo / "results/paper-numbers/t1").mkdir(parents=True)
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and "already exists" in err
    out = repo.parent / "elsewhere"
    out.mkdir()
    code, _, err = _run(capsys, ["build", "--run-id", "t9", "--out", str(out)], repo)
    assert code == 2 and "already exists" in err
    for rid in ("T1", "-x", "a_b", "a/b", ""):
        code, _, err = _run(capsys, ["build", f"--run-id={rid}"], repo)
        assert code == 2 and "run id" in err


def test_build_refuses_expect_mismatch(repo, capsys):
    _write(repo, "analysis/paper_numbers_spec/c10.json", _spec_text([dict(GOOD[0], expect="0.37")], "C10-C25"))
    _git(repo, "commit", "-q", "-am", "spec")
    code, _, err = _run(capsys, ["build", "--run-id", "t1"], repo)
    assert code == 2 and err == "refused: entry C13.e1: '0.38' does not match its expect '0.37'\n"
    assert not (repo / "results/paper-numbers/t1").exists()


def test_build_custom_out(repo, capsys):
    out = repo.parent / "built"
    code, stdout, _ = _run(capsys, ["build", "--run-id", "t3", "--out", str(out)], repo)
    assert code == 0 and (out / "numbers.json").is_file()
    assert f"wrote {out / 'numbers.json'} sha256 " in stdout
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["command"] == "uv run python -m analysis.paper_numbers build --run-id t3 --out built"


def test_build_command_records_no_path_outside_the_repository(repo, capsys, monkeypatch):
    monkeypatch.chdir(repo)
    (repo.parent / "home-like" / "someone").mkdir(parents=True)
    # an abbreviated option and a relative path that climbs out of the repository
    code, _, _ = _run(capsys, ["build", "--run", "t4", "--o", "../home-like/someone/t4", "--spec-dir",
                               "analysis/paper_numbers_spec"], repo)
    assert code == 0
    text = (repo.parent / "home-like/someone/t4/meta.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert meta["command"] == ("uv run python -m analysis.paper_numbers build --run-id t4 "
                               "--spec-dir analysis/paper_numbers_spec --out t4")
    assert "someone" not in text and "home-like" not in text and str(repo.parent) not in text


# fill -----------------------------------------------------------------------------------------------------------------
NUMBERS = {"format": pn.NUMBERS_FORMAT, "run_id": "t",
           "numbers": {"A": {"text": "0.38"}, "B": {"text": f"{MINUS}0.05"}, "C": {"text": "12,028"}}}


@pytest.fixture
def numbers(tmp_path):
    return _write(tmp_path, "numbers.json", json.dumps(NUMBERS))


def test_fill(repo, numbers, capsys):
    draft = _write(repo, "drafts/preprint/draft.md", "E1 {{A}} [{{B}}]\r\nagain {{A}}.\n")
    out = repo / "drafts/preprint/filled.md"
    code, stdout, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out)], repo)
    assert (code, err) == (0, "")
    data = out.read_bytes()
    assert data == f"E1 0.38 [{MINUS}0.05]\r\nagain 0.38.\n".encode("utf-8")
    assert stdout.splitlines() == ["filled 3 tokens (2 distinct); unused ids: 1",
                                   f"wrote drafts/preprint/filled.md sha256 {hashlib.sha256(data).hexdigest()}"]


def test_fill_list_unused_and_outside_repository(repo, numbers, capsys, tmp_path):
    draft = _write(tmp_path, "draft.md", "{{B}}\n")
    out = tmp_path / "outside" / "filled.md"
    out.parent.mkdir()
    code, stdout, _ = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out),
                                    "--list-unused"], repo)
    assert code == 0
    assert stdout.splitlines()[:3] == ["filled 1 tokens (1 distinct); unused ids: 2", "A", "C"]
    assert out.read_text(encoding="utf-8") == f"{MINUS}0.05\n"


def test_fill_refuses_unknown_id(repo, numbers, capsys):
    draft = _write(repo, "drafts/d.md", "{{A}} {{Zed.1}} {{Q}}\n")
    out = repo / "drafts/f.md"
    code, stdout, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out)], repo)
    assert code == 2 and stdout == ""
    assert err == "refused: unknown id(s) in the draft: Q, Zed.1\n"
    assert not out.exists()


@pytest.mark.parametrize("text", ["{{A}} and {{ B }}\n", "{{A}}\n\nx }} y\n", "{{bad id}}\n", "{{{{A}}}}\n"])
def test_fill_refuses_leftover_braces(repo, numbers, capsys, text):
    draft = _write(repo, "drafts/d.md", text)
    out = repo / "drafts/f.md"
    code, _, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out)], repo)
    assert code == 2 and "remains after filling" in err
    assert not out.exists()


def test_fill_refuses_existing_out(repo, numbers, capsys):
    draft = _write(repo, "drafts/d.md", "{{A}}\n")
    out = _write(repo, "drafts/f.md", "old\n")
    code, _, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out)], repo)
    assert code == 2 and err == "refused: --out drafts/f.md already exists\n"
    assert out.read_text(encoding="utf-8") == "old\n"


def test_fill_refuses_out_not_gitignored(repo, numbers, capsys):
    draft = _write(repo, "drafts/d.md", "{{A}}\n")
    for rel in ("filled.md", "results/x/filled.md"):
        out = repo / rel
        code, _, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft), "--out", str(out)], repo)
        assert code == 2 and err == f"refused: --out {rel} is inside the repository and not gitignored\n"
        assert not out.exists()


def test_fill_refuses_missing_folder_and_bad_numbers(repo, numbers, capsys, tmp_path):
    draft = _write(repo, "drafts/d.md", "{{A}}\n")
    code, _, err = _run(capsys, ["fill", "--numbers", str(numbers), "--in", str(draft),
                                 "--out", str(tmp_path / "nope" / "f.md")], repo)
    assert code == 2 and "does not exist" in err
    bad = _write(tmp_path, "bad.json", json.dumps({"format": "other", "numbers": {}}))
    code, _, err = _run(capsys, ["fill", "--numbers", str(bad), "--in", str(draft),
                                 "--out", str(repo / "drafts/f.md")], repo)
    assert code == 2 and "not a bottomless-paper-numbers-v1 file" in err


def test_build_then_fill(repo, capsys):
    assert _run(capsys, ["build", "--run-id", "t1"], repo)[0] == 0
    draft = _write(repo, "drafts/d.md", "{{C13.e1}} [{{C13.lo}}] {{C18.pt}} {{C10.md}}\n")
    out = repo / "drafts/f.md"
    code, stdout, _ = _run(capsys, ["fill", "--numbers", str(repo / "results/paper-numbers/t1/numbers.json"),
                                    "--in", str(draft), "--out", str(out)], repo)
    assert code == 0 and stdout.startswith("filled 4 tokens (4 distinct); unused ids: 1")
    assert out.read_text(encoding="utf-8") == f"0.38 [+0.22] {MINUS}1.1968 0.88\n"
