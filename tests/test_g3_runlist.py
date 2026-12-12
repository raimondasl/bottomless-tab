"""analysis/g3_runlist.py, the validator of G3's run-id list and real-evaluation file (docs/g3-runbook.md section 3,
gap 5; docs/g3-interface.md section 2.1): each command prints only its true-or-false lines and the file's sha256,
names each failing field in --err without its value, and refuses (exit 2) before anything is made. On synthetic lists
under tmp_path only (the run ids and loop ids in them are made up); no loop record is read."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from analysis import b1_check as b1c
from analysis import b1_real as br
from analysis import g3_runlist as rl
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parents[1]
AMENDED = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
# the interface versions this validator follows: PR #233's (section 2.1), and PR #235's, which adds section 15's
# clarifications (items 14 and 19 touch the run-id list's schema); any other version means revisiting this file
INTERFACE_SHA256 = {"b2a396cf10f81756f993d6973ffbaf8bda288c49f1fda3463e370205224cf322": "#233",
                    "e3a3e5e472dc3ace5e58707fc4b8b044ea5ecd162a0a2df932847018b49b7f62": "#235, with section 15",
                    # section 16 (2026-11-27) only adds text, about H1/H2 members 12-17; nothing this validator reads
                    "cdb28369461a0d86efcf2a584a485c4b67998a7da468e4f9390c757aa8bc6974": "with section 16"}
PLANTED_RUN = "pool-999-leak-run"  # a planted value: must never reach stdout, stderr or --err
LUNA = {"label": "luna-flex", "kind": "llm", "model": "gpt-6-luna"}


@pytest.fixture(autouse=True)
def _from_repo(monkeypatch):
    monkeypatch.chdir(rl.REPO)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def ign(tmp_path):
    """An ignored folder of a temporary repository, for --err."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    (repo / ".gitignore").write_text("ign/\n", encoding="utf-8")
    (repo / "ign").mkdir()
    return repo / "ign"


def _loop(run: str, ns: str, inst: str, d: int, n: int, K: int = 100) -> str:
    return f"{run}/{ns}-{inst}-d{d}-n{n}-F1-D1-K{K}-luna-flex"


def _sel(runs, *, namespace="main", arm="F1", n=(200, 2000, 20000), partner=None, not_done=(), expected=360,
         proposer=None, **over) -> dict:
    s = {"runs": list(runs), "namespace": namespace, "arm": arm, "disclosure": "D1", "K": 100,
         "proposer": dict(proposer or LUNA), "n": list(n), "instances": None, "draws": None, "spec_fields": {},
         "expected_loops": expected, "partner": partner, "not_done": list(not_done)}
    s.update(over)
    return s


def _runlist() -> dict:
    """A valid run-id list of interface 2.1's form, with made-up contents."""
    real_abandoned = _loop("m3-real-greedy", "real", "adult", 3, 200)
    return {
        "format": "bottomless-g3-runlist-v1", "prereg_sha256": AMENDED,
        # B6's entry's values, as analysis/b1_check.py pins them (the per-loop list's sha256 is not pinned in code)
        "b6": {"scm_evaluation_run_id": "m2-eval-scm", "input_runs": ["m2-f1-grid"],
               "design_config": "harness/configs/m2-f1-grid.json", "loop_list_sha256": "a" * 64,
               "gate_runs": {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed",
                             "m2-train-cv": "train-cv"},
               "copies": dict(b1c.COPIES_SHA256)},
        "selections": {
            "luna": _sel(["m2-f1-grid", "m2-f1-grid-r1"]),
            # section 15 item 19: the generated tpe and c2 selections give the proposer's kind alone
            "tpe": _sel(["m2-controls"], proposer={"kind": "c3_tpe"}, n=[200], expected=120, K=None),
            "c2": _sel(["m2-controls"], proposer={"label": "c2", "kind": "c2", "model": None}, n=[200], expected=120),
            "f0": _sel(["m2-f0f3", "m2-f0f3-d89"], arm="F0", expected=120, spec_fields={"accept_predict_headroom": 0.8}),
            "k300": _sel(["m2-k300"], K=300, n=[200], instances=["pool-000", "pool-001"], draws=[0, 1, 2], expected=24),
            "online_rank1": _sel(["m3-online-confirmation"], arm="F1-train-cv", n=[200], partner="luna", expected=24),
            "online_rank2": _sel(["m3-online-confirmation"], arm="F1-fresh-seed", n=[200], partner="luna",
                                 expected=24),
            "real_greedy": _sel(["m3-real-greedy", "m3-real-greedy-r1"], namespace="real", n=[200, 2000],
                                expected=120, not_done=[{"loop": real_abandoned, "state": "abandoned",
                                                         "why": "a synthetic reason"}]),
            "real_online_rank1": _sel(["m3-real-online"], namespace="real", arm="F1-train-cv", n=[200],
                                      partner="real_greedy", expected=60),
            "real_online_rank2": _sel(["m3-real-online"], namespace="real", arm="F1-fresh-seed", n=[200],
                                      partner="real_greedy", expected=60),
            "f3": {**_sel(["m2-f0f3"], arm="F3", expected=120), "proposer": None},  # null: constrains nothing
        },
        "replacements": [{"run_id": "m2-f1-grid-r1", "loop_id": "main-pool-001-d2-n200-F1-D1-K100-luna-flex",
                          "replaces": _loop("m2-f1-grid", "main", "pool-001", 2, 200)}],
        "excluded": [_loop("m3-real-greedy", "real", "higgs", 1, 2000), _loop("m2-k300", "main", "pool-002", 0, 200, 300)],
        "vprime_real_exclusions": [_loop("m3-real-greedy", "real", "higgs", 1, 2000)],
        "gated_arms": ["F1-fresh-seed", "F1-train-cv"],
        "descriptive_runs": [{"run_id": "m2-d2", "arms": ["F1"], "use": "descriptive (D2)"},
                             {"run_id": "k1-g0-20261002", "arms": ["F1"], "use": "H0"}],
    }


def _write(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path


def _validate(ign, f: Path, capsys, *, raw_root: Path | None = None, name="runlist.err"):
    err = ign / name
    argv = ["validate", "--runlist", str(f), "--err", str(err), *(["--raw-root", str(raw_root)] if raw_root else [])]
    rc = rl.main(argv)
    return rc, capsys.readouterr(), err


def _lines(f: Path, false=(), *, folders: bool | None = None) -> str:
    names = ["schema valid", "b6 is the B6 entry's", *(["every run has a folder"] if folders is not None else []),
             "vprime exclusions are amendment 30's", "gated arms named"]
    body = "".join(f"{n}: {'false' if n in false else 'true'}\n" for n in names)
    return body + f"runlist sha256: {sha(f.read_bytes())}\n"


# the constants follow the interface ------------------------------------------------------------------------------------
def test_the_constants_are_the_interfaces_and_the_codes():
    from harness.rules import GATED_ARMS

    text = (REPO / "docs" / "g3-interface.md").read_bytes()
    assert sha(text) in INTERFACE_SHA256  # an interface version this validator follows
    doc = text.decode("utf-8")
    assert f'"format": "{rl.RUNLIST_FORMAT}"' in doc and f'"format": "{rl.REAL_EVAL_FORMAT}"' in doc
    assert f'"prereg_sha256": "{rl.AMENDED_PREREG_SHA256}"' in doc
    assert rl.AMENDED_PREREG_SHA256 == AMENDED == pf.PREREG_CHAIN[-1]["sha256"]
    assert ", ".join(f"`{s}`" for s in rl.READ_SELECTIONS[:-1]) + f",\n  `{rl.READ_SELECTIONS[-1]}`." in doc
    for key in (*rl.RUNLIST_KEYS, *rl.B6_KEYS, *rl.SELECTION_KEYS, *rl.REAL_EVAL_KEYS):
        assert f'"{key}"' in doc, key
    assert set(rl.RANKED_GATES) == set(pf.RANKED) and len(rl.RANKED_GATES) == 10
    assert set(_runlist()["gated_arms"]) == set(GATED_ARMS)
    # the real copies' runs are the real gate runs b1_real.py's wrapper takes; B6's are b1_check's copies' runs
    assert rl.GATE_RESULTS == {"all": tuple(br.REAL_GATE_RUNS.values()), "judge-only": (br.REAL_GATE_RUNS["judge"],)}
    assert sorted(rl.B6_GATE_RUNS) == sorted({k.split("/")[0] for k in b1c.COPIES_SHA256})
    assert next(iter(b1c.GRID_CONFIG_SHA256)) == "harness/configs/m2-f1-grid.json" and len(b1c.COPIES_SHA256) == 5


@pytest.mark.parametrize("field, value", [
    ("scm_evaluation_run_id", "m2-eval-scm-2"),
    ("input_runs", ["m2-f1-grid", "m2-f1-grid-r1"]),
    ("design_config", "harness/configs/m3-real-greedy.json"),
    ("gate_runs", {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed", "m2-train-cv-2": "train-cv"}),
    ("copies", {**b1c.COPIES_SHA256, "m2-judge/results.jsonl": "0" * 64}),  # a copy's sha256 not the entry's
    ("copies", {k: v for k, v in b1c.COPIES_SHA256.items() if k != "m2-occam/decisions.jsonl"}),  # one copy missing
])
def test_b6_line_is_false_unless_b6_holds_the_b6_entrys_values(ign, tmp_path, capsys, field, value):
    """The review's point 8: a well-formed b6 with another value is schema-valid, and the b6 line names the field."""
    obj = _runlist()
    obj["b6"][field] = value
    if field == "gate_runs":  # keep the copies' runs among the gate runs, so only the value differs
        obj["b6"]["copies"] = {k.replace("m2-train-cv/", "m2-train-cv-2/"): v for k, v in obj["b6"]["copies"].items()}
    f = _write(tmp_path / "runlist.json", obj)
    rc, out, err = _validate(ign, f, capsys)
    assert (rc, out.out, out.err) == (1, _lines(f, ("b6 is the B6 entry's",)), "")
    text = err.read_text(encoding="utf-8")
    assert text.startswith("b6 is the B6 entry's: SchemaError: ") and f"b6.{field}" in text
    assert all(v not in text for v in b1c.COPIES_SHA256.values())  # names the field, never a value


# validate --------------------------------------------------------------------------------------------------------------
def test_a_valid_list_prints_four_true_lines_and_its_sha256(ign, tmp_path, capsys):
    f = _write(tmp_path / "runlist.json", _runlist())
    rc, out, err = _validate(ign, f, capsys)
    assert (rc, out.out, out.err) == (0, _lines(f), "") and not err.exists()


def test_every_run_has_a_folder_lists_only_the_folders_names(ign, tmp_path, capsys):
    obj = _runlist()
    f = _write(tmp_path / "runlist.json", obj)
    raw = tmp_path / "raw"
    runs = rl.loop_runs(obj)
    assert set(runs) == {"m2-f1-grid", "m2-f1-grid-r1", "m2-controls", "m2-f0f3", "m2-f0f3-d89", "m2-k300",
                         "m3-online-confirmation", "m3-real-greedy", "m3-real-greedy-r1", "m3-real-online"}
    for r in runs:
        (raw / r).mkdir(parents=True)
    rc, out, err = _validate(ign, f, capsys, raw_root=raw)
    assert (rc, out.out, out.err) == (0, _lines(f, folders=True), "") and not err.exists()
    (raw / "m3-real-online").rmdir()
    (raw / "m3-real-online").write_text("a file, not a run folder\n", encoding="utf-8")
    rc, out, err = _validate(ign, f, capsys, raw_root=raw, name="missing.err")
    assert (rc, out.out, out.err) == (1, _lines(f, ("every run has a folder",), folders=True), "")
    assert "1 run(s)" in err.read_text(encoding="utf-8")


def _set(path: str, value):
    def edit(obj):
        *head, last = path.split(".")
        for k in head:
            obj = obj[k]
        obj[last] = value
    return edit


def _drop(path: str):
    def edit(obj):
        *head, last = path.split(".")
        for k in head:
            obj = obj[k]
        del obj[last]
    return edit


def _append(path: str, value):
    def edit(obj):
        for k in path.split("."):
            obj = obj[k]
        obj.append(value)
    return edit


ND = {"loop": _loop(PLANTED_RUN, "real", "adult", 4, 200), "state": "abandoned", "why": "a synthetic reason"}


@pytest.mark.parametrize("edit, field", [
    (_set("extra", 1), "the run-id list"),
    (_set("format", "bottomless-g3-runlist-v0"), "format"),
    (_set("prereg_sha256", "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"), "prereg_sha256"),
    (_drop("b6.loop_list_sha256"), "b6"),
    (_set("b6.loop_list_sha256", "A" * 64), "b6.loop_list_sha256"),
    (_set("b6.design_config", "../outside.json"), "b6.design_config"),
    (_set("b6.gate_runs.m2-train-cv", "judge"), "b6.gate_runs"),
    (lambda o: o["b6"]["copies"].__setitem__(f"{PLANTED_RUN}/results.jsonl", "0" * 64), "b6.copies"),
    (_drop("selections.k300"), "selections: lacks k300"),
    (_set("selections.Luna", _sel(["m2-f1-grid"])), "selections: a name"),
    (_set("selections.luna.runs", ["m2-f1-grid", "m2-f1-grid"]), "selections.luna.runs"),
    (_set("selections.luna.runs", []), "selections.luna.runs"),
    (_set("selections.luna.namespace", "pilot"), "selections.luna.namespace"),
    (_set("selections.luna.K", True), "selections.luna.K"),
    (_set("selections.luna.n", []), "selections.luna.n"),
    (_set("selections.luna.draws", [0, 0]), "selections.luna.draws"),
    (_set("selections.luna.expected_loops", 0), "selections.luna.expected_loops"),
    (_set("selections.luna.proposer", {"label": "luna-flex", "tier": "flex"}), "selections.luna.proposer"),
    (_set("selections.luna.proposer", {"kind": 3}), "selections.luna.proposer"),
    (_set("selections.luna.proposer", "luna-flex"), "selections.luna.proposer"),
    (_set("selections.luna.extra", 1), "selections.luna"),
    (_set("selections.online_rank1.partner", "real_greedy"), "selections.online_rank1.partner"),
    (_set("selections.f3.partner", "f3"), "selections.f3.partner"),
    (_append("selections.real_greedy.not_done", ND), "selections.real_greedy.not_done[].loop"),
    (_append("selections.real_greedy.not_done", {**ND, "loop": _loop("m3-real-greedy", "real", "adult", 4, 200),
                                                 "state": "done"}), "selections.real_greedy.not_done[].state"),
    (_append("selections.real_greedy.not_done", {"loop": _loop("m3-real-greedy", "real", "adult", 3, 200),
                                                 "state": "pending", "why": "again"}),
     "selections.real_greedy.not_done: a loop is listed twice"),
    (_set("replacements", [{"run_id": "m2-f1-grid-r1", "loop_id": "main-pool-001-d2-n200-F1-D1-K100-luna-flex",
                            "replaces": _loop("m2-f1-grid", "main", "pool-001", 3, 200)}]), "replacements[]"),
    (_append("excluded", _loop("m2-f1-grid", "main", "pool-001", 2, 200)), "both replaced and excluded"),
    (_append("excluded", _loop("m3-real-greedy", "real", "adult", 3, 200)), "both not done and excluded"),
    (_append("excluded", f"{PLANTED_RUN}-no-loop"), "excluded"),
    (_set("vprime_real_exclusions", "not a list"), "vprime_real_exclusions"),
    (_set("descriptive_runs", [{"run_id": "m2-d2", "arms": [], "use": "x"}]), "descriptive_runs[]"),
])
def test_each_schema_rule_makes_schema_valid_false_naming_the_field_not_its_value(ign, tmp_path, capsys, edit, field):
    obj = _runlist()
    edit(obj)
    f = _write(tmp_path / "runlist.json", obj)
    rc, out, err = _validate(ign, f, capsys)
    assert rc == 1 and out.err == "" and out.out.splitlines()[0] == "schema valid: false"
    assert out.out.splitlines()[-1] == f"runlist sha256: {sha(f.read_bytes())}"
    text = err.read_text(encoding="utf-8")
    assert text.startswith("schema valid: SchemaError: ") and field in text
    assert PLANTED_RUN not in out.out + text


@pytest.mark.parametrize("text, why", [
    ('{"format": 1, "format": 2}', "a key twice"),
    ('{"format": NaN}', "NaN"),
    ("\ufeff{}", "Unexpected UTF-8 BOM"),
    ("[]", "not an object"),
    ("{not json", "Expecting property name"),
])
def test_a_file_that_is_not_strict_json_is_not_valid(ign, tmp_path, capsys, text, why):
    f = tmp_path / "runlist.json"
    f.write_text(text, encoding="utf-8")
    rc, out, err = _validate(ign, f, capsys)
    assert rc == 1 and out.out.splitlines()[0] == "schema valid: false" and why in err.read_text(encoding="utf-8")


VPRIME = "vprime exclusions are amendment 30's"


@pytest.mark.parametrize("edit, false", [
    (None, ()),
    (_set("vprime_real_exclusions", []), (VPRIME,)),  # a real excluded loop missing
    (_append("vprime_real_exclusions", _loop("m2-k300", "main", "pool-002", 0, 200, 300)), (VPRIME,)),  # an SCM loop
    (_append("vprime_real_exclusions", _loop("m3-real-greedy", "real", "higgs", 1, 2000)),
     ("schema valid", VPRIME)),  # listed twice: the schema's distinct-list rule too
    (_append("excluded", _loop("m3-real-greedy", "real", "jannis", 5, 200)), (VPRIME,)),  # a real exclusion not listed
    (lambda o: (o.__setitem__("excluded", [o["excluded"][1]]), o.__setitem__("vprime_real_exclusions", [])), ()),
])
def test_the_vprime_exclusions_are_exactly_the_real_excluded_loops(ign, tmp_path, capsys, edit, false):
    obj = _runlist()
    if edit is not None:
        edit(obj)
    f = _write(tmp_path / "runlist.json", obj)
    rc, out, err = _validate(ign, f, capsys)
    assert (rc, out.out) == (1 if false else 0, _lines(f, false))
    assert err.exists() == ("schema valid" in false)  # a false vprime line raises nothing


@pytest.mark.parametrize("edit", [
    _set("gated_arms", ["F1-fresh-seed"]),
    _set("gated_arms", ["F1-fresh-seed", "F1-fresh-seed"]),
    _set("gated_arms", ["F1", "F1-train-cv"]),  # F1 is not a gated arm
    _set("selections.real_online_rank2.arm", "F1"),  # an online selection's arm not among them
])
def test_gated_arms_named_is_false_unless_two_gated_arms_cover_the_online_selections(ign, tmp_path, capsys, edit):
    obj = _runlist()
    edit(obj)
    f = _write(tmp_path / "runlist.json", obj)
    rc, out, err = _validate(ign, f, capsys)
    assert (rc, out.out) == (1, _lines(f, ("gated arms named",)))


def test_validate_refusals(ign, tmp_path, capsys, monkeypatch):
    f = _write(tmp_path / "runlist.json", _runlist())
    for argv, why in ((["validate", "--runlist", str(tmp_path / "none.json"), "--err", str(ign / "e")], "cannot be read"),
                      (["validate", "--runlist", str(f), "--err", str(tmp_path / "e")], "gitignored"),
                      (["validate", "--runlist", str(f), "--err", str(f)], "input files"),
                      (["validate", "--runlist"], "this script's form")):
        if why == "this script's form":
            with pytest.raises(SystemExit) as e:
                rl.main(argv)
            rc = e.value.code
        else:
            rc = rl.main(argv)
        out = capsys.readouterr()
        assert rc == 2 and out.out == "" and why in out.err and out.err.count("\n") == 1 and str(tmp_path) not in out.err
    assert not list(ign.iterdir()) and f.read_bytes() == _write(tmp_path / "again.json", _runlist()).read_bytes()
    monkeypatch.chdir(tmp_path)
    rc = rl.main(["validate", "--runlist", str(f), "--err", str(ign / "e")])
    out = capsys.readouterr()
    assert (rc, out.out) == (2, "") and "root folder" in out.err


# validate-real-eval ----------------------------------------------------------------------------------------------------
def _real_eval(runlist_sha: str, **over) -> dict:
    obj = {"format": "bottomless-g3-real-eval-v1", "runlist_sha256": runlist_sha, "run_id": "m3-eval-real",
           "input_runs": ["m3-real-greedy"], "design_config": "harness/configs/m3-real-greedy.json",
           "gate_results": "all", "copies": {"m3-real-judge/results.jsonl": "1" * 64,
                                             "m3-real-occam/results.jsonl": "2" * 64,
                                             "m3-real-fresh-seed/results.jsonl": "3" * 64,
                                             "m3-real-train-cv/results.jsonl": "4" * 64},
           "not_complete": []}
    obj.update(over)
    return obj


def _validate_real(ign, rf: Path, f: Path, given: str, capsys):
    err = ign / "real.err"
    rc = rl.main(["validate-real-eval", "--real-eval", str(rf), "--runlist", str(f), "--runlist-sha256", given,
                  "--err", str(err)])
    return rc, capsys.readouterr(), err


def _real_lines(rf: Path, false=()) -> str:
    return "".join(f"{n}: {'false' if n in false else 'true'}\n" for n in ("schema valid", "names the run-id list")) \
        + f"real-eval sha256: {sha(rf.read_bytes())}\n"


def test_a_valid_real_evaluation_file_names_the_run_id_list(ign, tmp_path, capsys):
    f = _write(tmp_path / "runlist.json", _runlist())
    s = sha(f.read_bytes())
    for over in ({}, {"gate_results": "judge-only", "copies": {"m3-real-judge/results.jsonl": "1" * 64}},
                 {"not_complete": ["llm_judge"]}):
        rf = _write(tmp_path / "real-eval.json", _real_eval(s, **over))
        rc, out, err = _validate_real(ign, rf, f, s, capsys)
        assert (rc, out.out, out.err) == (0, _real_lines(rf), "") and not err.exists()


@pytest.mark.parametrize("over, field", [
    ({"extra": 1}, "the real-evaluation file"),
    ({"format": "bottomless-g3-runlist-v1"}, "format"),
    ({"run_id": "dry-1"}, "run_id"),
    ({"input_runs": ["m3-real-greedy", "m3-real-greedy-r1"]}, "input_runs"),
    ({"design_config": "C:/abs/config.json"}, "design_config"),
    ({"gate_results": "some"}, "gate_results"),
    ({"gate_results": "judge-only"}, "copies: not the four real gate runs"),
    # the review's point 7: the runs, not only their count
    ({"gate_results": "judge-only", "copies": {"m3-real-occam/results.jsonl": "2" * 64}},
     "copies: not the four real gate runs"),
    ({"copies": {"m3-real-judge/results.jsonl": "1" * 64, "m3-real-occam/results.jsonl": "2" * 64,
                 "m3-real-fresh-seed/results.jsonl": "3" * 64, "m3-real-other/results.jsonl": "4" * 64}},
     "copies: not the four real gate runs"),
    ({"copies": {"m3-real-judge/decisions.jsonl": "1" * 64}}, "copies: a key"),
    ({"copies": {"m3-real-judge/results.jsonl": "x"}}, "copies: a key"),
    ({"not_complete": ["occam_B16"]}, "not_complete"),
    ({"not_complete": ["llm_judge", "llm_judge"]}, "not_complete"),
])
def test_each_real_evaluation_rule_makes_schema_valid_false(ign, tmp_path, capsys, over, field):
    f = _write(tmp_path / "runlist.json", _runlist())
    s = sha(f.read_bytes())
    rf = _write(tmp_path / "real-eval.json", _real_eval(s, **over))
    rc, out, err = _validate_real(ign, rf, f, s, capsys)
    assert (rc, out.out, out.err) == (1, _real_lines(rf, ("schema valid",)), "")
    assert field in err.read_text(encoding="utf-8")


def test_names_the_run_id_list_is_false_on_any_other_list(ign, tmp_path, capsys):
    f = _write(tmp_path / "runlist.json", _runlist())
    s = sha(f.read_bytes())
    other = copy.deepcopy(_runlist())
    other["gated_arms"].reverse()
    g = _write(tmp_path / "other.json", other)
    cases = ((_real_eval(s), f, sha(g.read_bytes())),  # the --runlist-sha256 given is another list's
             (_real_eval(sha(g.read_bytes())), f, s),  # the file names another list
             (_real_eval(s), g, s))  # the --runlist file is another list
    for obj, runlist, given in cases:
        rf = _write(tmp_path / "real-eval.json", obj)
        rc, out, err = _validate_real(ign, rf, runlist, given, capsys)
        assert (rc, out.out, out.err) == (1, _real_lines(rf, ("names the run-id list",)), "")
        assert not err.exists()


def test_validate_real_eval_refuses_a_malformed_sha256_before_anything(ign, tmp_path, capsys):
    f = _write(tmp_path / "runlist.json", _runlist())
    rf = _write(tmp_path / "real-eval.json", _real_eval(sha(f.read_bytes())))
    for given in ("", "A" * 64, "a" * 63, sha(f.read_bytes()) + " "):
        rc, out, err = _validate_real(ign, rf, f, given, capsys)
        assert (rc, out.out) == (2, "") and "--runlist-sha256 is not 64 lower-case hex" in out.err
        assert given.strip() not in out.err or not given.strip()
    assert not list(ign.iterdir())
