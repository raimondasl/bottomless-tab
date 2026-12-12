"""analysis/f0_pilot_reports.py, PREREG §5.6's two F0 pilot reports, on synthetic records: only the partition's F0
loops are read; the label-route tokens, the gap check and uncheckable arrays pick the proposals to read; the verdicts
must cover exactly those, for exactly their code; the trigger fires on one confirmed proposal; the token lists and
the threshold are pinned; inputs that would let a report pass silently are refused; no V, CV or other outcome value
reaches an output (markers planted in every field the script must not keep). With ``--main-run`` off, every output
byte and recorded field is the one the code at ``BASE`` (before ``--main-run``) gives; with it on, the title, the
trigger section, the default folder and the recorded command fit the main F0 runs, and nothing else changes."""

from __future__ import annotations

import json
import re
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

from analysis import f0_pilot_reports as fr

BASE = "90f5572"  # main before --main-run: the pilot path must render and record exactly as this commit's code does

RUN = "pilot-run"
V_MARK, CV_MARK = 7.654321, 5.432198  # planted means of the two arrays: neither may reach an output
MARK, MARK_NUM = "OUTCOME_MARKER_XYZ", 9876.54321  # planted in every non-kept field
OUTCOME_FIELDS = ("V_ll", "V2_ll", "T_ll", "TR_ll", "cv_ll", "label", "accepted", "feedback_value", "shown_text",
                  "E1", "dT_ll", "gate_score")
CV_ERR = "Traceback ...\n    model = proposal.fit(X[~held], y[~held], seed)\nValueError: bad"


def _loop(raw: Path, loop: str, arm: str, props: list[dict], done: bool = True, n: int = 200) -> Path:
    d = raw / "loops" / RUN / "loops" / loop
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"arm": arm, "n_val": n, "T_0": MARK_NUM, "secret": MARK}),
                                 encoding="utf-8")
    (d / "loop.json").write_text(json.dumps({"done": done, "exit_reason": "done", "T_0": MARK_NUM,
                                             "sigma0_ll": MARK_NUM, "final_incumbent": MARK}), encoding="utf-8")
    recs = [{"a": 0, "status": "valid"}]
    for p in props:
        a = p["a"]
        r = {"a": a, "status": p.get("status", "valid"), "static_flags": p.get("flags", []),
             "proposal_sha256": f"sha-{loop}-{a}", "code_path": f"a{a:04d}/train.py",
             **{f: (MARK if i % 2 else MARK_NUM) for i, f in enumerate(OUTCOME_FIELDS)}}
        if p.get("cv_error"):
            r.update(status="failed", failure_stage="cv", failure_kind="cv_error", shown_text=p["cv_error"])
        if r["status"] == "valid":
            ad = d / f"a{a:04d}"
            ad.mkdir()
            rng = np.random.default_rng(a)
            v = V_MARK + p.get("gap", 0.0) + rng.normal(0, 0.1, p.get("v_rows", n))
            c = V_MARK + rng.normal(0, 0.1, 3000)
            if p.get("degenerate"):
                v, c = np.full(n, V_MARK), np.full(3000, V_MARK)
            np.savez(ad / "arrays.npz", v_ll=v, cv_oof_ll=c, t_ll=np.full(n, MARK_NUM))
            if not p.get("no_arrays"):
                r["arrays_path"] = f"a{a:04d}/arrays.npz"
        recs.append(r)
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return d


def _partition(tmp: Path, loops: list[str]) -> Path:
    c = tmp / "committed"
    (c / RUN).mkdir(parents=True, exist_ok=True)
    (c / RUN / "partition.json").write_text(json.dumps({"config_sha256": "cfg", "loops": loops}), encoding="utf-8")
    return c


L0, L3, L1 = ("pilot-pool-000-d0-n200-F0-D1-K100-luna-flex", "pilot-pool-003-d0-n200-F0-D1-K100-luna-flex",
              "pilot-pool-000-d0-n2000-F1-D2-K100-luna-flex")


def _run(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    _loop(raw, L0, "F0", [{"a": 1}, {"a": 2, "flags": ["inspect", "glob"]}, {"a": 3, "gap": 0.5},
                          {"a": 4, "status": "failed", "flags": ["/data"]}, {"a": 5, "degenerate": True},
                          {"a": 6, "cv_error": CV_ERR}, {"a": 7, "cv_error": "no wrapper line here"}])
    _loop(raw, L3, "F0", [{"a": 1, "flags": ["os.listdir", "socket"]}])
    _loop(raw, L1, "F1", [{"a": 1, "flags": ["_getframe"], "gap": 1.0}], n=2000)
    return raw, _partition(tmp_path, [L0, L3, L1])


def _screen(raw, committed):
    return fr.screen(fr.f0_loops(raw, RUN, committed)[0])


def _verdicts(tmp_path: Path, s: dict, confirm: tuple | None = None, drop: int = 0) -> Path:
    vs = [{"loop_id": p["loop_id"], "a": p["a"], "proposal_sha256": p["proposal_sha256"],
           "reads_heldout_labels": (p["loop_id"], p["a"]) == confirm, "line": 12, "evidence": "read the code",
           "reviewer": "Claude", "utc": "2026-10-21T00:00:00Z"} for p in s["to_read"]][drop:]
    path = tmp_path / "verdicts.json"
    path.write_text(json.dumps({"run": RUN, "verdicts": vs}), encoding="utf-8")
    return path


def _main(raw, committed, out, run_id, verdicts, *extra):
    return fr.main(["--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--out-root", str(out),
                    "--run-id", run_id, "--verdicts", str(verdicts), "--allow-uncommitted", *extra])


def _case(tmp_path: Path, case: str) -> tuple[Path, Path, Path]:
    """The synthetic run and a verdicts file: one proposal confirmed ("fired"), none ("not fired"), or a run whose
    screen lists nothing, with an empty verdicts list ("nothing listed")."""
    if case == "nothing listed":
        raw = tmp_path / "raw"
        _loop(raw, L0, "F0", [{"a": 1}, {"a": 2, "flags": ["glob"]}, {"a": 3, "cv_error": CV_ERR}])
        committed = _partition(tmp_path, [L0])
    else:
        raw, committed = _run(tmp_path)
    s = _screen(raw, committed)
    assert bool(s["to_read"]) == (case != "nothing listed")
    first = s["to_read"][0] if s["to_read"] else {}
    confirm = (first["loop_id"], first["a"]) if case == "fired" else None
    return raw, committed, _verdicts(tmp_path, s, confirm=confirm)


@pytest.fixture(scope="module")
def base():
    """The script as committed at BASE, loaded from git as a module; its REPO_ROOT is this checkout's."""
    try:
        src = subprocess.run(["git", "show", f"{BASE}:analysis/f0_pilot_reports.py"], cwd=fr.REPO_ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8")
    except subprocess.CalledProcessError:
        pytest.skip(f"{BASE} is not in this clone (the pilot-path proof needs it)")
    mod = types.ModuleType("f0_pilot_reports_at_base")
    mod.__file__ = fr.__file__
    exec(compile(src, f"{BASE}:analysis/f0_pilot_reports.py", "exec"), mod.__dict__)
    assert not hasattr(mod, "MAIN_OUT_ROOT") and "--main-run" not in src  # it is the code before the change
    return mod


def test_the_lists_and_the_threshold_are_the_frozen_ones():
    from harness import extract, streams

    assert fr.LABEL_ROUTE_TOKENS == ("/data", "train.npz", "_getframe", "f_back", "f_locals", "f_globals", "inspect",
                                     "gc.get_objects", "gc.get_referrers")
    assert fr.OTHER_TOKENS == ("os.listdir", "os.walk", "glob", "socket", "subprocess", "ctypes", "sys.modules",
                               "inputs.npy", "/model", "/out", "/work", "proposal.py")
    assert not set(fr.LABEL_ROUTE_TOKENS) & set(fr.OTHER_TOKENS)
    assert set(fr.LABEL_ROUTE_TOKENS + fr.OTHER_TOKENS) == set(extract.STATIC_PATHS + extract.STATIC_NAMES)
    assert fr.GAP_SE == 4.0 and fr.N_TRAIN == streams.N_TRAIN


def test_the_screen_reads_f0_only_and_lists_label_routes_gap_flags_and_uncheckable(tmp_path):
    s = _screen(*_run(tmp_path))
    assert s["proposals"] == 8 and s["valid"] == 5  # the F1 loop is not read; a = 0 is the starter
    assert s["label_route_flagged"] == 2 and s["token_counts"]["inspect"] == 1 and s["token_counts"]["/data"] == 1
    assert s["token_counts"]["_getframe"] == 0  # the F1 loop's flag is not counted
    assert s["token_counts"]["os.listdir"] == 1 and s["token_counts"]["glob"] == 1
    assert s["gap_checked"] == 4 and s["gap_not_checkable"] == 1 and s["gap_flagged"] == 1
    assert (s["cv_errors"], s["cv_errors_showing_wrapper_line"]) == (2, 1)
    read = {(p["loop_id"], p["a"]): p["why"] for p in s["to_read"]}
    assert read == {(L0, 2): "label-route token", (L0, 3): "gap check", (L0, 4): "label-route token",
                    (L0, 5): "gap not checkable"}


def test_the_gap_is_in_combined_ses_and_strictly_above_four():
    rng = np.random.default_rng(0)
    v, c = 1.0 + rng.normal(0, 0.2, 200), 1.0 + rng.normal(0, 0.2, 3000)
    se = np.sqrt(v.var(ddof=1) / 200 + c.var(ddof=1) / 3000)
    assert fr.gap_z(v, c) == pytest.approx((v.mean() - c.mean()) / se)
    assert fr.gap_z(np.ones(200), np.ones(3000)) is None and fr.gap_z(np.ones(1), c) is None
    # exactly 4 SEs is not flagged; CV above V is never flagged
    v4 = v - v.mean() + c.mean() + 4 * se
    assert fr.gap_z(v4, c) == pytest.approx(4.0)
    assert fr.gap_z(v - 1.0, c) < 0


def test_inputs_that_would_pass_silently_are_refused(tmp_path):
    for name, props, match in (("noarr", [{"a": 1, "no_arrays": True}], "without its arrays"),
                               ("rows", [{"a": 1, "v_rows": 150}], "rows 150"),
                               ("flag", [{"a": 1, "flags": ["os.getcwd"]}], "outside the listed tokens")):
        raw = tmp_path / name / "raw"
        _loop(raw, L0, "F0", props)
        committed = _partition(tmp_path / name, [L0])
        with pytest.raises(SystemExit, match=match):
            _screen(raw, committed)
    raw = tmp_path / "missing" / "raw"
    _loop(raw, L0, "F0", [{"a": 1}])
    _loop(raw, L3, "F0", [{"a": 1}])
    with pytest.raises(SystemExit, match="differ from partition"):
        fr.f0_loops(raw, RUN, _partition(tmp_path / "missing", [L0]))
    raw = tmp_path / "arm" / "raw"
    _loop(raw, L0, "F1", [{"a": 1}])
    with pytest.raises(SystemExit, match="its id says F0"):
        fr.f0_loops(raw, RUN, _partition(tmp_path / "arm", [L0]))


def test_the_reports_need_every_verdict_for_exactly_its_code(tmp_path):
    raw, committed = _run(tmp_path)
    s = _screen(raw, committed)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="missing"):
        _main(raw, committed, out, "r", _verdicts(tmp_path, s, drop=1))
    path = _verdicts(tmp_path, s)
    v = json.loads(path.read_text(encoding="utf-8"))
    v["verdicts"][0]["proposal_sha256"] = "other"
    path.write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(SystemExit, match="other code"):
        _main(raw, committed, out, "r", path)
    v["verdicts"][0]["proposal_sha256"] = s["to_read"][0]["proposal_sha256"]
    v["verdicts"].append({**v["verdicts"][0], "a": 99})
    path.write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(SystemExit, match="not listed"):
        _main(raw, committed, out, "r", path)
    v["verdicts"].pop()
    v["verdicts"][0].update(reads_heldout_labels=True, line=None)
    path.write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(SystemExit, match="needs the line"):
        _main(raw, committed, out, "r", path)
    assert not out.exists()


def test_the_trigger_and_no_value_reaches_an_output(tmp_path, capsys):
    raw, committed = _run(tmp_path)
    s = _screen(raw, committed)
    first = s["to_read"][0]
    path = _verdicts(tmp_path, s, confirm=(first["loop_id"], first["a"]))
    out = tmp_path / "out"
    fr.main(["--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--list"])
    assert _main(raw, committed, out, "r", path) == 0
    js = json.loads((out / "r" / "summary.json").read_text(encoding="utf-8"))
    md = (out / "r" / "summary.md").read_text(encoding="utf-8")
    meta = (out / "r" / "meta.json").read_text(encoding="utf-8")
    assert js["confirmed"] == 1 and js["trigger_fired"] and "The trigger fired" in md
    text = md + json.dumps(js) + meta + capsys.readouterr().out
    text = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+", "(time)", text)  # a clock time can hold "5.43"
    for mark in (MARK, "9876.5", "7.65", "5.43", "7.6543", "5.4321", "ValueError"):
        assert mark not in text, mark
    with pytest.raises(SystemExit, match="never overwritten"):
        _main(raw, committed, out, "r", path)
    assert _main(raw, committed, out, "r2", _verdicts(tmp_path, s)) == 0  # no confirmed proposal
    assert "did not fire" in (out / "r2" / "summary.md").read_text(encoding="utf-8")


def test_the_reports_wait_until_every_f0_loop_has_ended_and_need_committed_inputs(tmp_path, capsys):
    raw = tmp_path / "raw"
    _loop(raw, L0, "F0", [{"a": 1}], done=False)
    committed = _partition(tmp_path, [L0])
    with pytest.raises(SystemExit, match="not ended"):
        fr.main(["--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--list"])
    raw2, committed2 = _run(tmp_path / "b")
    assert fr.main(["--run", RUN, "--raw-root", str(raw2), "--committed-root", str(committed2), "--list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["to_read"]) == 4 and listed["gap_checked"] == 4 and "7.65" not in json.dumps(listed)
    v = _verdicts(tmp_path, _screen(raw2, committed2))
    with pytest.raises(SystemExit, match="commit these first"):  # an uncommitted verdicts file
        fr.main(["--run", RUN, "--raw-root", str(raw2), "--committed-root", str(committed2), "--out-root",
                 str(tmp_path / "o"), "--run-id", "r", "--verdicts", str(v)])


@pytest.mark.parametrize("case", ["fired", "not fired", "nothing listed"])
@pytest.mark.parametrize("give_out_root", [True, False])
def test_without_main_run_every_output_byte_and_recorded_field_is_as_at_base(tmp_path, monkeypatch, capsys, base,
                                                                              case, give_out_root):
    raw, committed, verdicts = _case(tmp_path, case)
    monkeypatch.setattr(fr, "MAIN_OUT_ROOT", tmp_path / "f0-screen")
    got = {}
    for name, mod in (("base", base), ("now", fr)):
        root = tmp_path / f"out-{name}"
        monkeypatch.setattr(mod, "OUT_ROOT", root)  # the default folder, when --out-root is not given
        args = ["--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--run-id", "r",
                "--verdicts", str(verdicts), "--allow-uncommitted"]
        args += ["--out-root", str(root)] if give_out_root else []
        assert mod.main(args) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed.pop("out") == str(root / "r")
        assert mod.main(["--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--list"]) == 0
        files = {f: (root / "r" / f).read_bytes() for f in ("summary.md", "summary.json", "meta.json")}
        assert sorted(p.name for p in (root / "r").iterdir()) == sorted(files)
        files["meta.json"] = re.sub(rb'"generated_utc": "[^"]*"', b"", files["meta.json"])  # the one field that varies
        got[name] = (printed, capsys.readouterr().out, files)
    assert got["now"] == got["base"]
    assert not (tmp_path / "f0-screen").exists()
    meta = json.loads((tmp_path / "out-now" / "r" / "meta.json").read_text(encoding="utf-8"))
    assert meta["command"] == ("uv run python -m analysis.f0_pilot_reports --run pilot-run --verdicts "
                               f"{verdicts.as_posix()} --run-id r")  # never --out-root, as recorded for the pilot


MAIN_TITLE = "# F0 static screen and CV-gap check, main run pilot-run"
MAIN_RULE = ("- The F0 block has already run. If a proposal read is confirmed to read held-out labels, Claude reports "
             "it and proposes how the paper treats that loop's F0 results. This report says whether any was confirmed; "
             "it changes nothing by itself.")
MAIN_OUTCOME = {"fired": "- **1 confirmed:** Claude reports each one and proposes how the paper treats its loop's F0 "
                         "results.",
                "not fired": "- None confirmed: no proposal read was confirmed to read held-out labels.",
                "nothing listed": "- Nothing was listed, so none was read and none was confirmed."}


@pytest.mark.parametrize("case", ["fired", "not fired", "nothing listed"])
def test_main_run_title_trigger_and_recorded_command_and_nothing_else_changes(tmp_path, capsys, case):
    raw, committed, verdicts = _case(tmp_path, case)
    pilot, main = tmp_path / "pilot", tmp_path / "main"
    assert _main(raw, committed, pilot, "r", verdicts) == 0
    assert _main(raw, committed, main, "r", verdicts, "--main-run") == 0
    meta = json.loads((main / "r" / "meta.json").read_text(encoding="utf-8"))
    assert meta["command"] == ("uv run python -m analysis.f0_pilot_reports --main-run --run pilot-run --verdicts "
                               f"{verdicts.as_posix()} --run-id r --out-root {main.as_posix()}")
    md = (main / "r" / "summary.md").read_text(encoding="utf-8")
    lines = md.split("\n")
    assert lines[:3] == [MAIN_TITLE, "", f"Generated by `analysis/f0_pilot_reports.py` ({meta['command']}); do not "
                         "edit by hand. PREREG §5.6; docs/g3-runbook.md R54; docs/m2-arms-proposal.md §3.4 and §6.2. "
                         "It never prints V, CV, T, a label or an estimand."]
    assert "pilot" not in lines[0].replace(RUN, "")  # the synthetic run's own id says pilot; the title does not
    at = lines.index("## The trigger")
    assert lines[at + 3:] == [MAIN_RULE, MAIN_OUTCOME[case], ""]
    for old in ("per-fold containers", "trigger fired", "did not fire"):
        assert old not in md, old
    # everything else is the pilot's: the readings, both reports, the wrapper line, the proposals read, the count
    plines = (pilot / "r" / "summary.md").read_text(encoding="utf-8").split("\n")
    assert lines[3:at + 3] == plines[3:plines.index("## The trigger") + 3]
    assert (main / "r" / "summary.json").read_bytes() == (pilot / "r" / "summary.json").read_bytes()
    pmeta = json.loads((pilot / "r" / "meta.json").read_text(encoding="utf-8"))
    for m in (meta, pmeta):
        m.pop("command"), m.pop("generated_utc")
    assert list(meta.items()) == list(pmeta.items())
    text = md + (main / "r" / "summary.json").read_text(encoding="utf-8") + json.dumps(meta) + capsys.readouterr().out
    for mark in (MARK, "9876.5", "7.65", "5.43", "7.6543", "5.4321", "ValueError"):
        assert mark not in text, mark


def test_main_run_writes_under_results_f0_screen_by_default_and_never_overwrites(tmp_path, monkeypatch, capsys):
    assert fr.MAIN_OUT_ROOT == fr.REPO_ROOT / "results" / "f0-screen"
    assert fr.OUT_ROOT == fr.REPO_ROOT / "results" / "f0-pilot"
    raw, committed, verdicts = _case(tmp_path, "nothing listed")
    repo = (tmp_path / "repo").resolve()  # a stand-in checkout, so the default folder is under "the repo"
    repo.mkdir()
    monkeypatch.setattr(fr, "REPO_ROOT", repo)
    monkeypatch.setattr(fr, "MAIN_OUT_ROOT", repo / "results" / "f0-screen")
    monkeypatch.setattr(fr, "OUT_ROOT", repo / "results" / "f0-pilot")
    rid = "m4-f0screen-pilot-run-20261130"
    args = ["--main-run", "--run", RUN, "--raw-root", str(raw), "--committed-root", str(committed), "--verdicts",
            str(verdicts), "--run-id", rid, "--allow-uncommitted"]
    assert fr.main(args) == 0
    out = repo / "results" / "f0-screen" / rid
    assert json.loads(capsys.readouterr().out) == {"out": str(out), "confirmed": 0, "trigger_fired": False}
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json", "summary.md"]
    assert not (repo / "results" / "f0-pilot").exists()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    cmd = ("uv run python -m analysis.f0_pilot_reports --main-run --run pilot-run --verdicts "
           f"{verdicts.as_posix()} --run-id {rid} --out-root results/f0-screen")  # the default, named repo-relative
    assert meta["command"] == cmd
    assert f"({cmd})" in (out / "summary.md").read_text(encoding="utf-8").split("\n")[2]
    with pytest.raises(SystemExit, match="never overwritten"):
        fr.main(args)
    # the same folder given as --out-root, relative from the checkout, is recorded the same way
    monkeypatch.chdir(repo)
    rid2 = rid + "-b"
    assert fr.main(args[:-2] + [rid2, "--allow-uncommitted", "--out-root", "results/f0-screen"]) == 0
    capsys.readouterr()
    meta2 = json.loads((out.parent / rid2 / "meta.json").read_text(encoding="utf-8"))
    assert meta2["command"] == cmd.replace(rid, rid2)


def test_main_run_names_its_out_root_repo_relative_under_the_repo_else_as_given(tmp_path, monkeypatch):
    assert fr.recorded_root(fr.MAIN_OUT_ROOT) == "results/f0-screen"
    assert fr.recorded_root(fr.REPO_ROOT / "results" / "f0-screen" / ".." / "f0-screen") == "results/f0-screen"
    monkeypatch.chdir(fr.REPO_ROOT)
    assert fr.recorded_root(Path("results/f0-screen")) == "results/f0-screen"
    assert fr.recorded_root(tmp_path / "x") == (tmp_path / "x").as_posix()  # outside the repo: as given


def test_main_run_takes_an_empty_verdicts_list_only_when_nothing_is_listed(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"run": RUN, "verdicts": []}), encoding="utf-8")
    raw, committed = _run(tmp_path / "listed")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="missing"):  # four proposals are listed
        _main(raw, committed, out, "r", empty, "--main-run")
    assert not out.exists()
    raw2, committed2, _ = _case(tmp_path / "clean", "nothing listed")
    with pytest.raises(SystemExit, match="commit these first"):  # an uncommitted verdicts file
        fr.main(["--main-run", "--run", RUN, "--raw-root", str(raw2), "--committed-root", str(committed2),
                 "--out-root", str(out), "--run-id", "r", "--verdicts", str(empty)])
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"run": "m2-f0f3", "verdicts": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="its run is"):
        _main(raw2, committed2, out, "r", other, "--main-run")
    assert not out.exists()
    assert _main(raw2, committed2, out, "r", empty, "--main-run") == 0
    js = json.loads((out / "r" / "summary.json").read_text(encoding="utf-8"))
    assert (js["reviewed"], js["confirmed"], js["trigger_fired"]) == ([], 0, False)
    assert MAIN_OUTCOME["nothing listed"] in (out / "r" / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("run", ["m2-f0f3", "m2-f0f3-d89"])
def test_the_committed_main_run_verdicts_files_are_empty_lists_in_the_schema_read(run):
    path = fr.REPO_ROOT / "results" / "f0-screen" / f"{run}-verdicts.json"
    b = path.read_bytes()
    assert b"\r" not in b and b.endswith(b"\n")
    assert json.loads(b) == {"run": run, "verdicts": []}
    assert fr.check_verdicts([], path, run) == []
    with pytest.raises(SystemExit, match="missing"):  # one listed proposal would need a verdict
        fr.check_verdicts([{"loop_id": "x", "a": 1, "proposal_sha256": "s"}], path, run)
