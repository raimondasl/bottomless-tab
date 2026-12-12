"""analysis/g3_cost_check.py, G3's held cost-row check (docs/g3-runbook.md section 3, Gap 6; step A9): it prints only
its four fixed pass-or-fail lines, refuses (exit 2) on every rule it states with one fixed line and nothing left
behind, reads the ledgers read-only, and never prints a total, a count or a field.

On synthetic files under tmp_path only: a temporary git repository as the module's ``REPO`` (and the working folder),
a synthetic results/costs.csv committed there, held rows appended to its working copy, and ledgers under its
results/raw/loops written by ``harness.budget``'s own writer (``Budget``, ``Ledger.add_call``, ``Budget.batch``), so
``budget.spend_summary`` reads real-format files. No real cost row, ledger, key or record is read.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import b1_check as b1c
from analysis import g3_cost_check as gc
from analysis import m3_budget
from harness import budget, llm, records

REPO = Path(__file__).resolve().parents[1]
# CLAUDE.md's 24 cost-row columns, as tests/test_m3_budget.py lists them
FIELDS = ("timestamp_utc,run_id,milestone,experiment,arm,instance_id,n_val,draw,model_requested,model_returned,"
          "provider,service_tier,reasoning_effort,n_calls,input_tokens,cached_input_tokens,output_tokens,"
          "reasoning_tokens,cost_usd_list,cost_usd_billed_est,price_source_date,cpu_core_hours,git_commit,"
          "notes").split(",")
PLANTED_COUNT = "98765"  # planted in synthetic rows: must never reach stdout, stderr or the err file
PLANTED_COST = "123.456789"
PLANTED_TIME = "2026-11-01T12:34:56+00:00"
PLANTED_NOTE = "PLANTED-NOTE-zq"
PLANTED_RUN = "zz-planted-run-77"
PLANTED_TEXT = "PLANTED-98765"
# main's rows: $10 (M1), $20 (M2: list 20 binds over billed 15), $6 (M3: billed 6 binds over list 5); $36, M3 $6
BASE = (("m1-x", "M1", "m1-x", "F1", "10", "10"), ("m2-x", "M2", "m2-x", "F1", "20", "15"),
        ("m3-real-greedy", "M3", "m3-real-greedy", "F1", "5", "6"))
# the held runs' calls (role, list, cost): $3.75 in all, every value exact in binary; recorded $39.75, M3 $9.75
HELD = {"m3-real-judge-pilot": [("llm-judge", 0.25, 0.5)], "m3-real-judge": [("llm-judge", 1.0, 1.0)],
        "m3-real-occam-pilot": [("occam-describer", 0.25, 0.25), ("occam-reproducer", 0.5, 0.5)],
        "m3-real-occam": [("occam-describer", 0.5, 0.5), ("occam-reproducer", 1.0, 1.0)]}
RECORDED, RECORDED_M3 = 39.75, 9.75
# the live approved total, saved at import before the fixture below patches it: $500 from 2026-11-30 (piece 5, the
# Sonnet arm's block), so a run of the G3 cost check after that refuses with LIMITS; analysis/g3_cost_check.py is a G3
# record and stays as it was, at the $431 its approved texts name
LIVE_APPROVED_USD = llm.APPROVED_USD


@pytest.fixture(autouse=True)
def _g3s_approved_total(monkeypatch):
    """Every test runs at the approved total the G3 check was written for (``gc.APPROVED_USD``, $431), not the live
    $500 (piece 5), so the check's own rules are tested as they stood."""
    monkeypatch.setattr(llm, "APPROVED_USD", gc.APPROVED_USD)


def crow(run_id, milestone, experiment, arm, list_usd, billed="", **kw) -> dict:
    r = dict.fromkeys(FIELDS, "")
    r.update(run_id=run_id, milestone=milestone, experiment=experiment, arm=arm, cost_usd_list=list_usd,
             cost_usd_billed_est=billed, n_calls="3", model_requested="gpt-6-luna", provider="openai")
    r.update(kw)
    return r


def held_row(run_id="m3-real-judge", list_usd="0.5", billed="", milestone="M3", experiment=None, arm=None, **kw):
    exp = experiment or gc.GATE_RUNS.get(run_id, "gate-judge")
    return crow(run_id, milestone, exp, arm or gc.ROLES.get(exp, ("llm-judge",))[0], list_usd, billed, **kw)


def _git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


def call_rec(run_id: str, role: str, tag: str, list_usd: float, cost_usd: float, milestone: str = "M3") -> dict:
    gate = "judge" if role == "llm-judge" else "occam"
    loop = f"gate-{gate}/m3-real-greedy/{tag}"
    return {"type": "call", "call_id": f"{loop}/a0/0", "run_id": run_id, "loop_id": loop, "a": 0, "try": 0,
            "milestone": milestone, "experiment": f"gate-{gate}", "arm": role, "instance_id": "zz", "n_val": 200,
            "draw": "real:0", "provider": "openai", "model_requested": "gpt-6-luna", "tier_requested": "flex",
            "reasoning_effort": "medium", "max_tokens": 100, "price_source_date": "2026-10-07",
            "utc": "2026-11-25T00:00:00+00:00", "source": "live", "model_returned": "gpt-6-luna",
            "service_tier": "flex", "input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5,
            "reasoning_tokens": 0, "cost_usd_list": list_usd, "cost_usd_provider": None, "cost_usd": cost_usd,
            "problem": None, "detail": None, "flags": [], "tier_mismatch": False}


def ledger(raw: Path, costs: Path, run_id: str, calls, *, batch: bool = True, milestone: str = "M3",
           tag: str = "s1") -> None:
    """One session of a run through ``harness.budget``'s own writer: its calls added to the run's ledger and, with
    ``batch``, batched to costs.csv (``Budget.batch``: one gate batch, rows by role)."""
    b = budget.Budget(run_id, raw, milestone, None, costs_csv=costs, git_commit="0" * 40)
    for i, (role, lu, cu) in enumerate(calls):
        b.ledger.add_call(call_rec(run_id, role, f"{tag}-{i}", lu, cu, milestone))
    if batch:
        b.batch(cpu_core_hours={})
    records.close_jsonl()


def append(costs: Path, rows) -> None:
    llm.append_rows(costs, list(rows))


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    """A temporary repository that ignores ign/ and results/raw/, with an empty ign/; git reads no global or system
    configuration."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    (tmp_path / "gitconfig").write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / ".gitignore").write_text("ign/\nresults/raw/\n", encoding="utf-8")
    (repo / "ign").mkdir()
    return repo


def build(repo: Path, monkeypatch, committed=(), runs=HELD, base=BASE) -> SimpleNamespace:
    """``base`` and ``committed`` rows committed as HEAD's results/costs.csv; each run's calls batched to the working
    copy through its ledger; the module's ``REPO`` and the working folder set to ``repo``."""
    costs = repo / "results" / "costs.csv"
    append(costs, [crow(*b) for b in base] + list(committed))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    head = costs.read_bytes()  # HEAD's bytes
    raw = repo / "results" / "raw" / "loops"
    for run_id, calls in runs.items():
        ledger(raw, costs, run_id, calls)
    monkeypatch.setattr(gc, "REPO", repo)
    monkeypatch.setattr(gc, "_own_code", lambda: None)
    monkeypatch.chdir(repo)
    return SimpleNamespace(repo=repo, costs=costs, raw=raw, err=repo / "ign" / "cost.err", head=head)


@pytest.fixture
def world(git_repo, monkeypatch):
    return build(git_repo, monkeypatch)


def run(capsys, err="ign/cost.err", raw="results/raw/loops", *extra) -> tuple[int, str, str]:
    rc = gc.main(["--raw-root", raw, "--err", err, *extra])
    o = capsys.readouterr()
    return rc, o.out, o.err


def lines(*fails: int) -> str:
    out = [f"{line}: {'fail' if i in fails else 'pass'}" for i, line in enumerate(gc.LINES)]
    return "".join(x + "\n" for x in out + [f"fits: {'fail' if fails else 'pass'}"])


def tree(root: Path) -> list[tuple[str, ...]]:
    """Everything under ``root`` but .git: a file as (its path, the sha256 of its bytes), a folder as (its path,), so
    a before-and-after comparison covers contents too (results/costs.csv rewritten in place, a ledger's tail repaired
    or a pending batch committed would show)."""
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        out.append((rel.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file() else (rel.as_posix(),))
    return sorted(out)


def refused(text: str) -> str:
    return f"refused: {text}\n"


# the constants ---------------------------------------------------------------------------------------------------
def test_the_constants_are_the_codes_and_the_approved_texts():
    from gates import judge, occam

    assert list(llm.COLUMNS) == FIELDS and len(FIELDS) == 24
    assert gc.ROLES == {f"gate-{judge.GATE}": (judge.ROLE,), f"gate-{occam.GATE}": tuple(occam.ROLES)}
    assert set(gc.GATE_RUNS.values()) == set(gc.ROLES)
    assert sorted(gc.GATE_RUNS) == sorted(["m3-real-judge-pilot", "m3-real-judge", "m3-real-occam-pilot",
                                           "m3-real-occam"])
    assert (gc.APPROVED_USD, gc.M3_CAP_USD, gc.MVP_CAP_USD, gc.TAGGING_PENDING_USD) == (431.0, 250.0, 500.0, 33.02)
    assert gc.limits_hold() is True  # under the fixture, this checkout's code holds the approved limits
    assert LIVE_APPROVED_USD == 500.0 != gc.APPROVED_USD  # piece 5 (2026-11-30)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(llm, "APPROVED_USD", LIVE_APPROVED_USD)
        assert gc.limits_hold() is False  # at the live value the check refuses with LIMITS
    assert gc.limits_hold() is True


def test_its_own_code_check_passes_here_and_refuses_another_repo(tmp_path, monkeypatch):
    gc._own_code()  # this checkout's modules come from this checkout
    monkeypatch.setattr(gc, "REPO", tmp_path)
    with pytest.raises(b1c.Refusal) as e:
        gc._own_code()
    assert str(e.value) == gc.NOT_MINE


def test_spend_summarys_ledger_figures_do_not_depend_on_the_milestone(git_repo, monkeypatch):
    """Amendment A: the unbatched ledger spend and the missing batches are every ledger's, whatever the milestone
    argument; only the milestone's own figure filters by the ledger's header."""
    w = build(git_repo, monkeypatch)
    ledger(w.raw, w.costs, "m2-zz-other", [("llm-judge", 0.25, 0.25)], batch=False, milestone="M2")
    by = {m: budget.spend_summary(w.raw, m, w.costs) for m in ("M1", "M2", "M3")}
    assert {m: (s.unbatched, s.lost_batches) for m, s in by.items()} == {m: (0.25, ()) for m in by}
    assert (by["M2"].unbatched_milestone, by["M3"].unbatched_milestone) == (0.25, 0.0)


# the clean case ------------------------------------------------------------------------------------------------------
def test_the_clean_case_prints_the_four_pass_lines_and_leaves_nothing(world, capsys):
    before = tree(world.repo)
    rc, out, err = run(capsys)
    assert (rc, out, err) == (0, lines(), "")
    assert tree(world.repo) == before and not world.err.exists()


def test_absolute_paths_work_too(world, capsys):
    rc, out, err = run(capsys, str(world.err), str(world.raw))
    assert (rc, out, err) == (0, lines(), "")


def test_running_it_twice_gives_the_same_lines(world, capsys):
    first = run(capsys)
    assert run(capsys) == first == (0, lines(), "")


# the limits at their boundaries ------------------------------------------------------------------------------------
@pytest.mark.parametrize("billed_side", [False, True], ids=["list-binds", "billed-binds"])
@pytest.mark.parametrize("line, milestone, at", [(0, "M2", 431 - RECORDED), (1, "M3", 250 - RECORDED_M3)],
                         ids=["approved-431", "m3-250"])
@pytest.mark.parametrize("over", [False, True], ids=["at", "above"])
def test_each_limit_at_its_boundary(git_repo, monkeypatch, capsys, line, milestone, at, over, billed_side):
    """Recorded spend at exactly $431 (M3's at exactly $250) passes, and $0.000001 more fails that line alone. The
    boundary row is main's and the held rows are needed to reach it, so main's rows and the held rows both count; the
    larger of list and billed counts, whichever side holds it."""
    value = f"{at:.2f}" + ("0001" if over else "")
    big, small = (value, "1") if not billed_side else ("1", value)
    w = build(git_repo, monkeypatch, committed=[crow("zz-boundary", milestone, "zz", "F1", big, small)])
    before = tree(w.repo)
    rc, out, err = run(capsys)
    assert (rc, out, err) == ((1, lines(line), "") if over else (0, lines(), ""))
    assert not w.err.exists() and tree(w.repo) == before  # a fail leaves no err file and changes nothing either


@pytest.mark.parametrize("over", [False, True], ids=["at", "above"])
def test_k6_at_its_boundary(git_repo, monkeypatch, capsys, over):
    """K6 fails only above $500: with the tagging's pending spend set to $100 (so that K6 can fail while recorded
    spend still fits $431; at $33.02 it cannot), a projection of exactly $500 passes and $0.000001 more fails K6's line
    alone."""
    monkeypatch.setattr(gc, "TAGGING_PENDING_USD", 100.0)
    value = f"{400 - RECORDED:.2f}" + ("0001" if over else "")
    w = build(git_repo, monkeypatch, committed=[crow("zz-boundary", "M2", "zz", "F1", "1", value)])
    before = tree(w.repo)
    rc, out, err = run(capsys)
    assert (rc, out, err) == ((1, lines(2), "") if over else (0, lines(), ""))
    assert not w.err.exists() and tree(w.repo) == before  # a fail leaves no err file and changes nothing either


def test_with_the_real_tagging_figure_k6_fails_only_beside_the_approved_pieces(git_repo, monkeypatch, capsys):
    build(git_repo, monkeypatch, committed=[crow("zz-big", "M2", "zz", "F1", "470")])
    assert run(capsys) == (1, lines(0, 2), "")


def test_main_rows_of_other_milestones_do_not_count_toward_m3(git_repo, monkeypatch, capsys):
    """A main M1 row that would take M3 past its $250 if it counted toward M3 leaves M3's line passing (the boundary
    tests show that main's and the held rows count toward recorded spend and K6, and main's M3 rows toward M3's)."""
    build(git_repo, monkeypatch, committed=[crow("zz-m1", "M1", "zz", "F1", f"{250 - RECORDED_M3 + 1:.2f}")])
    assert run(capsys) == (0, lines(), "")


def test_a_blank_billed_field_with_a_valid_list_cost_passes_and_counts(git_repo, monkeypatch, capsys):
    w = build(git_repo, monkeypatch, committed=[crow("zz-fill", "M2", "zz", "F1", f"{431 - RECORDED - 0.25:.2f}")])
    append(w.costs, [held_row("m3-real-judge", "0.25", "")])
    assert run(capsys) == (0, lines(), "")
    append(w.costs, [held_row("m3-real-judge", "0.000001", "")])
    assert run(capsys) == (1, lines(0), "")


def test_one_field_below_0_beside_a_larger_valid_one_passes_and_counts_the_larger(git_repo, monkeypatch, capsys):
    """Amendment B, as the cost refusal's text says: only the row's cost (the larger of list and billed) is checked,
    not each field. A held row with list -1 and billed 0.5 passes and counts 0.5: recorded spend then sits at exactly
    $431 (passes), and $0.000001 more fails line 1 (it would still pass had the row counted -1 or 0)."""
    w = build(git_repo, monkeypatch, committed=[crow("zz-fill", "M2", "zz", "F1", f"{431 - RECORDED - 0.5:.2f}")])
    append(w.costs, [held_row("m3-real-judge", "-1", "0.5")])
    assert run(capsys) == (0, lines(), "")
    append(w.costs, [held_row("m3-real-judge", "0.000001", "")])
    assert run(capsys) == (1, lines(0), "")


# planted values never leak ---------------------------------------------------------------------------------------
def test_planted_values_never_leak(git_repo, monkeypatch, capsys):
    w = build(git_repo, monkeypatch, committed=[crow(PLANTED_RUN, "M2", "zz", "F1", PLANTED_COST, n_calls=PLANTED_COUNT,
                                                     timestamp_utc=PLANTED_TIME, notes=PLANTED_NOTE)])
    append(w.costs, [held_row("m3-real-judge", "0.000123", n_calls=PLANTED_COUNT, timestamp_utc=PLANTED_TIME,
                              notes=PLANTED_NOTE + "-held")])
    rc, out, err = run(capsys)
    assert (rc, err) == (0, "")
    fixed = re.compile(r"(recorded spend fits the approved \$431|recorded M3 spend fits M3's \$250|projected MVP "
                       r"spend after descoping stays under \$500 \(K6\)|fits): (pass|fail)")
    assert [bool(fixed.fullmatch(x)) for x in out.splitlines()] == [True] * 4
    for planted in (PLANTED_COST, PLANTED_COUNT, PLANTED_TIME, PLANTED_NOTE, PLANTED_RUN, "m3-real", "123", "39.75"):
        assert planted not in out + err
    rest = out
    for fixed_text in ("$431", "$250", "$500", "K6", "M3"):  # the fixed wording's only digits ("M3" in line 2's)
        rest = rest.replace(fixed_text, "")
    assert not re.search(r"\d", rest)
    assert not w.err.exists()


# the refusals ----------------------------------------------------------------------------------------------------
def _set(w, data: bytes) -> None:
    w.costs.write_bytes(data)


def _append_raw(w, data: bytes) -> None:
    with open(w.costs, "ab") as f:
        f.write(data)


def _strip_run_rows(w, run_id: str) -> None:
    head, work = w.head, w.costs.read_bytes()
    kept = [ln for ln in work[len(head):].split(b"\n") if ln and f",{run_id},".encode() not in ln]
    _set(w, head + b"".join(ln + b"\n" for ln in kept))


def _lost_batch(w) -> None:
    """A committed batch of another run whose rows the working copy no longer holds (its call at $0, so only the
    missing batch is wrong)."""
    ledger(w.raw, w.costs, "m3-zz-extra", [("llm-judge", 0.0, 0.0)])
    _strip_run_rows(w, "m3-zz-extra")


def _crlf(w) -> None:
    data = w.costs.read_bytes()
    i = data.index(b"\n")
    _set(w, data[:i] + b"\r" + data[i:])


def _edit_committed(w) -> None:
    _set(w, w.costs.read_bytes().replace(b"m2-x", b"m2-y", 1))


def _pilot_ledger_without_rows(w) -> None:
    _strip_run_rows(w, "m3-real-occam-pilot")
    (w.raw / "m3-real-occam-pilot" / budget.LEDGER).unlink()
    ledger(w.raw, w.costs, "m3-real-occam-pilot", [], batch=False)  # a ledger with its header only


REFUSALS = {
    "torn last line": (lambda w: _append_raw(w, b"m3-real-judge,M3"), gc.TORN),
    "missing costs.csv": (lambda w: w.costs.unlink(), gc.TORN),
    "crlf rewrite of a committed line": (_crlf, gc.NOT_PREFIX),
    "edited committed row": (_edit_committed, gc.NOT_PREFIX),
    "no appended row": (lambda w: _set(w, w.head), gc.NO_ROW),
    "only a blank line appended": (lambda w: _set(w, w.head + b"\n"), gc.NO_ROW),
    "another run": (lambda w: append(w.costs, [held_row("m3-real-greedy", experiment="gate-judge",
                                                        arm="llm-judge")]), gc.NOT_GATE_ROW),
    "another milestone": (lambda w: append(w.costs, [held_row(milestone="M2")]), gc.NOT_GATE_ROW),
    "another experiment": (lambda w: append(w.costs, [held_row(experiment="gate-occam",
                                                               arm="occam-describer")]), gc.NOT_GATE_ROW),
    "another role": (lambda w: append(w.costs, [held_row(arm="occam-describer")]), gc.NOT_GATE_ROW),
    "a ragged row": (lambda w: _append_raw(w, b"2026-11-25,m3-real-judge,M3,gate-judge,llm-judge\n"),
                     gc.NOT_GATE_ROW),
    "a missing pilot run": (_pilot_ledger_without_rows, gc.MISSING_RUN),
    "a missing ledger": (lambda w: (w.raw / "m3-real-judge" / budget.LEDGER).unlink(), gc.NO_LEDGERS),
    "cost abc": (lambda w: append(w.costs, [held_row(list_usd="abc")]), gc.COST),
    "cost -1": (lambda w: append(w.costs, [held_row(list_usd="-1", billed="-1")]), gc.COST),
    "cost nan": (lambda w: append(w.costs, [held_row(list_usd="nan")]), gc.COST),
    "cost inf": (lambda w: append(w.costs, [held_row(list_usd="inf")]), gc.COST),
    "unbatched ledger spend": (lambda w: ledger(w.raw, w.costs, "m3-real-judge", [("llm-judge", 0.25, 0.25)],
                                                batch=False, tag="s2"), gc.LEDGER),
    "unbatched spend in another milestone's ledger": (
        lambda w: ledger(w.raw, w.costs, "m2-zz-other", [("llm-judge", 0.25, 0.25)], batch=False, milestone="M2"),
        gc.LEDGER),
    "a batch missing from costs.csv": (_lost_batch, gc.LEDGER),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_each_refusal_prints_one_fixed_line_and_leaves_nothing(world, capsys, name):
    mutate, text = REFUSALS[name]
    mutate(world)
    before = tree(world.repo)
    rc, out, err = run(capsys, "ign/new/deeper/cost.err")
    assert (rc, out, err) == (2, "", refused(text))  # one fixed line: no path, no planted value
    assert tree(world.repo) == before  # the err file and its two new folders removed


@pytest.mark.parametrize("what, value", [("llm", 400.0), ("cap", 300.0), ("mvp", 600.0), ("piece4", 100.0)])
def test_limits_other_than_the_approved_ones_refuse(world, capsys, monkeypatch, what, value):
    target = {"llm": (llm, "APPROVED_USD"), "mvp": (m3_budget, "MVP_CAP_USD"),
              "piece4": (m3_budget, "PIECE4_USD")}.get(what)
    if target:
        monkeypatch.setattr(*target, value)
    else:
        monkeypatch.setitem(budget.MILESTONE_CAPS, "M3", value)
    before = tree(world.repo)
    assert run(capsys) == (2, "", refused(gc.LIMITS))
    assert tree(world.repo) == before


def test_a_raw_root_that_is_not_a_folder_refuses(world, capsys):
    """A mistyped folder is not this checkout's results/raw/loops; that folder missing holds no ledger."""
    before = tree(world.repo)
    assert run(capsys, "ign/cost.err", "results/raw/nowhere") == (2, "", refused(gc.NOT_RAW_ROOT))
    assert tree(world.repo) == before
    world.raw.rename(world.repo / "results" / "raw" / "moved")
    before = tree(world.repo)
    assert run(capsys) == (2, "", refused(gc.NO_LEDGERS))
    assert tree(world.repo) == before


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_a_copy_of_the_four_gate_ledgers_refuses(world, capsys, tmp_path, where):
    """Defect 3: a folder holding the four gate runs' ledgers that is not this checkout's results/raw/loops (a copy or
    backup) refuses, so that another run's unbatched spend there (planted here) cannot go unseen."""
    ledger(world.raw, world.costs, "m2-zz-other", [("llm-judge", 0.25, 0.25)], batch=False, milestone="M2")
    copy = (world.repo / "results" / "raw" / "loops-copy") if where == "inside" else (tmp_path / "loops-copy")
    for run_id in gc.GATE_RUNS:
        shutil.copytree(world.raw / run_id, copy / run_id)
    before = tree(world.repo)
    raw = "results/raw/loops-copy" if where == "inside" else str(copy)
    assert run(capsys, "ign/cost.err", raw) == (2, "", refused(gc.NOT_RAW_ROOT))
    assert tree(world.repo) == before and not world.err.exists()


def test_a_header_that_is_not_the_cost_row_columns_refuses(git_repo, monkeypatch, capsys):
    """HEAD's costs.csv with a header one column short, the held rows appended by the ledgers' batches."""
    costs = git_repo / "results" / "costs.csv"
    costs.parent.mkdir(parents=True)
    costs.write_bytes((",".join(FIELDS[:-1]) + "\n").encode())
    _git(git_repo, "add", "-A")
    _git(git_repo, "commit", "-q", "-m", "base")
    raw = git_repo / "results" / "raw" / "loops"
    for run_id, calls in HELD.items():
        ledger(raw, costs, run_id, calls)
    monkeypatch.setattr(gc, "REPO", git_repo)
    monkeypatch.setattr(gc, "_own_code", lambda: None)
    monkeypatch.chdir(git_repo)
    before = tree(git_repo)
    assert run(capsys) == (2, "", refused(gc.HEADER))
    assert tree(git_repo) == before


def test_another_working_folder_refuses(world, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert run(capsys, str(world.err), str(world.raw)) == (2, "", refused(gc.NOT_HERE))
    assert not world.err.exists()


@pytest.mark.parametrize("err, text", [
    ("ign/cost.err", "an output path exists already or cannot be created; nothing ran"),
    ("notign/cost.err", "an output path is not in a gitignored folder that holds no tracked file; nothing ran"),
    ("results/costs.csv", "an output path is one of the command's input files; nothing ran"),
], ids=["exists", "not-gitignored", "is-costs-csv"])
def test_err_paths_the_rule_refuses(world, capsys, err, text):
    if err == "ign/cost.err":
        world.err.write_text("", encoding="utf-8")
    before = tree(world.repo)
    assert run(capsys, err) == (2, "", refused(text))
    assert tree(world.repo) == before


@pytest.mark.parametrize("argv", [[], ["--raw-root", "results/raw/loops"], ["--err", "ign/e"],
                                  ["--raw-root", "r", "--err", "e", "--extra", "zz-planted-arg"]])
def test_usage_errors_are_one_fixed_line(capsys, argv):
    with pytest.raises(SystemExit) as e:
        gc.main(argv)
    o = capsys.readouterr()
    assert (e.value.code, o.out) == (2, "")
    assert o.err == "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"


def test_the_script_run_from_its_checkout_refuses_a_usage_error_as_one_line():
    """As the operator runs it (``python analysis/g3_cost_check.py`` from the checkout's root), with a usage error, so
    that nothing is read: one fixed line, exit 2; the module's imports resolve."""
    p = subprocess.run([sys.executable, str(REPO / "analysis" / "g3_cost_check.py"), "--no-such-flag"], cwd=REPO,
                       capture_output=True, text=True, timeout=300)
    assert (p.returncode, p.stdout) == (2, "")
    assert p.stderr == "refused: the command line is not this script's form (no argument is echoed); nothing ran\n"


# an exception inside the computation -----------------------------------------------------------------------------
def _boom(exc):
    def f(*a, **k):
        raise exc(PLANTED_TEXT)
    return f


@pytest.mark.parametrize("target, exc, label", [
    ("spend_summary", ValueError, "the ledgers"),
    ("row_spend", RuntimeError, "the cost values"),
    ("parse_costs", ValueError, "reading results/costs.csv"),
])
def test_an_exception_leaves_its_type_and_stage_only(world, capsys, monkeypatch, target, exc, label):
    monkeypatch.setattr(m3_budget if target == "parse_costs" else budget, target, _boom(exc))
    rc, out, err = run(capsys)
    assert (rc, out, err) == (2, "", refused(gc.UNEXPECTED))
    assert world.err.read_text(encoding="utf-8") == f"{label}: {exc.__name__}\n"


def test_a_value_error_from_row_spend_is_the_cost_refusal(world, capsys, monkeypatch):
    """Amendment B: a field ``row_spend`` cannot read is the cost refusal, its text not written anywhere."""
    monkeypatch.setattr(budget, "row_spend", _boom(ValueError))
    before = tree(world.repo)
    assert run(capsys) == (2, "", refused(gc.COST))
    assert tree(world.repo) == before


# the source --------------------------------------------------------------------------------------------------------
def test_the_source_reads_no_outcome_and_prints_only_through_say():
    src = (REPO / "analysis" / "g3_cost_check.py").read_text(encoding="utf-8")
    for word in ("loops.jsonl", "proposals.jsonl", "loop_summary", "results/gates", "evaluate", "print(",
                 "project(", "m3_budget.main", ".main(", "take_lock", "take_paid_lock", "append_rows(", "write_text",
                 "write_bytes"):
        assert word not in src, word
    assert src.count("b1c._say(") == 1 and "sys.stdout" not in src
