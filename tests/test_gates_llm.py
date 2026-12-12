"""The LLM-calling gates (gates/occam.py, gates/judge.py, gates/paid.py, gates/prompts.py) and the evaluator's join of
the re-running and LLM gates' results, on synthetic loop records only (``gate_fakes.source_run``: two scripted F1 loops
on the public test key). Every request goes to a scripted ``urlopen`` (``loop_fakes.FakeAPI``); an autouse fixture
refuses any real one. No key is read (tests pass ``FAKE_KEY``), the repository's costs.csv is never opened for
writing, and no real loop record is read.

- the draft prompts: the redaction of shown scores, the B-token cut, the reply parsers, what each message carries;
- the paid path's refusals, each before any request and before the gate run's folder exists;
- Occam: the reproducer's blindness (no score, no history, no child code or summary line, a fresh two-message
  context per reproduction, no description at B = 0), the describer's input (the diff only), resumability without a
  second call for a stored response, decisions recomputed by hand, costs batched to the run's costs.csv, the key in
  no written file, and the refusal of the fake sandbox for LLM code; the reproducer's figures (item 13 of
  docs/prereg-open-items.md): a 285H spec's are its loop's own (90, 1.6, 1.8), and every N100 spec's reproducer prompt
  is byte for byte the one before the change (``fixtures/reproducer_prompts_d9a9fa3.json``);
- the judge: its message, the probability parser, an unparsable reply (no score, not accepted), the loops outside
  the luna F1 grid skipped;
- ``results.jsonl`` of every gate joins the evaluator's table on the harness's own record format.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gate_fakes import (FIXTURE_SCOPE, SAMPLE_SEED, CountingEvaluator, Crash, design_config, h285_spec, logistic,
                        source_run)
from gates import common, judge, occam, paid, prompts, replay
from gates import evaluate as ev
from harness import config, llm, records
from harness.evaluator import FakeSandboxEvaluator
from harness.starter import N_FOLDS
from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body

SCRIPTED = dict(FIXTURE_SCOPE)  # the fixture's loops (scripted, K = 8): the settings' default filter takes luna's
SAMPLED = dict(SCRIPTED, loop_sample_seed=SAMPLE_SEED)  # the fixture's two loops are the loop sample (gate_fakes)
FIX: dict = {}  # the module's kit: its design config and its one-edit subsample probability
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
MODEL = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
DESCRIPTION = "Use a weaker penalty: set the regression's inverse strength to a quarter."  # no summary text in it
REAL_COSTS = Path(__file__).resolve().parents[1] / "results" / "costs.csv"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried a real request")

    def digest() -> str | None:
        return hashlib.sha256(REAL_COSTS.read_bytes()).hexdigest() if REAL_COSTS.exists() else None

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    before = digest()
    yield
    assert digest() == before, "the repository's costs.csv changed"


@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    k = source_run(tmp_path_factory.mktemp("gllm"), loop_data)
    FIX.update(design=k.design, sub_p=k.sub_p)
    return k


@pytest.fixture
def roots(kit, tmp_path):
    """A per-test copy of the source run (its own raw root, so each test's ledgers and costs.csv agree)."""
    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    (tmp_path / "runs").mkdir()
    return replace(kit.roots, raw=tmp_path / "raw", local=tmp_path / "LOCAL", runs_dirs=(tmp_path / "runs",),
                   costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")


def role(msgs: list[dict]) -> str:
    system = msgs[0]["content"]
    for name, text in (("describer", prompts.DESCRIBER_SYSTEM), ("reproducer", prompts.REPRODUCER_SYSTEM),
                       ("judge", prompts.JUDGE_SYSTEM)):
        if system.startswith(text.split("\n")[0]):
            return name
    raise AssertionError(f"an unknown prompt: {system[:80]!r}")


def scripted(judge_reply: str = "PROBABILITY: 0.7\nThe change is small.") -> FakeAPI:
    """The scripted provider: a description, a reproduction (C = 0.25 when described, the starter's C = 1 refit as
    a 'better' guess when blind), or the judge's reply."""
    def act(req):
        msgs = json.loads(req.data)["messages"]
        r = role(msgs)
        if r == "describer":
            return ("body", chat_body(content=f"DESCRIPTION: {DESCRIPTION}"))
        if r == "reproducer":
            return ("body", chat_body(content=logistic(0.25 if "CHANGE TO MAKE" in msgs[1]["content"] else 0.5)))
        return ("body", chat_body(content=judge_reply))

    return FakeAPI(default=act)


@pytest.fixture
def api(monkeypatch):
    fake = scripted()
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    return fake


def sent(fake: FakeAPI) -> list[list[dict]]:
    return [r["payload"]["messages"] for r in fake.requests]


def approve(monkeypatch) -> None:
    monkeypatch.setattr(prompts, "APPROVED", True)
    monkeypatch.setattr(prompts, "APPROVED_ON", "test")


def fake_sandbox_ok(monkeypatch) -> None:
    """Test only: the scripted reproducer replies drive the fake sandbox (``common.sandbox_checks`` refuses the fake
    sandbox for LLM code, which a real provider's text would otherwise steer)."""
    monkeypatch.setattr(common, "sandbox_checks", lambda llm_code, roots, fake: {"evaluator": "fake-sandbox"})


def occam_settings(**kw) -> occam.OccamSettings:
    """The fixture's Occam settings: its two loops are the loop sample, and exactly one edit is in the subsample."""
    base = dict(describer=MODEL, reproducer=MODEL, subsample_probability=FIX["sub_p"], **SAMPLED)
    return occam.OccamSettings(**{**base, **kw})


def run_occam(roots, loop_data, out, *, evaluator=None, **kw):
    return occam.run(kw.pop("run_id", "oc1"), ["r1"], kw.pop("settings", None) or occam_settings(), roots=roots,
                     data=loop_data, evaluator=evaluator or FakeSandboxEvaluator("gate"), out_root=out,
                     allow_paid=kw.pop("allow_paid", True), git=kw.pop("git", CLEAN), sleep=lambda s: None,
                     design_configs=kw.pop("design_configs", [FIX["design"]]), **kw)


def written_files(*folders: Path) -> list[Path]:
    return [p for f in folders if f.exists() for p in f.rglob("*") if p.is_file()]


# the draft prompts ------------------------------------------------------------------------------------------------
def test_the_prompts_are_approved_and_versioned():
    """The researcher approved the texts on 2026-10-13, as one prompt version: the texts are still that version."""
    assert prompts.APPROVED is True and prompts.APPROVED_ON == "2026-10-13"
    assert prompts.PROMPT_VERSION == prompts.APPROVED_VERSION
    assert len(prompts.PROMPT_VERSION) == 64 and len(prompts.WORDING_QUESTIONS) == len(prompts.WORDING_ANSWERS) == 7
    texts = dict(prompts.TEXTS, JUDGE_SYSTEM=prompts.JUDGE_SYSTEM + " ")
    again = hashlib.sha256("\n\x00".join(f"{k}\n{v}" for k, v in sorted(prompts.TEXTS.items())).encode()).hexdigest()
    other = hashlib.sha256("\n\x00".join(f"{k}\n{v}" for k, v in sorted(texts.items())).encode()).hexdigest()
    assert again == prompts.PROMPT_VERSION != other  # any change to a text changes the version


def test_redaction_cut_and_parsers():
    text, n = prompts.redact("x = 0.1073  # 10.10735 and 0.10730 and (0.1073)", ["0.1073"])
    assert n == 2 and text == f"x = {prompts.REDACTED_SCORE}  # 10.10735 and 0.10730 and ({prompts.REDACTED_SCORE})"
    assert prompts.cut_to_tokens("one two three four", 2, 4) == ("one two", True)  # 8 bytes: "one two" is 7
    assert prompts.cut_to_tokens("one two", 2, 4) == ("one two", False)
    assert prompts.cut_to_tokens("anything", 0, 4) == ("", True)
    assert prompts.parse_description("Sure.\nDESCRIPTION: use C = 0.25\n") == "use C = 0.25"
    assert prompts.parse_description("no label here") == "no label here"
    assert prompts.parse_probability("PROBABILITY: 0.35\nreasons") == 0.35
    assert prompts.parse_probability("probability: **70%**") == pytest.approx(0.7)
    assert prompts.parse_probability("PROBABILITY: 1.5") is None and prompts.parse_probability("I think so") is None


def test_each_message_carries_only_its_inputs(kit):
    e = next(x for x in common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
             if x.parent_a > 0)
    d = prompts.describer_messages(e.diff_text(), 32)
    assert [m["role"] for m in d] == ["system", "user"] and e.diff_text().rstrip("\n") in d[1]["content"]
    assert e.parent.proposal_code().rstrip("\n") not in d[1]["content"]  # the diff, not the whole parent
    sys_text = prompts.reproducer_system(e.spec, 5, 2, "TRAINING DATA (summary)")
    blind = prompts.reproducer_messages(sys_text, e.parent.proposal_code(), None)
    described = prompts.reproducer_messages(sys_text, e.parent.proposal_code(), "make C smaller")
    assert "CHANGE TO MAKE" not in blind[1]["content"] and "make C smaller" in described[1]["content"]
    for m in (blind, described):
        assert e.parent.proposal_code().rstrip("\n") in m[1]["content"]
        assert e.child.proposal_code().rstrip("\n") not in m[1]["content"]
        assert "validation" not in m[0]["content"].lower() and "score" not in m[1]["content"].lower()
    j = prompts.judge_messages(200, "TRAINING DATA (summary)", "PARENT", "DIFF", "the summary")
    assert "lowered the log-loss by" not in j[1]["content"]  # the gain only with show_validation_gain
    assert "lowered the log-loss by 0.001234" in prompts.judge_messages(200, "S", "P", "D", "s", 0.001234)[1]["content"]


# the paid path's refusals ----------------------------------------------------------------------------------------------
def test_every_paid_refusal_comes_before_any_request_or_run_folder(kit, roots, loop_data, tmp_path, monkeypatch, api):
    out = tmp_path / "gates"

    def refused(match, **kw):
        with pytest.raises(SystemExit, match=match):
            run_occam(roots, loop_data, out, **kw)
        assert api.requests == [] and not (out / kw.get("run_id", "oc1")).exists()

    fake_sandbox_ok(monkeypatch)
    refused("--paid", allow_paid=False)
    monkeypatch.setattr(prompts, "APPROVED", False)
    refused("drafts")  # prompts.APPROVED is False
    approve(monkeypatch)
    monkeypatch.setattr(prompts, "PROMPT_VERSION", "0" * 64)
    refused("changed since the researcher approved")  # a text changed after the approval
    monkeypatch.setattr(prompts, "PROMPT_VERSION", prompts.APPROVED_VERSION)
    refused("no model is chosen for occam-reproducer", settings=occam_settings(reproducer=None))
    refused("clean tree", git={**CLEAN, "git_dirty_tracked": True, "dirty_reasons": ["gates/occam.py"]})
    refused("clean tree", git={**CLEAN, "git_untracked_code": True})
    unpinned = paid.ModelSetting(provider="deepinfra", model="no-such/model", max_tokens=4000)
    refused("occam-describer", settings=occam_settings(describer=unpinned))
    refused("loop run", run_id="r1")  # the ledger would land in a loop run's folder
    held = paid.budget.take_paid_lock(roots.raw, run_id="someone-else")
    try:
        refused("paid")
    finally:
        paid.budget.release_paid_lock(held)
    refused("would pass", max_usd=1e-6)  # the planning guard: the session's worst case exceeds the room
    monkeypatch.delenv("DEEPINFRA_API_KEY")
    refused("DEEPINFRA_API_KEY")


def test_the_fake_sandbox_never_runs_reproducer_code(kit, roots, loop_data, tmp_path, monkeypatch, api):
    approve(monkeypatch)
    with pytest.raises(SystemExit, match="fake sandbox"):
        run_occam(roots, loop_data, tmp_path / "gates")
    assert api.requests == []


# Occam ----------------------------------------------------------------------------------------------------------------
def test_occam_reproducer_is_blind_and_the_run_resumes_without_paying_twice(kit, roots, loop_data, tmp_path,
                                                                            monkeypatch, api):
    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    out = tmp_path / "gates"
    s = occam_settings()
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    sampled = sorted(sp.loop_id for sp in kit.specs)  # the loop sample under SAMPLE_SEED: both loops (gate_fakes)
    main, sub = occam.select(edits, sampled, s)
    units = occam.plan(main, sub, s, machine="n100")
    assert [e.key for e in main] == [e.key for e in edits] and len(sub) == 1 and {u.B for u in units} == {0, 16, 32, 64}
    assert occam.select(edits, sampled, occam_settings(subsample_probability=1.0))[1] == {e.key for e in main}
    assert occam.select(edits, sampled[:1], s)[0] == [e for e in edits if e.loop_id == sampled[0]]  # loop by loop
    n_desc = sum(u.kind == "describe" for u in units)
    n_rep = sum(u.kind == "reproduce" for u in units)
    assert n_rep == s.k * (2 * len(main) + 2 * len(sub)) and n_desc == len(main) + 2 * len(sub)

    crashing = CountingEvaluator(FakeSandboxEvaluator("gate"), crash_after=2)
    with pytest.raises(Crash):
        run_occam(roots, loop_data, out, evaluator=crashing)
    first = len(api.requests)
    assert first == n_desc + 3  # every description, then the reproductions up to the crash (one call in flight)
    res = run_occam(roots, loop_data, out, evaluator=CountingEvaluator(FakeSandboxEvaluator("gate")))
    assert res["exit_reason"] == "completed"
    assert len(api.requests) == n_desc + n_rep  # the crashed unit's stored response was reused, not paid again
    assert set(common.read_units(out / "oc1")) == {u.id for u in units}
    assert len(records.read_jsonl(out / "oc1" / "units.jsonl")) == len(units)  # no finished unit ran again
    again = CountingEvaluator(FakeSandboxEvaluator("gate"))
    assert run_occam(roots, loop_data, out, evaluator=again)["session_units"] == 0 and again.begun == []
    assert len(api.requests) == n_desc + n_rep and len(records.read_jsonl(out / "oc1" / "units.jsonl")) == len(units)

    # what each LLM saw
    by_key = {e.key: e for e in edits}
    every_summary = {r["summary"] for spec in kit.specs for r in kit.records(spec) if r.get("summary")}
    shown = set().union(*(e.feedback_strings for e in edits))
    for msgs in sent(api):
        r = role(msgs)
        assert [m["role"] for m in msgs] == ["system", "user"]  # a fresh context: no earlier turn
        text = "\n".join(m["content"] for m in msgs)
        assert not any(sc in text for sc in shown)  # no validation score the loop showed
        assert not any(sm in text for sm in every_summary)  # no summary line: not the child's, no history
        if r == "reproducer":
            assert "CURRENT MODEL" in msgs[1]["content"]
            assert "colsample_bytree" not in text  # no other attempt of the loop (its code)
    describer = [m for m in sent(api) if role(m) == "describer"]
    diffs = [occam._texts(e, s)["diff"].rstrip("\n") for e in main]
    assert len(describer) == n_desc and all(any(d in m[1]["content"] for d in diffs) for m in describer)  # the diff
    assert not any(e.child.proposal_code().rstrip("\n") in m[1]["content"] for e in main for m in describer)
    for e in main:
        child_only = set(e.child.proposal_code().splitlines()) - set(e.parent.proposal_code().splitlines())
        assert child_only
        repro = [m for m in sent(api) if role(m) == "reproducer" and e.parent.proposal_code().rstrip("\n")
                 in m[1]["content"]]
        assert repro and all(not any(line in m[1]["content"] for line in child_only if line.strip()) for m in repro)
    blind = [m for m in sent(api) if role(m) == "reproducer" and "CHANGE TO MAKE" not in m[1]["content"]]
    assert len(blind) == s.k * len(main)  # B = 0: no description at all
    described = [m for m in sent(api) if role(m) == "reproducer" and "CHANGE TO MAKE" in m[1]["content"]]
    cut = prompts.cut_to_tokens(DESCRIPTION, 16, 4)[0]
    assert all(DESCRIPTION in m[1]["content"] or cut in m[1]["content"] for m in described)
    assert any(m[1]["content"].rstrip().endswith("Follow the reply format.") for m in described)

    # decisions, recomputed by hand from the stored arrays
    info = occam.decide("oc1", data=loop_data, out_root=out)
    assert info["pending"] == 0 and info["decided"] == 2 * len(main) + 2 * len(sub)
    done = common.read_units(out / "oc1")
    for u in units:
        rec = done[u.id]
        if u.kind == "describe":  # the description cut to B tokens (4 bytes each), as the reproducers got it
            assert rec["description"] == prompts.cut_to_tokens(DESCRIPTION, u.B, 4)[0]
            assert len(rec["description"].encode("utf-8")) <= 4 * u.B
        else:  # the subsample's reproductions on the full stream (T for the projection), the others on validation
            assert rec["stage"] == ("full" if u.edit.key in sub else "validation")
            assert 0 <= rec["predict_fraction"] < 1  # the predict container's share of its limit (the headroom rule)
            assert ("t_ll" in records.read_arrays(out / "oc1" / rec["arrays"])) is (u.edit.key in sub)
    assert cut != DESCRIPTION and any(cut in m[1]["content"] and DESCRIPTION not in m[1]["content"] for m in described)
    decs = records.read_jsonl(out / "oc1" / "decisions.jsonl")
    rows = {(r["gate"], r["a"], r["loop_id"]): r for r in records.read_jsonl(out / "oc1" / "results.jsonl")}
    for d in decs:
        e = by_key[(d["source_run"], d["loop_id"], d["a"])]
        n = d["n_val"]
        parent = e.arrays("parent")["v_ll"][:n]
        dv = [float(parent.mean() - records.read_arrays(out / "oc1" / done[u]["arrays"])["v_ll"][:n].mean())
              for u in d["units"] if u.startswith("r/")]
        assert d["dV"] == pytest.approx(dv, abs=1e-12) and len(dv) == s.k
        assert d["score"] == pytest.approx(common.lcb_replicates_t(dv, s.alpha))
        assert d["accept"] is (d["score"] > 0)
        assert d["gate"] == ("fresh_agent_recovery" if d["B"] == 0 else f"occam_B{d['B']}")
        assert d["exploratory"] is (d["B"] in (16, 64))
        row = rows[(d["gate"], d["a"], d["loop_id"])]
        assert row["score"] == pytest.approx(d["score"]) and row["accept"] is d["accept"]
        assert row["extra_llm_calls"] == s.k + (d["B"] > 0) and row["extra_fits"] == s.k
        assert row["extra_usd"] == pytest.approx(sum(done[u]["llm_cost_usd"] for u in d["units"])) and row["extra_usd"] > 0
    # every reproduction ran at the child's logged fit seed (one seed per draw under the default per_draw policy)
    assert {u["seed"] for u in done.values() if u["kind"] == "reproduce"} == {e.child.fit_seed for e in main}
    assert all(u["seeds_equal"] for u in done.values() if u["kind"] == "reproduce")

    # costs: batched to this run's costs.csv, the same total as the ledger; the key in no written file
    csv_rows = llm.csv_rows(roots.costs_csv)
    assert csv_rows and {r["experiment"] for r in csv_rows} == {"gate-occam"}
    ledger = records.read_jsonl(roots.raw / "oc1" / "ledger.jsonl")
    billed = sum(float(r.get("cost_usd") or 0.0) for r in ledger if r.get("type") in ("call", "call_unknown"))
    assert sum(float(r["cost_usd_list"]) for r in csv_rows) == pytest.approx(billed, rel=1e-6)
    for p in written_files(out, roots.raw / "oc1", roots.costs_csv.parent):
        assert FAKE_KEY.encode() not in p.read_bytes(), p


def test_occam_runs_on_the_loop_sample_loop_by_loop(kit, roots, loop_data, tmp_path, monkeypatch, api):
    """The shared loop sample is drawn from the design grid before any loop runs (the researcher's decision of
    2026-10-15): a sampled loop's edits run as soon as that loop is done, a sampled loop not done is left out and
    reported, and the sample is in the run's params, so a session on another sample is refused and decide reads the
    run's own. No design config, or one that does not list the source loops, is refused before any request or run
    folder."""
    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    out = tmp_path / "gates"
    for design, match in (([], "--design-config"),
                          ([design_config(tmp_path / "other.json", instances=["other-instance"])],
                           "not loops of the design configs")):
        with pytest.raises(SystemExit, match=match):
            run_occam(roots, loop_data, out, design_configs=design)
    assert api.requests == [] and not out.exists()
    info = sorted((roots.raw / "r1" / "loops").glob("*/loop.json"))[0]
    open_id = config.LoopSpec.from_json(records.read_json(info.parent / "spec.json")).loop_id
    saved = info.read_bytes()
    info.write_text(json.dumps({**records.read_json(info), "done": False}), encoding="utf-8")
    res = run_occam(roots, loop_data, out)
    assert res["exit_reason"] == "completed" and res["loop_sample"]["not_done"] == [open_id]
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",), only_done_loops=False)
    first = {u["edit"] for u in common.read_units(out / "oc1").values()}
    assert first == {e.edit_id for e in edits if e.loop_id != open_id}  # the done loop's edits, every one
    info.write_bytes(saved)  # the loop is done: its edits join the next session
    res = run_occam(roots, loop_data, out)
    assert res["loop_sample"]["not_done"] == [] and res["session_units"] > 0
    assert {u["edit"] for u in common.read_units(out / "oc1").values()} == {e.edit_id for e in edits}
    meta = records.read_json(out / "oc1" / "meta.json")
    assert meta["params"]["loop_sample"]["loops"] == sorted(sp.loop_id for sp in kit.specs)
    assert meta["params"]["loop_sample"]["seed"] == SAMPLE_SEED and meta["params"]["prompt_version"] == \
        prompts.PROMPT_VERSION
    with pytest.raises(SystemExit, match="other settings"):  # another design grid gives another sample
        run_occam(roots, loop_data, out, design_configs=[design_config(tmp_path / "wider.json",
                                                                       instances=[kit.spec.instance_id, "other-inst"])])
    info_d = occam.decide("oc1", data=loop_data, out_root=out)
    assert info_d["pending"] == 0 and info_d["loop_sample"] == {"sampled": 2, "done": 2, "not_done": [],
                                                                 "not_started": []}


def test_occam_reproductions_run_under_the_running_machines_limits(kit, roots, loop_data, tmp_path, monkeypatch, api):
    """Freeze-list row 90 for the reproductions: on another machine than the source loop's (here the 285H, a stand-in
    host, reproducing the fixture's N100 loops), a reproduction runs under the source's limits in N100 seconds times
    the running machine's factor. Its unit id holds those limits, its record both machines, and the run's params the
    machine, from which decide rebuilds the ids; a session on another machine is refused. The running machine's factor
    is the h285 profile's, the grid's 0.292 since the M2 configs' PR (decisions 2026-10-17, item 1), so its limits are
    87.6 s fit and 8.8 s + 78.8 s per 10^6 rows (floor 17.5 s)."""
    from harness import machines
    from loop_fakes import stand_in_host

    assert machines.PROFILES["h285"].time_factor == 0.292

    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    jobs = []

    class Seeing(CountingEvaluator):
        def begin(self, job, slot):
            jobs.append((dict(job.limits), dict(job.predict_time), job.cv_seconds))
            return super().begin(job, slot)

    out = tmp_path / "gates"
    res = run_occam(replace(roots, host=stand_in_host("h285")), loop_data, out,
                    evaluator=Seeing(FakeSandboxEvaluator("gate")))
    assert res["exit_reason"] == "completed"
    lim = common.unit_limits(kit.spec, "h285")
    rep = [u for u in common.read_units(out / "oc1").values() if u["kind"] == "reproduce"]
    assert rep and all(u["unit"].endswith(f"/L{lim.id[:16]}") for u in rep)
    assert all((u["source_machine"], u["machine"], u["machine_time_factor"], u["rescaled"]) ==
               ("n100", "h285", 0.292, True) and u["limits_used"]["limits"]["train_seconds"] == 87.6 for u in rep)
    assert len(jobs) == len(rep) and all(
        lim_["train_seconds"] == 87.6 and pt == {"overhead_s": 8.8, "per_million_rows_s": 78.8, "floor_s": 17.5}
        for lim_, pt, cv in jobs)
    meta = records.read_json(out / "oc1" / "meta.json")
    assert meta["params"]["machine"] == {"profile": "h285", "time_factor": 0.292}
    assert meta["sessions"][0]["source_machines"] == {"n100": res["sampled_edits"]}
    info = occam.decide("oc1", data=loop_data, out_root=out)
    assert info["pending"] == 0 and info["decided"] == len(rep) // 3  # k = 3 reproductions per decision
    with pytest.raises(SystemExit, match="other settings"):
        run_occam(roots, loop_data, out)  # the N100: another machine, so another run id


def test_the_reproducer_follows_the_loops_predict_headroom_rule(kit):
    """The researcher's decision of 2026-10-13: when the source loop ran under the predict headroom rule, the
    reproducer's prompt carries the loop's own headroom line after the speed line (as the loop's prompt does), and a
    reproduction whose predict container used more than the rule's share of its limit counts as failed."""
    from harness import prompt as loop_prompt

    e = common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))[0]
    plain = prompts.reproducer_system(e.spec, 5, 2, "TRAINING DATA (summary)")
    ruled = prompts.reproducer_system(replace(e.spec, accept_predict_headroom=0.8), 5, 2, "TRAINING DATA (summary)")
    line = loop_prompt.headroom_line(0.8)
    assert line and line not in plain and line in ruled
    assert ruled == plain.replace(loop_prompt.SPEED_LINE, loop_prompt.SPEED_LINE + "\n" + line)
    ok = common.EvalOut("ok", predict_fraction=0.81)
    assert occam.headroom_failure(ok, e.spec) == {}  # the loop ran without the rule
    ruled_spec = replace(e.spec, accept_predict_headroom=0.8)
    over = occam.headroom_failure(ok, ruled_spec)
    assert over["status"] == "failed" and over["failure_kind"] == "predict_headroom"
    assert occam.headroom_failure(common.EvalOut("ok", predict_fraction=0.8), ruled_spec) == {}  # at most the share
    assert occam.headroom_failure(common.EvalOut("ok", predict_fraction=None), ruled_spec) == {}
    assert occam.headroom_failure(common.EvalOut("failed", predict_fraction=0.95), ruled_spec) == {}  # failed already


def test_the_reproducers_figures_on_a_285h_spec_are_its_loops(kit):
    """Item 13 of docs/prereg-open-items.md (decided 2026-10-15): on a 285H spec (factor 0.303) the reproducer's
    ENVIRONMENT figures are the ones the loop's own prompt stated (fit 90 s, a predict budget of 1.6 s and a speed line
    of 1.8 s per 20,000 rows; before the change: 90.9, 1 and the N100's 6). The text is the N100 spec's reproducer text
    of the same loop with exactly those three figures replaced, and the headroom line still follows the speed line."""
    from harness import prompt as loop_prompt

    e = common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))[0]
    for share in (None, 0.8):
        n100 = replace(e.spec, accept_predict_headroom=share)
        h = h285_spec(n100)
        fig = loop_prompt.prompt_figures(h.limits["train_seconds"], h.predict_time, h.machine_time_factor)
        assert fig == {"train": "90", "pred_budget": "1.6", "speed": "1.8"}
        text = prompts.reproducer_system(h, 5, 2, "TRAINING DATA (summary)")
        base = prompts.reproducer_system(n100, 5, 2, "TRAINING DATA (summary)")
        assert "fit has 300 seconds in total" in base and "about 5 seconds per" in base
        assert text == base.replace("fit has 300 seconds", "fit has 90 seconds").replace(
            "about 5 seconds per\n  20,000 rows", "about 1.6 seconds per\n  20,000 rows").replace(
            loop_prompt.SPEED_LINE, loop_prompt.SCALED_SPEED_LINE.format(speed="1.8"))
        assert loop_prompt.SPEED_LINE not in text and "90.9" not in text
        assert (loop_prompt.headroom_line(0.8) in text) == (share is not None)
    with pytest.raises(ValueError, match="pin it first"):  # as the loop's own prompt: a scaled spec pins fit's limit
        prompts.reproducer_system(replace(h285_spec(e.spec), limits={}), 5, 2, "TRAINING DATA (summary)")


REPRO_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "reproducer_prompts_d9a9fa3.json"
CONFIGS = Path(__file__).resolve().parents[1] / "harness" / "configs"


def _pinned(path: Path) -> list:
    """A committed config's loops, pinned by the runner with stand-in card data (as tests/test_h285_support.py)."""
    from types import SimpleNamespace

    from harness import runner

    cfg = config.load_config(path)
    if cfg.has_real_data():  # M3's Bottomless-real configs: the runner pins real loops on real data only
        from test_m3_configs import real_stand_in

        return runner.pin_specs(list(cfg.loops), real_stand_in())[0]
    data = SimpleNamespace(key=b"stand-in", instance=lambda iid: SimpleNamespace(card_hash=lambda: "c" * 64),
                           delta_headroom=lambda iid, card_hash: 0.001)
    return runner.pin_specs(list(cfg.loops), data)[0]


def _figure_block(text: str) -> str:
    """The ENVIRONMENT lines that carry the figures: fit's seconds, the predict budget, the speed line and (under the
    rule) the headroom line; the same template text in the loop's prompt and the reproducer's."""
    start = text.index("- fit has ")
    return text[start:text.index("\n- A proposal that exceeds", start)]


def test_every_n100_reproducer_prompt_is_byte_identical():
    """Item 13 changes nothing for the N100: every loop of every committed N100 config renders the reproducer's system
    message the fixture made before the change holds (sha256, two stand-in data summaries), and one in full."""
    fx = json.loads(REPRO_FIXTURE.read_text(encoding="utf-8"))
    n = 0
    for name, want in fx["configs"].items():
        path = CONFIGS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want["config_sha256"], name
        for s in _pinned(path):
            assert s.machine_time_factor is None
            got = " ".join(hashlib.sha256(prompts.reproducer_system(s, p, k, t).encode("utf-8")).hexdigest()[:16]
                           for p, k, t in fx["summaries"])
            assert got == want["loops"][s.loop_id], (name, s.loop_id)
            n += 1
    assert n == sum(len(c["loops"]) for c in fx["configs"].values()) == 232
    ex = fx["example"]
    s = next(x for x in _pinned(CONFIGS / ex["config"]) if x.loop_id == ex["loop_id"])
    text = prompts.reproducer_system(s, ex["p"], ex["k"], fx["summaries"][0][2])
    assert text.encode("utf-8") == ex["system"].encode("utf-8")
    assert prompts.PROMPT_VERSION == prompts.APPROVED_VERSION  # the approved texts are untouched


def test_every_committed_configs_reproducer_states_its_loops_figures(monkeypatch):
    """For every loop of every committed config (the N100's and the 285H's), the reproducer's figure lines are the
    loop's own system message's, byte for byte; the 285H trial (h285-trial-luna.json, under the predict headroom rule)
    states 90, 1.6 and 1.8 at G1's factor 0.303, at which its loops ran (their specs record it): the h285 profile holds
    the grid's 0.292 since the M2 configs' PR (decisions 2026-10-17, item 1), so the trial config is pinned here under
    the profile as it stood when the trial ran."""
    from harness import machines
    from harness import prompt as loop_prompt

    summary = "TRAINING DATA (a fixed stand-in)"
    scaled = 0
    from test_m3_configs import NOT_RUN_CONFIGS
    from test_m4_sonnet_configs import M4_SONNET_NOT_RUN

    for path in sorted(p for p in CONFIGS.glob("*.json") if p.name not in (*NOT_RUN_CONFIGS, *M4_SONNET_NOT_RUN)):
        for s in _pinned(path):
            loop_text = loop_prompt.render_system(loop_prompt.settings_from_spec(s), 6, 3, summary)
            repro = prompts.reproducer_system(s, 6, 3, summary)
            assert _figure_block(repro) == _figure_block(loop_text), (path.name, s.loop_id)
            scaled += s.machine_time_factor is not None
    assert scaled > 0
    monkeypatch.setitem(machines.PROFILES, "h285", replace(machines.PROFILES["h285"], time_factor=machines.G1_FACTOR))
    luna = _pinned(CONFIGS / "h285-trial-luna.json")
    assert {(s.machine, s.machine_time_factor, s.accept_predict_headroom) for s in luna} == {("h285", 0.303, 0.8)}
    for s in luna:
        block = _figure_block(prompts.reproducer_system(s, 6, 3, summary))
        assert block.startswith("- fit has 90 seconds in total. predict_proba must be fast: about 1.6 seconds per\n")
        assert loop_prompt.SCALED_SPEED_LINE.format(speed="1.8") in block and loop_prompt.headroom_line(0.8) in block


def test_occam_selection_and_settings_are_named():
    s = occam.OccamSettings()
    assert (s.main_B, s.sub_B, s.k, s.subsample_probability, s.lcb_form, s.alpha, s.threshold, s.on_failure,
            s.repro_seed, s.describer, s.reproducer) == ((0, 32), (16, 64), 3, 0.0826, "replicates_t", 0.05, 0.0,
                                                         "zero", "child", paid.LUNA, paid.LUNA)
    assert (s.loop_sample_seed, s.subsample_seed) == (common.LOOP_SAMPLE_SEED, "bottomless-occam-subsample-v1")
    assert (paid.LUNA.provider, paid.LUNA.model, paid.LUNA.tier, paid.LUNA.reasoning_effort, paid.LUNA.max_tokens) ==         ("openai", "gpt-6-luna", "flex", "medium", 16000)  # the pilot's luna settings (the researcher, 2026-10-13)
    for bad in (dict(k=1), dict(main_B=(0, 16), sub_B=(16,)), dict(repro_seed="fresh"), dict(score_strings="x"),
                dict(subsample_probability=1.5)):
        with pytest.raises(ValueError):
            occam.OccamSettings(**bad)
    assert occam.result_gate(0) == "fresh_agent_recovery" and occam.result_gate(32) == "occam_B32"
    assert len(occam.NOT_FROZEN) >= 8


def test_occam_decision_rules():
    s = occam.OccamSettings(k=3)
    parent = np.array([0.6, 0.6, 0.6, 0.6, 9.0])
    repro = [np.array([0.5, 0.5, 0.5, 0.5, 0.0]), None, np.array([0.55, 0.55, 0.55, 0.55, 0.0])]
    d = occam.occam_decision(repro, parent, 4, s)
    assert d["dV"] == pytest.approx([0.1, 0.0, 0.05]) and d["failed_pairs"] == 1  # a failed reproduction recovers 0
    assert d["score"] == pytest.approx(common.lcb_replicates_t([0.1, 0.0, 0.05], 0.05))
    assert d["projection_j"] == 0  # the reproduction with the lowest V on the loop's rows
    assert occam.occam_decision([None] * 3, parent, 4, s)["projection_j"] is None


def test_the_reproduction_seed_setting(kit):
    e = common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))[0]
    e = replace(e, child=replace(e.child, fit_seed=11), parent=replace(e.parent, fit_seed=22))
    assert occam.repro_seed(e, occam.OccamSettings()) == 11  # the child's logged fit seed (default)
    assert occam.repro_seed(e, occam.OccamSettings(repro_seed="parent")) == 22


def test_shown_scores_are_redacted_from_every_gate_prompt(kit, roots, loop_data, tmp_path, monkeypatch):
    """A score the loop showed never reaches a gate LLM, wherever it sits: in the parent's code, the diff, the
    describer's description or the judge's inputs. Stand-in: the loop 'showed' 5000, which every scripted train.py
    carries as max_iter=5000, and the describer repeats it in its description."""
    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    shown = common.shown_scores
    monkeypatch.setattr(common, "shown_scores", lambda recs, digits: ("5000",) + shown(recs, digits))

    def act(req):
        r = role(json.loads(req.data)["messages"])
        if r == "describer":
            return ("body", chat_body(content="DESCRIPTION: lower C and keep max_iter=5000"))
        return ("body", chat_body(content=logistic(0.25) if r == "reproducer" else "PROBABILITY: 0.6"))

    fake = FakeAPI(default=act)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out = tmp_path / "gates"
    assert run_occam(roots, loop_data, out)["exit_reason"] == "completed"
    assert judge.run("j1", ["r1"], judge.JudgeSettings(model=MODEL, **SCRIPTED), roots=roots, data=loop_data,
                     out_root=out, allow_paid=True, git=CLEAN, sleep=lambda x: None)["exit_reason"] == "completed"
    assert {role(m) for m in sent(fake)} == {"describer", "reproducer", "judge"}
    for msgs in sent(fake):
        assert not any("max_iter=5000" in m["content"] for m in msgs)  # redacted wherever it was
        assert prompts.REDACTED_SCORE in msgs[1]["content"]  # and it was there to redact
    described = [m for m in sent(fake) if role(m) == "reproducer" and "CHANGE TO MAKE" in m[1]["content"]]
    assert described and all("keep max_iter=[number removed]" in m[1]["content"] for m in described)
    assert all(u["redactions"] > 0 for u in common.read_units(out / "oc1").values())


def test_a_call_cut_off_in_flight_is_reconciled_and_its_try_never_reused(kit, roots, loop_data, tmp_path, monkeypatch):
    """A hard kill during an HTTP call leaves request.json and nothing else (design §8.3). The next session records
    that try at its worst case when it starts, even if it runs no unit (design §7.3 start-up reconciliation); it
    refuses to send a prompt other than the stored one (the code changed), and otherwise sends the next try index,
    so every try has its own ledger record."""
    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    act, n = scripted().default, []

    def killed(req):
        n.append(1)
        if len(n) == 2:
            raise Crash("killed during the HTTP call")
        return act(req)

    monkeypatch.setattr(llm.urllib.request, "urlopen", FakeAPI(default=killed))
    out = tmp_path / "gates"
    with pytest.raises(Crash):
        run_occam(roots, loop_data, out)
    cut = [p.parent for p in (out / "oc1" / "calls").rglob("request.json") if not any(p.parent.glob("response-*"))]
    assert len(cut) == 1
    ad = cut[0]
    assert records.read_json(ad / "request.json")["try"] == 0
    lid, a = f"gate-occam/{ad.parent.parent.name}/{ad.parent.name}", int(ad.name[1:])

    def tries() -> list:
        return sorted((r["try"], r["type"]) for r in records.read_jsonl(roots.raw / "oc1" / "ledger.jsonl")
                      if r.get("loop_id") == lid and r.get("a") == a and str(r.get("type")).startswith("call"))

    assert tries() == []  # nothing recorded the cut call
    api = scripted()
    monkeypatch.setattr(llm.urllib.request, "urlopen", api)
    assert run_occam(roots, loop_data, out, max_edits=0)["session_units"] == 0
    assert api.requests == [] and tries() == [(0, "call_unknown")]  # at start-up, with no unit run
    original = prompts.DESCRIBER_SYSTEM
    monkeypatch.setattr(prompts, "DESCRIBER_SYSTEM", original.replace("very few words", "a few words"))
    with pytest.raises(SystemExit, match="differs from the stored request"):
        run_occam(roots, loop_data, out)
    assert api.requests == [] and tries() == [(0, "call_unknown")]
    monkeypatch.setattr(prompts, "DESCRIBER_SYSTEM", original)
    assert run_occam(roots, loop_data, out)["exit_reason"] == "completed"
    assert tries() == [(0, "call_unknown"), (1, "call")]
    assert sorted(p.name for p in ad.glob("response-*.json")) == ["response-1.json"]


def test_a_call_the_hard_guard_refuses_leaves_nothing_owed(kit, roots, tmp_path, monkeypatch, api):
    """The hard per-call guard runs before request.json is written (design §7.3): a refused call sends nothing,
    persists nothing and has no ledger record; the unit stays pending (``GateStopped``)."""
    approve(monkeypatch)
    ps = paid.PaidSession("hg1", roots, "occam", {"occam-describer": MODEL}, max_usd=1e-9, allow_paid=True, git=CLEAN,
                          tmp=tmp_path / "tmp")
    ps.start({"occam-describer": 0})  # nothing planned, so the planning guard passes
    e = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))[0]
    ad = tmp_path / "calls" / "a7"
    try:
        with pytest.raises(common.GateStopped, match="budget"):
            ps.call("occam-describer", occam.call_spec(e, "occam-describer", ps.specs["occam-describer"]), 7, ad,
                    prompts.describer_messages(e.diff_text(), 32))
    finally:
        ps.close()
    assert api.requests == [] and not (ad / "request.json").exists()
    assert not [r for r in records.read_jsonl(roots.raw / "hg1" / "ledger.jsonl") if str(r["type"]).startswith("call")]


def test_a_call_folder_start_up_missed_is_reconciled_before_its_call(kit, roots, tmp_path, monkeypatch, api):
    """The backstop: a unit's call reconciles its own folder before anything is sent (design §7.3), so a folder the
    session's start-up list missed is still costed. Two hard kills leave such folders: one during the HTTP call
    (request.json, no response) and one between the stored response and its ledger record. The next session, started
    with neither folder, records the cut try at its worst case before sending the next try, and records the stored
    response before reusing it. Without the backstop the cut try is never costed and the reuse costs nothing."""
    approve(monkeypatch)
    e = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))[0]
    msgs = prompts.describer_messages(e.diff_text(), 32)
    cut, lost = tmp_path / "calls" / "a1", tmp_path / "calls" / "a2"

    def session():
        ps = paid.PaidSession("bk1", roots, "occam", {"occam-describer": MODEL}, allow_paid=True, git=CLEAN,
                              tmp=tmp_path / "tmp")
        ps.start({"occam-describer": 2})  # no attempts: start-up reconciliation sees neither folder
        return ps, occam.call_spec(e, "occam-describer", ps.specs["occam-describer"])

    def killed(when: str, a: int, ad: Path) -> None:
        ps, cs = session()
        try:
            with pytest.raises(Crash, match=when):
                ps.call("occam-describer", cs, a, ad, msgs)
        finally:
            ps.close()

    def tries(a: int) -> list:
        return sorted((r["try"], r["type"], r["source"]) for r in records.read_jsonl(roots.raw / "bk1" / "ledger.jsonl")
                      if r.get("a") == a and str(r.get("type")).startswith("call"))

    with monkeypatch.context() as m:
        m.setattr(llm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(Crash("in the HTTP call")))
        killed("in the HTTP call", 1, cut)
    with monkeypatch.context() as m:
        def no_record(self, i, result):
            raise Crash("before the ledger record")

        m.setattr(paid._Tries, "on_result", no_record)
        killed("before the ledger record", 2, lost)
    assert records.read_json(cut / "request.json")["try"] == 0 and not list(cut.glob("response-*.json"))
    assert [p.name for p in lost.glob("response-*.json")] == ["response-0.json"]
    assert tries(1) == [] and tries(2) == []  # nothing recorded either try
    n = len(api.requests)

    ps, cs = session()
    try:
        assert tries(1) == [] and tries(2) == []  # start-up reconciliation saw neither folder
        resent = ps.call("occam-describer", cs, 1, cut, msgs)
        reused = ps.call("occam-describer", cs, 2, lost, msgs)
    finally:
        ps.close()
    assert tries(1) == [(0, "call_unknown", "reconciled"), (1, "call", "live")]  # the cut try, then the next
    assert resent.try_index == 1 and not resent.reused and len(api.requests) == n + 1
    assert tries(2) == [(0, "call", "reconciled")]  # recorded once, before its reuse
    assert reused.try_index == 0 and reused.reused and reused.call_ids and reused.cost_usd > 0


# a gate session's costs.csv rows (decisions 2026-10-27, C) -----------------------------------------------------------
def test_a_gate_sessions_costs_rows_hold_nothing_per_loop_or_edit(kit, roots, loop_data, tmp_path, monkeypatch, api):
    """Decisions 2026-10-27, C: a gate run's calls go to costs.csv as one row per session and role, never one per
    source loop (a gate's source loops are accepted edits' loops, so per-loop rows would show per-loop acceptance).
    Each row's instance_id, n_val and draw are blank, its notes name the gate, the run, the session's start and the
    role but no source loop, attempt number, edit or call id, and its columns are the session's totals for the role.
    The ledger still equals the rows; a reproducer row carries its session's sandbox CPU, the describer's and the
    judge's none (they run no sandbox). Each session gets rows of its own: here a session cut short by a crash (its
    descriptions and three reproductions), the session that finishes the run, and a judge session."""
    from datetime import datetime, timedelta

    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    out = tmp_path / "gates"
    with pytest.raises(Crash):
        run_occam(roots, loop_data, out, evaluator=CountingEvaluator(FakeSandboxEvaluator("gate"), crash_after=2))
    assert run_occam(roots, loop_data, out)["exit_reason"] == "completed"
    judge.run("j1", ["r1"], judge.JudgeSettings(model=MODEL, **SCRIPTED), roots=roots, data=loop_data, out_root=out,
              allow_paid=True, git=CLEAN, sleep=lambda x: None)
    rows = llm.csv_rows(roots.costs_csv)
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    calls = [r for run in ("oc1", "j1") for r in records.read_jsonl(roots.raw / run / "ledger.jsonl")
             if r.get("type") in ("call", "call_unknown", "call_failed")]
    hidden = ({e.loop_id for e in edits} | {e.edit_id for e in edits} | {r["call_id"] for r in calls}
              | {f"{e.source_run}/" for e in edits} | {str(e.spec.instance_id) for e in edits})
    starts = {run: [datetime.fromisoformat(s["started_utc"]) for s in
                    records.read_json(out / run / "meta.json")["sessions"]] for run in ("oc1", "j1")}
    by_session: dict[tuple, list[str]] = {}
    for r in rows:
        assert (r["instance_id"], r["n_val"], r["draw"]) == ("", "", "")
        assert not any(h in ",".join(r.values()) for h in hidden), r  # no loop, edit, call id or source run
        notes = r["notes"].split("; ")
        assert notes[0].startswith("batch b") and not any(n.startswith("calls ") for n in notes)
        gate, rest = notes[1].split(" session ", 1)
        when, tail = rest.split(", ", 1)
        assert gate == r["experiment"] and tail == f"run {r['run_id']}, role {r['arm']}"  # nothing else names it
        by_session.setdefault((r["run_id"], when), []).append(r["arm"])
    # the session's start: its budget opens just before the run records the session
    sessions = sorted(by_session, key=lambda k: (k[0], datetime.fromisoformat(k[1])))
    assert [(run, sorted(by_session[(run, w)])) for run, w in sessions] == [
        ("j1", ["llm-judge"]), ("oc1", ["occam-describer", "occam-reproducer"]), ("oc1", ["occam-reproducer"])]
    for (run, w), start in zip(sessions, starts["j1"] + starts["oc1"]):
        assert start - timedelta(seconds=60) <= datetime.fromisoformat(w) <= start
    for role in ("llm-judge", "occam-describer", "occam-reproducer"):  # the ledger = the rows, role by role
        mine = [r for r in rows if r["arm"] == role]
        billed = [c for c in calls if c["type"] != "call_failed" and c["arm"] == role]
        assert sum(int(r["n_calls"]) for r in mine) == len(billed) > 0
        assert sum(float(r["cost_usd_billed_est"]) for r in mine) == pytest.approx(
            sum(paid.budget.cost(c) for c in billed), abs=1e-9)
    units = list(common.read_units(out / "oc1").values())
    cpu = {}
    for r in rows:
        cpu[r["arm"]] = cpu.get(r["arm"], 0.0) + float(r["cpu_core_hours"])
    assert cpu["occam-describer"] == 0.0 and cpu["llm-judge"] == 0.0
    assert cpu["occam-reproducer"] == pytest.approx(sum(float(u.get("cpu_seconds") or 0.0) for u in units) / 3600.0)
    assert all(float(r["cpu_core_hours"]) > 0 for r in rows if r["arm"] == "occam-reproducer")


def test_loop_rows_keep_their_per_loop_form_beside_a_gate_session(tmp_path):
    """Only a gate's calls (ledger loop ids ``gate-…``) are batched per session: a loop's calls in the same ledger
    keep one batch per loop, with its instance, n, draw and call range; a gate batch outside a gate session (no CPU
    given, as ``runner reconcile`` batches) says its CPU is not recorded."""
    from harness import budget
    from harness.config import parse_config
    from loop_fakes import DS_PROPOSER, config_dict

    s = parse_config(config_dict(K=2, max_attempts=4, proposer=DS_PROPOSER, max_usd=5.0, n_val=[200])).loops[0]
    b = budget.Budget("g1", tmp_path / "raw", "M2", None, costs_csv=tmp_path / "costs.csv", git_commit="test")
    cs = paid.CallSpec(f"gate-judge/r1/{s.loop_id}", s.proposer, "gate-judge", "llm-judge", s.instance_id,
                       int(s.n_val), s.namespace, int(s.draw))
    res = llm.parse_response(chat_body(), DS_MODEL, None, "medium", 1.0, 16000)
    b.record_call(s, 1, 0, res)
    b.record_call(cs, 4242, 0, res)
    rows = sorted(b.batch(), key=lambda r: r["experiment"])
    gate, loop = rows
    assert (gate["experiment"], gate["instance_id"], gate["n_val"], gate["draw"]) == ("gate-judge", "", "", "")
    notes = re.sub(r"\b[0-9a-f]{12,64}\b|\d{4}-\d{2}-\d{2}T[\d:.]+", "", gate["notes"])  # batch id, clock time
    assert "cpu_core_hours not recorded" in gate["notes"] and "4242" not in notes
    assert s.loop_id not in ",".join(map(str, gate.values()))
    assert (loop["instance_id"], loop["n_val"], loop["draw"]) == (s.instance_id, s.n_val, f"{s.namespace}:{s.draw}")
    assert loop["notes"].split("; ")[1] == f"calls {s.loop_id}/a1/0 .. {s.loop_id}/a1/0 (1)"


def test_a_gate_sessions_cpu_is_counted_once_and_its_calls_are_batched_only_whole(tmp_path):
    """A role whose calls fall in two rows (here a reply served at flex beside a worst case priced at the default
    tier) has its session CPU once, on its first row; CPU of a role with no call in the batch goes on the batch's first
    row, with a note; and a gate's calls are never batched for some source loops only (``loop_ids``)."""
    from harness import budget
    from harness.config import parse_config
    from loop_fakes import DS_PROPOSER, config_dict

    s1, s2 = parse_config(config_dict(K=2, max_attempts=4, proposer=DS_PROPOSER, max_usd=5.0,
                                      n_val=[200, 2000])).loops
    b = budget.Budget("g2", tmp_path / "raw", "M2", None, costs_csv=tmp_path / "costs.csv", git_commit="test")

    def cs(s, role):
        return paid.CallSpec(f"gate-occam/r1/{s.loop_id}", s.proposer, "gate-occam", role, s.instance_id,
                             int(s.n_val), s.namespace, int(s.draw))

    flex = llm.parse_response(chat_body(tier="flex"), DS_MODEL, "flex", "medium", 1.0, 16000)
    b.record_call(cs(s1, "occam-reproducer"), 300000, 0, flex)
    b.record_unknown(cs(s2, "occam-reproducer"), 500100, 0, 50_000, "crash")
    assert b.batch(loop_ids=[cs(s1, "occam-reproducer").loop_id, s1.loop_id]) == []  # never per source loop
    rows = b.batch(cpu_core_hours={"occam-reproducer": 1.5, "occam-describer": 0.25})
    assert [(r["arm"], r["service_tier"], r["n_calls"]) for r in rows] == [("occam-reproducer", "default", 1),
                                                                            ("occam-reproducer", "flex", 1)]
    assert [r["cpu_core_hours"] for r in rows] == [1.75, 0.0]  # 1.5 once, plus the describer's (no call of it)
    assert "includes the sandbox CPU of occam-describer" in rows[0]["notes"]
    assert sum(budget.row_spend(r) for r in rows) == pytest.approx(sum(budget.cost(c) for c in b.ledger.all_calls()))
    for r in rows:
        assert not any(x in ",".join(map(str, r.values())) for x in ("300000", "500100", s1.loop_id, s2.loop_id))


# gate workers by machine (amendment B13) -----------------------------------------------------------------------------
def test_gate_workers_follow_the_running_machine(kit, roots, loop_data, tmp_path, monkeypatch, api):
    """Amendment B13: the judge and Occam may use up to 24 worker threads on the 285H and 3 on the N100; the replay
    keeps 3 on every machine. A count outside the machine's limit is refused before any request or run folder."""
    from loop_fakes import stand_in_host

    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    assert common.gate_workers({"profile": "h285"}) == 24 and common.gate_workers({"profile": "n100"}) == 3
    assert common.gate_workers({"profile": "unknown"}) == 3
    with pytest.raises(ValueError, match="1-3"):
        common.run_units(None, [], lambda u: {}, 4)  # the default limit: the N100's, and the replay's
    with pytest.raises(ValueError, match="1-24"):
        common.run_units(None, [], lambda u: {}, 25, max_workers=24)
    h285 = replace(roots, host=stand_in_host("h285"))
    s = judge.JudgeSettings(model=MODEL, **SCRIPTED)
    out = tmp_path / "gates"
    for rts, n, most in ((roots, 4, 3), (h285, 25, 24)):
        with pytest.raises(SystemExit, match=f"--workers must be 1-{most}"):
            judge.run("j1", ["r1"], s, roots=rts, data=loop_data, out_root=out, allow_paid=True, git=CLEAN,
                      sleep=lambda x: None, workers=n)
        with pytest.raises(SystemExit, match=f"--workers must be 1-{most}"):
            run_occam(rts, loop_data, out, workers=n)
    assert api.requests == [] and not out.exists()
    assert not (roots.raw / "j1").exists() and not (roots.raw / "oc1").exists()  # no ledger
    assert not (roots.raw / paid.budget.PAID_LOCK).exists()
    res = judge.run("j1", ["r1"], s, roots=h285, data=loop_data, out_root=out, allow_paid=True, git=CLEAN,
                    sleep=lambda x: None, workers=24)
    assert res["exit_reason"] == "completed" and res["done"] == len(api.requests) > 0
    assert records.read_json(out / "j1" / "meta.json")["sessions"][0]["workers"] == 24
    with pytest.raises(ValueError, match="1-3"):
        replay.run("fresh-seed", "fresh-seed", ["r1"], replay.SETTINGS["fresh-seed"](**SAMPLED), roots=h285,
                   data=loop_data, evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN,
                   design_configs=[kit.design], workers=4)


def test_24_occam_workers_keep_sandbox_evaluations_within_the_slots(kit, roots, loop_data, tmp_path, monkeypatch,
                                                                     api):
    """Amendment B13: with 24 Occam workers on the 285H, no more sandbox evaluations run at once than the machine's
    slot pool holds (here a pool of 2 slots, below every machine's), while the workers keep it full; and more than 3
    worker threads make calls (the threads are not quietly capped)."""
    import functools
    import threading
    import time

    from harness.slots import SlotPool
    from loop_fakes import stand_in_host

    approve(monkeypatch)
    fake_sandbox_ok(monkeypatch)
    monkeypatch.setattr(occam, "SlotPool", functools.partial(SlotPool, n=2))
    lock, live, peak, callers = threading.Lock(), [0], [0], set()
    act = api.default

    def slow(req):  # a call takes a moment, so the workers overlap in it
        with lock:
            callers.add(threading.current_thread().name)
        time.sleep(0.02)
        return act(req)

    api.default = slow

    class Live(CountingEvaluator):
        def begin(self, job, slot):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.05)  # hold the slot long enough for the other workers to queue behind it
            return super().begin(job, slot)

        def end(self, h, **kw):
            try:
                return self.inner.end(h, **kw)
            finally:
                with lock:
                    live[0] -= 1

    res = run_occam(replace(roots, host=stand_in_host("h285")), loop_data, tmp_path / "gates",
                    evaluator=Live(FakeSandboxEvaluator("gate")), workers=24)
    assert res["exit_reason"] == "completed"
    meta = records.read_json(tmp_path / "gates" / "oc1" / "meta.json")
    assert meta["sessions"][0]["workers"] == 24 and live[0] == 0 and peak[0] == 2
    assert len({c for c in callers if c.startswith("gate-worker-")}) > 3


# the judge ------------------------------------------------------------------------------------------------------------
def test_the_judge_sees_its_inputs_and_an_unparsable_reply_gets_no_score(kit, roots, loop_data, tmp_path, monkeypatch):
    approve(monkeypatch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    replies = iter(["PROBABILITY: 0.8", "I would rather not say.", "PROBABILITY: 30%", "PROBABILITY: 0.5",
                    "PROBABILITY: 0.2"])
    fake = FakeAPI(default=lambda req: ("body", chat_body(content=next(replies))))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out = tmp_path / "gates"
    s = judge.JudgeSettings(model=MODEL, **SCRIPTED)
    res = judge.run("j1", ["r1"], s, roots=roots, data=loop_data, out_root=out, allow_paid=True, git=CLEAN,
                    sleep=lambda x: None)
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    assert res["exit_reason"] == "completed" and len(fake.requests) == len(edits) == 5
    again = judge.run("j1", ["r1"], s, roots=roots, data=loop_data, out_root=out, allow_paid=True, git=CLEAN,
                      sleep=lambda x: None)
    assert again["session_units"] == 0 and len(fake.requests) == 5  # a resumed run judges no edit twice
    assert len(records.read_jsonl(out / "j1" / "units.jsonl")) == 5
    for msgs, e in zip(sent(fake), sorted(edits, key=lambda x: x.key)):
        user = msgs[1]["content"]
        assert e.parent.proposal_code().rstrip("\n") in user and e.child.summary in user
        assert "TRAINING DATA" in user and f"n = {int(e.spec.n_val):,} rows" in msgs[0]["content"]
        assert not any(sc in user for sc in e.feedback_strings) and "lowered the log-loss by" not in user
    info = judge.decide("j1", data=loop_data, out_root=out)
    decs = sorted(records.read_jsonl(out / "j1" / "decisions.jsonl"), key=lambda d: (d["loop_id"], d["a"]))
    assert info["decided"] == 5 and [d["score"] for d in decs] == pytest.approx([0.8, None, 0.3, 0.5, 0.2])
    assert [d["accept"] for d in decs] == [True, False, False, False, False]  # strictly above 0.5
    assert decs[1]["why"] == "unparsable reply"
    rows = records.read_jsonl(out / "j1" / "results.jsonl")
    assert {r["gate"] for r in rows} == {"llm_judge"} and all(r["extra_llm_calls"] == 1.0 for r in rows)


def test_the_judge_is_haiku_on_anthropics_api(kit, roots, loop_data, tmp_path, monkeypatch):
    """The researcher's choice of 2026-10-13: the judge is Claude Haiku 5.5 at effort medium, pinned in the registry
    the same day. A judge run with the default settings goes through the paid path to Anthropic's Messages API (a
    scripted urlopen, a fake key): the request carries the model and effort, the reply's probability is the score,
    and the costs are batched to the run's costs.csv at Haiku's prices."""
    from loop_fakes import HAIKU, messages_body

    s = judge.JudgeSettings(**SCRIPTED)
    assert s.model == paid.HAIKU
    assert (s.model.provider, s.model.model, s.model.reasoning_effort) == ("anthropic", HAIKU, "medium")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    fake = FakeAPI(default=("body", messages_body(text="PROBABILITY: 0.65\nA plausible change.", inp=2500,
                                                  out=900, thinking=700)))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out = tmp_path / "gates"
    res = judge.run("j1", ["r1"], s, roots=roots, data=loop_data, out_root=out, allow_paid=True, git=CLEAN,
                    sleep=lambda x: None)
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    assert res["exit_reason"] == "completed" and len(fake.requests) == len(edits)
    req = fake.requests[0]
    assert req["url"].endswith("/v1/messages") and req["payload"]["model"] == HAIKU
    assert req["payload"]["max_tokens"] == 8000 and req["payload"]["output_config"] == {"effort": "medium"}
    judge.decide("j1", data=loop_data, out_root=out)
    rows = records.read_jsonl(out / "j1" / "results.jsonl")
    assert [r["score"] for r in rows] == [0.65] * len(edits) and all(r["accept"] for r in rows)
    per_call = (2500 * 0.10 + 900 * 0.50) / 1e6  # Haiku's list prices (input 0.10, output 0.50 per 1M tokens)
    assert all(r["extra_usd"] == pytest.approx(per_call) for r in rows)
    csv_rows = llm.csv_rows(roots.costs_csv)
    assert {r["experiment"] for r in csv_rows} == {"gate-judge"} and {r["model_returned"] for r in csv_rows} == {HAIKU}
    assert sum(float(r["cost_usd_list"]) for r in csv_rows) == pytest.approx(per_call * len(edits))
    for p in written_files(out, roots.raw / "j1", roots.costs_csv.parent):
        assert FAKE_KEY.encode() not in p.read_bytes(), p


def test_the_judge_skips_loops_outside_the_luna_grid(kit, roots, loop_data, tmp_path, monkeypatch):
    """Freeze-list row 47: the judge runs on every accepted edit of the luna F1 grid (D1, K = 100; the settings'
    filter) and skips the other loops of its source runs (stand-in: the fixture's n = 2,000 loop rewritten as a D2
    loop): no call is made for their edits."""
    approve(monkeypatch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    fake = FakeAPI(default=("body", chat_body(content="PROBABILITY: 0.6")))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    big = next(x for x in kit.specs if x.n_val == 2000)
    p = roots.raw / "r1" / "loops" / big.loop_id / "spec.json"
    p.write_text(json.dumps(replace(config.LoopSpec.from_json(records.read_json(p)), disclosure="D2").to_json()),
                 encoding="utf-8")
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    d1 = [e for e in edits if e.spec.disclosure == "D1"]
    assert 0 < len(d1) < len(edits)
    out = tmp_path / "gates"
    res = judge.run("j1", ["r1"], judge.JudgeSettings(model=MODEL, **SCRIPTED), roots=roots, data=loop_data,
                    out_root=out, allow_paid=True, git=CLEAN, sleep=lambda x: None)
    assert res["exit_reason"] == "completed" and res["edits"] == len(d1) == len(fake.requests)
    assert {u["edit"] for u in common.read_units(out / "j1").values()} == {e.edit_id for e in d1}
    # open-items item 14: the evaluator (and so the score-only gates) reads exactly the judge's edits
    pre = tmp_path / "PREREG.md"
    pre.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
    rep: dict = {}
    loops = list(ev.load_loops(["r1"], roots.raw, prereg_version=hashlib.sha256(pre.read_bytes()).hexdigest(),
                               prereg_path=pre, check_git=False, settings=ev.EvalSettings(**SCRIPTED), report=rep))
    assert {(lp.ctx.loop_id, a) for lp in loops for a in lp.truth} == {(e.loop_id, e.a) for e in d1}
    assert dict(rep["skipped"]) == {"disclosure D2": 1}


def test_every_gate_reads_the_same_edit_set_by_default():
    """Open-items item 14 (freeze-list row 47): the evaluator, the judge, Occam and both replays take the same loops
    (the luna F1 grid: F1, llm, D1, K = 100, proposer model exactly gpt-6-luna) and the same edits of them (the logged
    accepted flag, done loops only), by one filter (``common.in_scope``) on their default settings."""
    sets = [ev.EvalSettings(), judge.JudgeSettings(), occam.OccamSettings(), replay.FreshSeedSettings(),
            replay.TrainCVSettings()]
    want = {"arms": ("F1",), "kinds": ("llm",), "disclosures": ("D1",), "Ks": (100,), "models": ("gpt-6-luna",)}
    assert all(common.loop_filter(s) == want for s in sets)
    assert {getattr(s, "edit_flag", getattr(s, "edit_set", None)) for s in sets} == {"accepted"}
    assert sets[0].done_only and all(s.only_done_loops for s in sets[1:])
    assert all(common.loop_filter(replace(s, **SCRIPTED)) == {**want, "kinds": ("scripted",), "Ks": (8,),
                                                               "models": None} for s in sets)  # tests may override


# the evaluator on the harness's own records, with every gate's results joined ------------------------------------------
def test_results_of_every_gate_join_the_evaluator_on_harness_records(kit, roots, loop_data, tmp_path, monkeypatch):
    out = tmp_path / "gates"
    for gate in replay.GATES:
        replay.run(gate, gate, ["r1"], replay.SETTINGS[gate](**SAMPLED), roots=roots, data=loop_data,
                   evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN, design_configs=[kit.design])
        replay.decide(gate, gate, roots=roots, data=loop_data, out_root=out)
    p = tmp_path / "PREREG.md"
    p.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    rep: dict = {}
    loops = list(ev.load_loops(["r1"], roots.raw, prereg_version=sha, prereg_path=p, check_git=False, report=rep,
                               settings=ev.EvalSettings(**SCRIPTED)))  # the fixture's loops (the default: luna's)
    assert list(ev.load_loops(["r1"], roots.raw, prereg_version=sha, prereg_path=p, check_git=False)) == []
    edits = common.load_edits(roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    assert rep["loops"] == 2 and sum(len(lp.truth) for lp in loops) == len(edits)
    for lp in loops:  # the loader reproduces each logged dV from the arrays and carries the exact label
        for e in lp.proposals:
            assert e.edit and lp.truth[e.a].label is not None and np.isfinite(lp.truth[e.a].dT)
    external = ev.read_results([out / g / "results.jsonl" for g in replay.GATES])
    tab = ev.build_table(loops, external=external)
    assert {"fresh_seed", "train_cv"} <= set(tab.gates) and tab.flags["external_rows_unmatched"] == 0
    for g in ("fresh_seed", "train_cv"):
        assert int(tab.has(g).sum()) == len(edits)
        assert np.all(np.isfinite(tab.costs[g]["extra_fits"])) and np.all(tab.costs[g]["extra_fits"] > 0)
    for g, gate in (("fresh_seed", "fresh-seed"), ("train_cv", "train-cv")):  # a shared unit is split, never doubled
        us = common.read_units(out / gate).values()
        per_unit = 1 if gate == "fresh-seed" else N_FOLDS  # one CV container fits every fold
        assert float(tab.costs[g]["extra_fits"].sum()) == pytest.approx(per_unit * len(us))
        cpu = sum(float(u["cpu_seconds"]) for u in us)
        assert cpu > 0 and float(tab.costs[g]["extra_cpu_seconds"].sum()) == pytest.approx(cpu)
    summary = ev.evaluate(tab, ev.EvalSettings(bootstrap=20))
    assert summary["strata"]["pooled"]["gates"]["fresh_seed"]["n_edits"] == len(edits)
