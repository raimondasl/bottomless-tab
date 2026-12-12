"""The strategy-level Occam audit (analysis/strategy_audit.py; PREREG section 6.4) on synthetic records only: three
scripted F1 loops on the public test key (``gate_fakes.source_run``'s two loops with accepted chains, and one loop
whose edits never improve, so its incumbent is still the starter), run by the loop harness on the fake sandbox. Every
request goes to a scripted ``urlopen`` (``loop_fakes.FakeAPI``); an autouse fixture refuses any real one, no key is
read, and the repository's costs.csv is never opened for writing. No real loop record is read.

- the audit edits: the starter against the incumbent at K, read by ``rules.read_at_K`` and checked against an
  independent reading of the records; an empty diff for the loop on the starter; loops left out, with the reason;
- the runner: the gate's messages (the diff for the describer, the starter and the description for a blind
  reproducer), the gate's unit ids, a crash and a resume without paying twice, a session's time limit, costs batched
  per session with nothing per loop, the key in no written file, every refusal before any file;
- the flag, the t-bound reading and the truth on hand-computed cases, and the decisions recomputed by hand: V_0 and
  V_K from the records' logged V_ll, R_j from the reproductions' stored arrays; the source loops' score files never
  read;
- the readings: counts, the Wilson interval against scipy's, the joint cluster bootstrap against an independent
  recomputation, the breakdowns; the report end to end; the plan mode's counts and worst case.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from analysis import loop_summary as ls
from analysis import strategy_audit as sa
from gate_fakes import CountingEvaluator, Crash, logistic, source_run, spec_over
from gates import common, occam, paid, prompts
from harness import budget, llm, providers, records, runner, streams
from harness.evaluator import FakeSandboxEvaluator
from harness.proposer import ScriptedProposer
from harness.slots import SlotPool, slots_root
from harness.starter import STARTER_CODE
from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, LoopKit, chat_body

K = 8
MODEL = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
# the fixture's loops (scripted, K = 8, no proposer model), read at their K
SCOPE = dict(proposer_kinds=("scripted",), Ks=(K,), proposer_models=None, read_K=K, describer=MODEL, reproducer=MODEL)
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
REAL_COSTS = Path(__file__).resolve().parents[1] / "results" / "costs.csv"
DESCRIPTION = "Use a weaker penalty: set the regression's inverse strength to a quarter."
NO_CHANGE = "No change."
NO_CODE = "SUMMARY: nothing to change\n\nI would keep the model as it is."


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
    """r1: two done loops with accepted chains (n = 200 and 2,000, draw 0); r2: one done loop at n = 200, draw 1,
    whose replies are the starter's own model (dV = 0) or a much weaker one, so nothing is accepted. The design grid
    is gate_fakes' config (draws 0 and 1 at both n), so its fourth loop (n = 2,000, draw 1) is never started."""
    tmp = tmp_path_factory.mktemp("audit")
    r1 = source_run(tmp / "r1kit", loop_data, K)
    r2 = LoopKit(tmp / "r2kit", loop_data, spec_over={**spec_over(K), "n_val": [200], "draws": [1]}, run_id="r2")
    folder = tmp / "flat"
    folder.mkdir()
    for name, C in (("same.md", 1.0), ("weak.md", 0.001)):
        (folder / name).write_text(logistic(C), encoding="utf-8", newline="\n")
    (folder / "flat.json").write_text(json.dumps({"replies": [{"file": "same.md"}, {"file": "weak.md"}]}),
                                      encoding="utf-8")
    info = r2.loop(proposer=ScriptedProposer({"script": "flat"}, fixtures=folder)).run()
    assert info["done"] and not any(r.get("accepted") for r in r2.records() if r["a"] > 0)
    assert any(r.get("accepted") for spec in r1.specs for r in r1.records(spec) if r["a"] > 0)
    return SimpleNamespace(r1=r1, r2=r2, design=r1.design)


@pytest.fixture
def roots(kit, tmp_path):
    """A per-test copy of both source runs (its own raw root, so each test's ledgers and costs.csv agree)."""
    for k in (kit.r1, kit.r2):
        shutil.copytree(k.roots.raw / k.run_id, tmp_path / "raw" / k.run_id)
    (tmp_path / "runs").mkdir()
    return replace(kit.r1.roots, raw=tmp_path / "raw", local=tmp_path / "LOCAL", runs_dirs=(tmp_path / "runs",),
                   costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")


def settings(**kw) -> sa.AuditSettings:
    return sa.AuditSettings(**{**SCOPE, **kw})


def scripted() -> FakeAPI:
    """The describer says "No change." for an empty diff, else DESCRIPTION. Reproducer request i (over all of them)
    replies by i mod 3: C = 0.25, a reply with no code (a failed reproduction), C = 0.5. A loop's three reproductions
    run one after the other (``run`` sorts them by draw and unit id, one worker) and a stored response is reused on
    resume, never asked again, so reproduction j of every loop gets reply j."""
    state = {"rep": 0}
    empty = prompts.describer_messages("", 32)[1]["content"]

    def act(req):
        msgs = json.loads(req.data)["messages"]
        if msgs[0]["content"].startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0]):
            text = NO_CHANGE if msgs[1]["content"] == empty else DESCRIPTION
            return ("body", chat_body(content=f"DESCRIPTION: {text}"))
        assert msgs[0]["content"].startswith(prompts.REPRODUCER_SYSTEM.split("\n")[0])
        j, state["rep"] = state["rep"] % 3, state["rep"] + 1
        return ("body", chat_body(content=(logistic(0.25), NO_CODE, logistic(0.5))[j]))

    return FakeAPI(default=act)


@pytest.fixture
def api(monkeypatch):
    fake = scripted()
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    return fake


def fake_sandbox_ok(monkeypatch) -> None:
    """Test only: the scripted reproducer replies drive the fake sandbox (``common.sandbox_checks`` refuses the fake
    sandbox for LLM code)."""
    monkeypatch.setattr(common, "sandbox_checks", lambda llm_code, roots, fake: {"evaluator": "fake-sandbox"})


def run_audit(roots, loop_data, out, kit, *, evaluator=None, **kw):
    return sa.run(kw.pop("run_id", "au1"), ["r1", "r2"], kw.pop("settings", None) or settings(), roots=roots,
                  data=loop_data, evaluator=evaluator or FakeSandboxEvaluator("gate"), out_root=out,
                  allow_paid=kw.pop("allow_paid", True), git=kw.pop("git", CLEAN), sleep=lambda s: None,
                  design_configs=kw.pop("design_configs", [kit.design]), **kw)


def independent_incumbent(recs: list[dict], Kr: int) -> int:
    """The incumbent at Kr from the records alone: the last accepted attempt counted by then (the starter if none)."""
    acc = [r["a"] for r in recs if r["a"] > 0 and r.get("accepted") is True and r["k"] <= Kr]
    return max(acc) if acc else 0


# 1. the audit edits ---------------------------------------------------------------------------------------------------
def test_the_audit_edits_are_the_starter_against_the_incumbent_at_K(kit, roots):
    built = sa.audit_edits(roots.raw, ["r1", "r2"], settings())
    assert len(built.edits) == 3 and built.skipped == []
    starter_loops = 0
    for e in built.edits:
        recs = records.read_jsonl(e.loop_dir / "proposals.jsonl")
        assert e.a == independent_incumbent(recs, K) and e.parent_a == 0
        assert e.parent.proposer_kind == "starter" and e.parent.proposal_code() == STARTER_CODE
        assert e.child.proposal_code() == (e.loop_dir / recs[e.a]["code_path"]).read_text(encoding="utf-8")
        assert e.child.fit_seed == recs[e.a]["fit_seed"]
        want = "".join(difflib.unified_diff(STARTER_CODE.splitlines(keepends=True),
                                            e.child.proposal_code().splitlines(keepends=True),
                                            "a0000/train.py", f"a{e.a:04d}/train.py"))
        assert e.diff_text() == want
        assert built.logged_V[e.key] == (recs[0]["V_ll"], recs[e.a]["V_ll"])
        if e.source_run == "r2":
            starter_loops += 1
            assert e.a == 0 and e.diff_text() == "" and e.accepted is False  # still on the starter: an empty diff
        else:
            assert e.a > 0 and e.accepted is True and e.diff_text()
    assert starter_loops == 1
    # the gate's unit plan and ids: one description and k reproductions per loop, at B = 32 on the validation stage
    units = occam.plan(built.edits, set(), sa.occam_settings(settings()), machine="n100")
    assert Counter(u.kind for u in units) == {"describe": 3, "reproduce": 9}
    assert {u.B for u in units} == {32} and {u.stage for u in units if u.kind == "reproduce"} == {"validation"}
    assert {u.id for u in units if u.kind == "describe"} == {f"d/{e.edit_id}/B32" for e in built.edits}


def test_loops_without_an_audit_edit_are_left_out_and_listed(kit, roots):
    info = roots.raw / "r2" / "loops" / kit.r2.spec.loop_id / "loop.json"
    rec = records.read_json(info)
    records.write_json(info, {**rec, "done": False}, roots.raw / "tmp")
    built = sa.audit_edits(roots.raw, ["r1", "r2"], settings())
    assert [x[2] for x in built.skipped] == ["not done"] and len(built.edits) == 2
    far = sa.audit_edits(roots.raw, ["r1"], settings(read_K=100))  # K = 100 not reached and not truncated
    assert far.edits == [] and {x[2] for x in far.skipped} == {"no read at K = 100"}
    assert sa.audit_edits(roots.raw, ["r1"], sa.AuditSettings()).edits == []  # the pinned filter: luna's loops only


# 2. the runner --------------------------------------------------------------------------------------------------------
def test_every_refusal_comes_before_any_request_or_run_folder(kit, roots, loop_data, tmp_path, monkeypatch, api):
    out = tmp_path / "audit"

    def refused(match, **kw):
        with pytest.raises(SystemExit, match=match):
            run_audit(roots, loop_data, out, kit, **kw)
        assert api.requests == [] and not (out / "au1").exists()

    refused("fake sandbox")  # the real check: the fake sandbox never runs LLM code
    fake_sandbox_ok(monkeypatch)
    refused("--paid", allow_paid=False)
    refused("design-config", design_configs=[])
    refused("clean tree", git={**CLEAN, "git_dirty_tracked": True, "dirty_reasons": ["x"]})
    refused("no model is chosen", settings=settings(reproducer=None))
    refused("workers", workers=4)
    refused("would pass", max_usd=1e-6)
    monkeypatch.delenv("DEEPINFRA_API_KEY")
    refused("DEEPINFRA_API_KEY")


def test_settings_are_pinned_on_other_keys():
    other = SimpleNamespace(key=b"not the public test key")
    sa.check_pinned(sa.AuditSettings(), other, "x")  # PREREG's settings pass
    for bad in (dict(B=16), dict(k=5), dict(read_K=8), dict(describer=MODEL), dict(flag_threshold=0.1),
                dict(stage="full"), dict(proposer_models=None), dict(truth_su=1.0)):
        with pytest.raises(SystemExit, match="pins the audit's settings"):
            sa.check_pinned(sa.AuditSettings(**bad), other, "x")
    p = sa.PINNED
    assert (p.B, p.k, p.stage, p.repro_seed, p.score_strings, p.bytes_per_token, p.read_K) == \
        (32, 3, "validation", "child", "redact", 4, 100)
    assert (p.flag_threshold, p.t_alpha, p.truth_su) == (0.05, 0.05, 2.0)
    assert p.describer == p.reproducer == paid.LUNA and p.describer.model == "gpt-6-luna"
    assert (p.arms, p.proposer_kinds, p.disclosures, p.Ks, p.proposer_models) == \
        (("F1",), ("llm",), ("D1",), (100,), ("gpt-6-luna",))
    assert prompts.APPROVED_VERSION.startswith(sa.PINNED_PROMPT_PREFIX)


def test_the_audit_resumes_without_paying_twice_and_decides_by_hand(kit, roots, loop_data, tmp_path, monkeypatch,
                                                                    api):
    fake_sandbox_ok(monkeypatch)
    out = tmp_path / "audit"
    s = settings()
    built = sa.audit_edits(roots.raw, ["r1", "r2"], s)
    units = occam.plan(built.edits, set(), sa.occam_settings(s), machine="n100")

    # a session past its time limit takes no unit; the next one picks up
    first = run_audit(roots, loop_data, out, kit, max_minutes=-1.0)  # a deadline already passed
    assert first["exit_reason"] == "time limit" and first["done"] == 0 and api.requests == []
    assert first["grid"] == {"sampled": 4, "done": 3, "not_done": 0, "not_started": 1}

    crashing = CountingEvaluator(FakeSandboxEvaluator("gate"), crash_after=2)
    with pytest.raises(Crash):
        run_audit(roots, loop_data, out, kit, evaluator=crashing)
    # every description, then reproductions 0-2 of the first loop (one fails at its reply) and 0 of the next (crashed)
    assert len(api.requests) == 3 + 4
    res = run_audit(roots, loop_data, out, kit, evaluator=CountingEvaluator(FakeSandboxEvaluator("gate")))
    assert res["exit_reason"] == "completed" and res["audited_loops"] == 3
    assert len(api.requests) == len(units) == 12  # the crashed unit's stored response was reused, not paid again
    assert set(common.read_units(out / "au1")) == {u.id for u in units}
    assert len(records.read_jsonl(out / "au1" / "units.jsonl")) == len(units)
    again = CountingEvaluator(FakeSandboxEvaluator("gate"))
    assert run_audit(roots, loop_data, out, kit, evaluator=again)["session_units"] == 0 and again.begun == []
    assert len(api.requests) == 12

    # what each LLM saw: the gate's own messages for the audit edit
    os_ = sa.occam_settings(s)
    sent = [r["payload"]["messages"] for r in api.requests]
    desc = [m for m in sent if m[0]["content"].startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0])]
    rep = [m for m in sent if m[0]["content"].startswith(prompts.REPRODUCER_SYSTEM.split("\n")[0])]
    assert len(desc) == 3 and len(rep) == 9
    want_desc = [prompts.describer_messages(occam._texts(e, os_)["diff"], 32) for e in built.edits]
    assert sorted(map(json.dumps, desc)) == sorted(map(json.dumps, want_desc))
    shown = set().union(*(e.feedback_strings for e in built.edits))
    for m in sent:
        assert [x["role"] for x in m] == ["system", "user"]  # a fresh context per call
        assert not any(sc in "\n".join(x["content"] for x in m) for sc in shown)  # no score the loops showed
    for m in rep:  # the starter as the old code, the description; never an incumbent's own lines
        assert STARTER_CODE.rstrip("\n") in m[1]["content"] and "CHANGE TO MAKE" in m[1]["content"]
        assert DESCRIPTION in m[1]["content"] or NO_CHANGE in m[1]["content"]
    for e in built.edits:
        child_only = set(e.child.proposal_code().splitlines()) - set(STARTER_CODE.splitlines())
        assert all(not any(line in m[1]["content"] for line in child_only if line.strip()) for m in rep)
    assert sum(NO_CHANGE in m[1]["content"] for m in rep) == 3  # the starter loop's: an empty diff described

    done = common.read_units(out / "au1")
    by_loop = {e.loop_id: e for e in built.edits}
    for u in done.values():
        assert u["loop_id"] in by_loop
        if u["kind"] == "reproduce":
            e = by_loop[u["loop_id"]]
            assert u["seed"] == e.child.fit_seed and u["stage"] == "validation"  # the incumbent's logged fit seed
            assert u["status"] == ("failed" if u["j"] == 1 else "ok")
        else:
            assert u["empty_diff"] is (u["source_run"] == "r2")
            assert u["description"] == (NO_CHANGE if u["source_run"] == "r2" else
                                        prompts.cut_to_tokens(DESCRIPTION, 32, 4)[0])

    # decisions, recomputed by hand: V_0 and V_K from the records' logged V_ll, R_j from the reproductions' arrays
    info = sa.decide("au1", data=loop_data, out_root=out)
    assert info["decided"] == 3 and info["pending"] == 0
    decs = {d["loop_id"]: d for d in records.read_jsonl(out / "au1" / "decisions.jsonl")}
    t95 = 0.9 / math.sqrt(2 * 0.95 * 0.05)  # t's 0.95 quantile at 2 df in closed form: (2p − 1) / √(2p(1 − p))
    assert stats.t.ppf(0.95, 2) == pytest.approx(t95, abs=1e-12)
    for lid, d in decs.items():
        e = by_loop[lid]
        n = int(e.spec.n_val)
        recs = records.read_jsonl(e.loop_dir / "proposals.jsonl")
        V0, VK = float(recs[0]["V_ll"]), float(recs[e.a]["V_ll"])
        assert (d["V_0"], d["V_K"]) == (V0, VK)
        # the fixtures' records hold together: each logged V_ll is its arrays' mean on the loop's n rows
        for a, v in ((0, V0), (e.a, VK)):
            rows = records.read_arrays(e.loop_dir / "attempts" / f"a{a:04d}" / "arrays.npz")["v_ll"][:n]
            assert float(np.mean(rows)) == v  # float64 rows, the mean V_ll was logged as
        assert d["units"][0] == f"d/{e.edit_id}/B32" and len(d["units"]) == 4
        R = [float(np.mean(records.read_arrays(out / "au1" / done[i]["arrays"])["v_ll"][:n]))
             if done[i]["status"] == "ok" else V0 for i in d["units"][1:]]
        sj = [(r - VK) / r for r in R]
        assert d["failed"] == [False, True, False] and d["R"][1] == V0  # R_1 = V_0: the reply had no code
        assert d["s"] == pytest.approx(sj, abs=1e-15) and d["score"] == pytest.approx(sum(sj) / 3, abs=1e-15)
        assert d["flag"] is (sum(sj) / 3 > 0.05)
        diffs = [0.05 - x for x in sj]
        m = sum(diffs) / 3
        sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / 2)
        assert d["t_lcb"] == pytest.approx(m - t95 * sd / math.sqrt(3), abs=1e-12)
        assert d["flag_t"] is not (m - t95 * sd / math.sqrt(3) > 0)
        if e.source_run == "r2":
            assert d["on_starter"] and d["a"] == 0 and d["V_K"] == d["V_0"]

    # the source loops' score arrays are never read: with them removed (the text-only copies off the 285H), the
    # decisions are the same bytes
    before = (out / "au1" / "decisions.jsonl").read_bytes()
    gone = [f for e in by_loop.values() for f in e.loop_dir.rglob("*.npz")]
    assert {f.name for f in gone} >= {"arrays.npz"} and any(f.name.startswith("incumbent-a") for f in gone)
    for f in gone:
        f.unlink()
    assert not [f for e in by_loop.values() for f in e.loop_dir.rglob("*.npz")]
    assert sa.decide("au1", data=loop_data, out_root=out)["decided"] == 3
    assert (out / "au1" / "decisions.jsonl").read_bytes() == before

    # costs: one batch per session, rows per role, nothing per loop; the key in no written file
    rows = llm.csv_rows(roots.costs_csv)
    assert rows and {r["experiment"] for r in rows} == {sa.EXPERIMENT}
    assert {r["arm"] for r in rows} == set(sa.ROLES)
    assert all(r["instance_id"] == "" and r["n_val"] == "" and r["draw"] == "" for r in rows)
    assert all("/a" not in r["notes"] for r in rows)  # no call id
    ledger = records.read_jsonl(roots.raw / "au1" / "ledger.jsonl")
    assert all(r["loop_id"].startswith(f"{sa.EXPERIMENT}/") for r in ledger if r.get("type") in budget.CALL_TYPES)
    billed = sum(float(r.get("cost_usd") or 0.0) for r in ledger if r.get("type") in ("call", "call_unknown"))
    assert sum(float(r["cost_usd_list"]) for r in rows) == pytest.approx(billed, rel=1e-6)
    for p in [p for f in (out, roots.raw / "au1", roots.costs_csv.parent) for p in f.rglob("*") if p.is_file()]:
        assert FAKE_KEY.encode() not in p.read_bytes(), p

    # the report, end to end, against hand-made loops.jsonl lines (T chosen so that the r2 loop's E1 is 0 and the
    # n = 200 loop of r1 is a positive)
    lines = []
    for lid, d in decs.items():
        n, positive = int(d["n_val"]), d["source_run"] == "r1" and d["n_val"] == 200
        su = 1.0 / math.sqrt(n)
        vgain = d["V_0"] - d["V_K"]
        T0 = 0.7
        TK = T0 - (vgain - (3.0 * su if positive else 0.0))  # E1 = vgain − (T0 − TK) = 3 SU or 0
        lines.append({"run_id": d["source_run"], "loop_id": lid, "done": True, "n_val": n,
                      "instance_id": d["instance_id"], "draw": d["draw"], "namespace": d["namespace"],
                      "sigma0_ll": 1.0, "V_0": d["V_0"], "T_0": T0,
                      "reads": [{"K": K, "incumbent": d["a"], "V_K": d["V_K"], "T_K": TK}]})
    lj = tmp_path / "loops.jsonl"
    lj.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    res = sa.report("au1", [lj], out_root=out, out=tmp_path / "summary", B=200, git=CLEAN)
    assert res["joined"] == res["loops"] == 3 and res["starter_loops"] == 1 and res["failed_reproductions"] == 3
    allm = res["rules"]["mean"]["all"]
    assert allm["positives"] == 1 and allm["negatives"] == 2 and allm["loops"] == 3
    r2d = next(d for d in decs.values() if d["source_run"] == "r2")
    assert res["flagged_starter_loops"] == {"mean": int(r2d["flag"]), "t_bound": int(r2d["flag_t"])}
    flag_pos = decs[next(x["loop_id"] for x in lines if x["run_id"] == "r1" and x["n_val"] == 200)]["flag"]
    assert allm["tp"] == int(flag_pos) and allm["sensitivity"]["point"] == float(flag_pos)
    assert res["rules"]["mean"]["accepted"]["loops"] == 2
    assert set(res["rules"]["t_bound"]) == {"all", "accepted", "n=200", "n=2000"}
    assert (tmp_path / "summary" / "summary.json").is_file() and (tmp_path / "summary" / "meta.json").is_file()
    assert records.read_json(tmp_path / "summary" / "meta.json")["prereg_sha256"] is None  # the public test key


def fixed_api() -> FakeAPI:
    """The same reply for every request of a role: DESCRIPTION, or the reproduction at C = 0.25."""
    def act(req):
        msgs = json.loads(req.data)["messages"]
        if msgs[0]["content"].startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0]):
            return ("body", chat_body(content=f"DESCRIPTION: {DESCRIPTION}"))
        return ("body", chat_body(content=logistic(0.25)))

    return FakeAPI(default=act)


def one_unit_pair(cls, roles, gate, run_id, roots, loop_data, out, os_, ud, ur) -> tuple[dict, dict, Path]:
    """``cls``'s describe and reproduce on the units ``ud`` and ``ur``, in a session of its own (run folder, ledger
    and paid session), set up as ``run`` sets one up; returns both unit records and the run folder."""
    ps = paid.PaidSession(run_id, roots, gate, {roles[0]: MODEL, roles[1]: MODEL}, milestone="M3", allow_paid=True,
                          git=CLEAN, tmp=out / run_id / "tmp", sleep=lambda s: None)
    ps.start({roles[0]: 1, roles[1]: 1})
    gr = common.GateRun(out, run_id, gate, {"test": run_id})
    ev = FakeSandboxEvaluator("gate")
    draws = None
    try:
        gr.start({})
        slots = SlotPool(slots_root(roots.local), token=run_id, runs_dirs=roots.runs_dirs,
                         remove_container=runner.remove_fake_container, on_event=gr.event)
        draws = common.Draws(loop_data, slots, f"t-{run_id}", streams.streams_root(roots.local, roots.mount),
                             f"t-{run_id}")
        sess = cls(gr, os_, ps, draws, ev, slots, roots)
        d = sess.describe(ud)
        sess.descriptions = {ud.id: d}
        r = sess.reproduce(ur)
    finally:
        if draws is not None:
            draws.release_all(delete=True)
        ev.close()
        ps.close({})
        if gr.session:
            gr.finish("completed")
    return d, r, gr.dir


def test_the_audits_steps_are_the_frozen_occam_sessions(kit, roots, loop_data, tmp_path, monkeypatch):
    """``AuditSession.describe`` and ``.reproduce`` against ``gates.occam.Session``'s own, on the same units with the
    same scripted API and fake sandbox, each in a run folder of its own: the same prompts (request.json's sha256 and
    messages), the same description, seed, stage, limits and stored rows. Only the calls' labels (ledger loop id,
    role, call folder) and the container names differ. So a later change to the Occam session's steps that the
    audit's copy lacks fails here."""
    api = fixed_api()
    monkeypatch.setattr(llm.urllib.request, "urlopen", api)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    s = settings()
    os_ = sa.occam_settings(s)
    built = sa.audit_edits(roots.raw, ["r1", "r2"], s)
    units = occam.plan(built.edits, set(), os_, machine="n100")
    out = tmp_path / "pair"
    for e in built.edits:  # n = 200: r1's loop with an accepted chain and r2's on the starter (an empty diff)
        if e.spec.n_val != 200:
            continue
        ud = next(u for u in units if u.edit.key == e.key and u.kind == "describe")
        ur = next(u for u in units if u.edit.key == e.key and u.kind == "reproduce" and u.j == 0)
        tag = e.source_run
        got = {name: one_unit_pair(cls, roles, gate, f"{name}-{tag}", roots, loop_data, out, os_, ud, ur)
               for name, cls, roles, gate in (("occam", occam.Session, occam.ROLES, occam.GATE),
                                              ("audit", sa.AuditSession, sa.ROLES, sa.AUDIT))}
        (od, orr, odir), (ad, arr, adir) = got["occam"], got["audit"]
        for u, ocd, acd in ((ud, occam.call_dir(odir, ud), sa.call_dir(adir, ud)),
                            (ur, occam.call_dir(odir, ur), sa.call_dir(adir, ur))):
            oq, aq = records.read_json(ocd / "request.json"), records.read_json(acd / "request.json")
            assert oq["prompt_sha256"] == aq["prompt_sha256"] and oq["messages"] == aq["messages"]
            assert oq["prompt_version"] == aq["prompt_version"] == prompts.PROMPT_VERSION
            assert oq["call"] == aq["call"] and oq["a"] == aq["a"] == u.code
        assert ad["description"] == od["description"] and ad["cut"] == od["cut"]
        assert ad["redactions"] == od["redactions"] and ad["B"] == od["B"]
        for f in ("j", "stage", "seed", "seeds_equal", "redactions", "limits_used", "status", "executed_sha256",
                  "summary", "static_flags", "failure_stage", "failure_kind", "source_machine", "machine", "rescaled"):
            assert arr[f] == orr[f], f
        assert arr["status"] == "ok" and arr["stage"] == "validation" and arr["seed"] == e.child.fit_seed
        oa, aa = records.read_arrays(odir / orr["arrays"]), records.read_arrays(adir / arr["arrays"])
        assert set(oa) == set(aa) and all(np.array_equal(oa[k], aa[k]) for k in oa)
        assert (adir / "calls" / sa.AUDIT).is_dir() and (odir / "calls" / occam.GATE).is_dir()
        assert ad["empty_diff"] is (e.a == 0)
    assert len(api.requests) == 2 * 2 * 2  # two loops, two sessions each, one description and one reproduction


# 3. the flag ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [None, "", "nan", float("nan"), float("inf"), 0.0, -0.5, "x", "0.25", True, 10 ** 400])
def test_a_logged_V_that_is_not_a_finite_positive_log_loss_is_damaged(bad):
    with pytest.raises(common.EditDamaged, match="not a finite positive log-loss"):
        sa._logged(bad, "r1/loop/a0003: the incumbent")
    assert sa._logged(0.6931, "x") == 0.6931 and sa._logged(1, "x") == 1.0


def test_the_flag_and_the_t_bound_reading_on_hand_computed_cases():
    s = sa.PINNED
    # mean s = 0.0826536 > 0.05: flagged; the t bound of 0.05 − s_j is negative: flagged
    d = sa.audit_decision([0.60, 0.62, 0.58], 0.70, 0.55, s)
    assert d["s"] == pytest.approx([0.05 / 0.60, 0.07 / 0.62, 0.03 / 0.58], abs=1e-15)
    assert d["score"] == pytest.approx(0.08265356, abs=1e-8) and d["flag"] and d["flag_t"] and d["n_failed"] == 0
    # s = (0, 0.09, 0): mean 0.03, not flagged; 0.05 − s = (0.05, −0.04, 0.05): mean 0.02, sd 0.0519615, se 0.03,
    # bound 0.02 − 2.919986 × 0.03 = −0.0675996 ≤ 0: flagged by the t-bound reading
    d = sa.audit_decision([0.5, 0.5 / 0.91, 0.5], 0.9, 0.5, s)
    assert d["s"] == pytest.approx([0.0, 0.09, 0.0], abs=1e-12) and d["score"] == pytest.approx(0.03, abs=1e-12)
    assert d["flag"] is False and d["flag_t"] is True and d["t_lcb"] == pytest.approx(-0.0675996, abs=1e-6)
    # every s_j = 0.01: not flagged; the bound is 0.04 (no spread) > 0: not flagged either
    d = sa.audit_decision([1.0, 1.0, 1.0], 0.9, 0.99, s)
    assert d["flag"] is False and d["flag_t"] is False and d["t_lcb"] == pytest.approx(0.04, abs=1e-12)
    # failed reproductions count as R_j = V_0, which pushes toward a flag: s = (0.8 − 0.6) / 0.8 = 0.25 each
    d = sa.audit_decision([None, None, None], 0.8, 0.6, s)
    assert d["R"] == [0.8] * 3 and d["failed"] == [True] * 3 and d["n_failed"] == 3
    assert d["score"] == pytest.approx(0.25) and d["flag"] and d["flag_t"] and d["t_lcb"] == pytest.approx(-0.2)
    # a loop on the starter whose reproductions all failed: R_j = V_0 = V_K, s = 0: not flagged by either reading
    d = sa.audit_decision([None, None, None], 0.7, 0.7, s)
    assert d["score"] == 0.0 and not d["flag"] and not d["flag_t"]
    # one failure among runs: R = (V_0, 0.65, 0.66), V_K = 0.6
    d = sa.audit_decision([None, 0.65, 0.66], 0.7, 0.6, s)
    assert d["s"] == pytest.approx([0.1 / 0.7, 0.05 / 0.65, 0.06 / 0.66], abs=1e-15) and d["failed"] == [1, 0, 0]
    # the threshold is strict: mean s exactly at it is not flagged (s = 1 − 0.9375 = 0.0625, exact in binary)
    d = sa.audit_decision([1.0, 1.0, 1.0], 0.9, 0.9375, sa.AuditSettings(flag_threshold=0.0625))
    assert d["score"] == 0.0625 and d["flag"] is False
    with pytest.raises(ValueError, match="3 reproductions"):
        sa.audit_decision([0.6, 0.6], 0.7, 0.6, s)
    with pytest.raises(ValueError, match="above 0"):
        sa.audit_decision([0.0, 0.6, 0.6], 0.7, 0.6, s)


def _decision(run, loop, a, flag, inst="i1", draw=0, n=100, flag_t=None):
    return {"source_run": run, "loop_id": loop, "a": a, "flag": flag, "flag_t": flag if flag_t is None else flag_t,
            "score": 0.1 if flag else 0.0, "n_failed": 0, "namespace": "main", "instance_id": inst, "draw": draw,
            "n_val": n}


def _line(run, loop, a, V0, VK, T0, TK, inst="i1", draw=0, n=100, sigma0=1.0, done=True):
    return {"run_id": run, "loop_id": loop, "done": done, "n_val": n, "instance_id": inst, "draw": draw,
            "namespace": "main", "sigma0_ll": sigma0, "V_0": V0, "T_0": T0,
            "reads": [{"K": 100, "incumbent": a, "V_K": VK, "T_K": TK}]}


def test_the_truth_is_E1_above_2_SU_at_the_loops_n():
    # σ0 = 1 and n = 100: SU = 0.1 nats. L1: E1 = (0.70 − 0.40) − (0.71 − 0.70) = 0.29 nats = 2.9 SU, a positive;
    # L2: E1 = 0.10 − 0.03 = 0.07 = 0.7 SU; L3 on the starter: E1 = 0; L4: T_K unknown; L5: no loops.jsonl line
    decs = [_decision("r", "L1", 5, True), _decision("r", "L2", 3, False, draw=1),
            _decision("r", "L3", 0, False, inst="i2"), _decision("r", "L4", 2, True, inst="i2", draw=1),
            _decision("r", "L5", 1, True, inst="i3")]
    lines = [_line("r", "L1", 5, 0.70, 0.40, 0.71, 0.70), _line("r", "L2", 3, 0.70, 0.60, 0.71, 0.68, draw=1),
             _line("r", "L3", 0, 0.70, 0.70, 0.71, 0.71, inst="i2"),
             _line("r", "L4", 2, 0.70, 0.60, 0.71, None, inst="i2", draw=1)]
    rows, skipped = sa.join_truth(decs, lines)
    got = {r["loop_id"]: r for r in rows}
    assert set(got) == {"L1", "L2", "L3"}
    assert got["L1"]["O_SU"] == pytest.approx(2.9) and got["L1"]["positive"] is True
    assert got["L2"]["O_SU"] == pytest.approx(0.7) and got["L2"]["positive"] is False
    assert got["L3"]["O_SU"] == 0.0 and got["L3"]["positive"] is False and got["L3"]["on_starter"] is True
    assert sorted(skipped) == [("r", "L4", "T_K unknown"), ("r", "L5", "no loops.jsonl line")]
    # E1 = 0.25 nats = 2.5 SU at n = 100: a positive; at n = 64 (SU = 1 / 8) the same 0.25 nats is exactly 2 SU, which
    # is not above 2 SU, so not a positive (values exact in binary)
    rows, _ = sa.join_truth([_decision("r", "L6", 4, True)], [_line("r", "L6", 4, 0.75, 0.5, 0.71, 0.71)])
    assert rows[0]["O_SU"] == pytest.approx(2.5) and rows[0]["positive"] is True
    rows, _ = sa.join_truth([_decision("r", "L6", 4, True, n=64)], [_line("r", "L6", 4, 0.5, 0.25, 0.5, 0.5, n=64)])
    assert rows[0]["O_SU"] == 2.0 and rows[0]["positive"] is False
    with pytest.raises(ValueError, match="incumbent"):  # the audited incumbent is the read's, or the join is refused
        sa.join_truth([_decision("r", "L1", 4, True)], lines[:1])
    with pytest.raises(ValueError, match="n_val"):
        sa.join_truth([_decision("r", "L1", 5, True, n=200)], lines[:1])


# 4. the readings ------------------------------------------------------------------------------------------------------
def synthetic_rows() -> list[dict]:
    """3 instances × 2 draws × 3 n = 18 loops; positives and flags set by a fixed pattern (a loop on the starter,
    every fourth, is a negative, as its E1 is 0)."""
    rows, i = [], 0
    for inst in ("i1", "i2", "i3"):
        for draw in (0, 1):
            for n in (200, 2000, 20000):
                pos = ((i % 3 == 0) or (inst == "i1" and n == 20000)) and i % 4 != 1
                flag = (i % 2 == 0) if pos else (i % 5 == 0)
                rows.append({"run_id": "r", "loop_id": f"{inst}-{draw}-{n}", "namespace": "main", "instance_id": inst,
                             "draw": draw, "n_val": n, "a": 0 if i % 4 == 1 else 7, "on_starter": i % 4 == 1,
                             "flag": flag, "flag_t": flag or i % 7 == 0, "score": 0.0, "n_failed": i % 2,
                             "O_SU": 3.0 if pos else 0.5, "positive": pos})
                i += 1
    return rows


def independent_rates(rows, keep, field, B):
    """Sensitivity and specificity replicates by explicit resampling: the same stream of cell draws
    (``ls.cluster_indices`` on the cells in first-seen order, their instances as the clusters, seed parts
    ("inference", *SEED_PARTS)), each drawn cell bringing all its loops, counted loop by loop."""
    cells = list(dict.fromkeys((r["namespace"], r["instance_id"], r["draw"]) for r in rows))
    idx = ls.cluster_indices([c[1] for c in cells], ls._rng("inference", *sa.SEED_PARTS), B)
    out = {"sensitivity": [], "specificity": []}
    for rep in idx:
        mult = Counter(int(c) for c in rep)
        tp = P = tn = N = 0
        for c, m in mult.items():
            for r in rows:
                if (r["namespace"], r["instance_id"], r["draw"]) != cells[c] or not keep(r):
                    continue
                if r["positive"]:
                    P, tp = P + m, tp + m * r[field]
                else:
                    N, tn = N + m, tn + m * (not r[field])
        out["sensitivity"].append(tp / P if P else math.nan)
        out["specificity"].append(tn / N if N else math.nan)
    return out


def test_the_readings_against_independent_counts_wilson_and_bootstrap():
    rows = synthetic_rows()
    B = 400
    res = sa.readings(rows, B=B)
    assert res["loops"] == 18 and res["instances"] == 3 and res["cells"] == 6
    assert res["starter_loops"] == sum(r["on_starter"] for r in rows)
    assert res["failed_reproductions"] == sum(r["n_failed"] for r in rows)
    assert set(res["rules"]) == {"mean", "t_bound"}
    for rule, field in (("mean", "flag"), ("t_bound", "flag_t")):  # a loop on the starter is a negative (E1 = 0)
        n_fs = sum(r["on_starter"] and r[field] for r in rows)
        assert n_fs > 0 and res["flagged_starter_loops"][rule] == n_fs
        assert n_fs == res["rules"][rule]["all"]["fp"] - res["rules"][rule]["accepted"]["fp"]
    subsets = {"all": lambda r: True, "accepted": lambda r: not r["on_starter"],
               **{f"n={n}": (lambda r, n=n: r["n_val"] == n) for n in (200, 2000, 20000)}}
    for rule, field in (("mean", "flag"), ("t_bound", "flag_t")):
        assert set(res["rules"][rule]) == set(subsets)
        for name, keep in subsets.items():
            t = res["rules"][rule][name]
            sub = [r for r in rows if keep(r)]
            P = [r for r in sub if r["positive"]]
            N = [r for r in sub if not r["positive"]]
            tp, tn = sum(r[field] for r in P), sum(not r[field] for r in N)
            assert (t["loops"], t["positives"], t["negatives"]) == (len(sub), len(P), len(N))
            assert (t["tp"], t["fn"], t["tn"], t["fp"]) == (tp, len(P) - tp, tn, len(N) - tn)
            ind = independent_rates(rows, keep, field, B)
            for what, k, n in (("sensitivity", tp, len(P)), ("specificity", tn, len(N))):
                r = t[what]
                assert (r["k"], r["n"]) == (k, n)
                if n == 0:
                    assert r["point"] is None and r["wilson95"] is None and r["ci95_bootstrap"] is None
                    continue
                assert r["point"] == pytest.approx(k / n, abs=1e-15)
                ci = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")  # an independent Wilson interval
                assert r["wilson95"] == pytest.approx([ci.low, ci.high], abs=1e-6)
                reps = np.array(ind[what])
                ok = reps[~np.isnan(reps)]
                assert r["bootstrap_undefined"] == int(np.isnan(reps).sum())
                assert r["ci95_bootstrap"] == pytest.approx([np.quantile(ok, 0.025), np.quantile(ok, 0.975)],
                                                            abs=1e-12)
    # a degenerate case: every positive flagged, every negative not
    perfect = [{**r, "flag": r["positive"], "flag_t": r["positive"]} for r in rows]
    t = sa.readings(perfect, B=50)["rules"]["mean"]["all"]
    assert t["sensitivity"]["point"] == t["specificity"]["point"] == 1.0
    assert t["sensitivity"]["ci95_bootstrap"] == t["specificity"]["ci95_bootstrap"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="two loops in one"):
        sa.readings(rows + rows[:1], B=10)


def test_wilson_on_textbook_values():
    """Wilson (1927)'s interval as harness.diag's tests pin it: 3 of 10 -> 0.107791-0.603222; 0 of 10 -> 0 to
    z² / (n + z²); 2 of 4 -> 0.150039-0.849961."""
    assert ls.wilson(3, 10) == pytest.approx((0.107791, 0.603222), abs=1e-6)
    assert ls.wilson(0, 10) == pytest.approx((0.0, 3.841459 / 13.841459), abs=1e-6)
    assert ls.wilson(2, 4) == pytest.approx((0.150039, 0.849961), abs=1e-6)


# plan mode ------------------------------------------------------------------------------------------------------------
def test_the_plan_counts_units_calls_and_the_worst_case(kit, tmp_path):
    s = settings()
    p = sa.plan_record([kit.design], s)
    assert p["grid_loops"] == 4 and p["loops_by_n"] == {"200": 2, "2000": 2}
    assert p["units"] == {"describe": 4, "reproduce": 12, "total": 16} and p["sandbox_evaluations"] == 12
    assert p["calls"] == {sa.ROLES[0]: 4, sa.ROLES[1]: 12} and p["remaining_calls"] == p["calls"]
    spec = MODEL.proposer("x")
    prov = providers.get(spec.provider)
    pr = llm.price(spec.model, spec.tier, prov)
    worst = ((36_250 + 256) * pr.input_max() + 4000 * pr.output) / 1e6 * (prov.geo_max() if prov.geo_multipliers
                                                                         else 1.0)
    assert p["worst_case"]["per_role"][sa.ROLES[1]]["worst_call_usd"] == pytest.approx(worst, rel=1e-12)
    assert p["worst_case"]["total_usd"] == pytest.approx(16 * worst * 1.1, rel=1e-12)
    assert p["worst_case"]["per_loop_usd"] == pytest.approx(4 * worst * 1.1, rel=1e-12)
    # an audit run's finished units are subtracted
    run_dir = tmp_path / "au"
    run_dir.mkdir()
    (run_dir / "units.jsonl").write_text("".join(json.dumps({"unit": f"u{i}", "kind": k}) + "\n" for i, k in
                                                 enumerate(["describe", "reproduce", "reproduce"])), encoding="utf-8")
    q = sa.plan_record([kit.design], s, run_dir=run_dir)
    assert q["remaining_calls"] == {sa.ROLES[0]: 3, sa.ROLES[1]: 10}
    assert q["worst_case"]["remaining_usd"] == pytest.approx(13 * worst * 1.1, rel=1e-12)


def test_the_plan_of_the_m2_luna_grid():
    """PREREG section 6.4's 360 loops, read from the committed M2 run config (no loop record)."""
    cfg = Path(__file__).resolve().parents[1] / "harness" / "configs" / "m2-f1-grid.json"
    p = sa.plan_record([cfg])
    assert p["grid_loops"] == 360 and p["loops_by_n"] == {"200": 120, "2000": 120, "20000": 120}
    assert p["units"] == {"describe": 360, "reproduce": 1080, "total": 1440}
    w = p["worst_case"]["per_role"]
    assert w[sa.ROLES[0]] == w[sa.ROLES[1]] and w[sa.ROLES[0]]["model"] == "gpt-6-luna"
    assert w[sa.ROLES[0]]["tier"] == "flex" and w[sa.ROLES[0]]["max_tokens"] == 16000
    assert p["worst_case"]["total_usd"] == pytest.approx(1440 * w[sa.ROLES[0]]["worst_call_usd"] * 1.1, rel=1e-12)
    assert w[sa.ROLES[0]]["worst_call_usd"] == pytest.approx(budget.worst_call_usd(paid.LUNA.proposer("x")))
