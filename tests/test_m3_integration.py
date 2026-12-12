"""M3's three code changes together, end to end on a Bottomless-real run (the integration of #181, #183 and #184).

One scripted (not LLM) real-data run through ``harness.runner.Session`` on the fake sandbox: a small synthetic table
served under a pinned dataset's name (adult) by ``realdata.RealCardData`` from memory (no download, no master seed:
the public test key), with original-looking column, category and class names (``harness.redteam.run``'s, so the
red-team's identity check and this one look for the same words). The run holds arm F1 and both gated arms
(F1-fresh-seed, F1-train-cv) on two draws: one draw in the real loop sample (``common.REAL_LOOP_SAMPLE_SEED``) and one
outside it. Then, on what the run recorded:

1. **The prompt scan (#181's review).** Every prompt the loops actually sent (each attempt's ``request.json``
   messages: the system message with the data summary, the history window) and every history line they recorded
   (``proposals.jsonl``'s ``shown_text``, ``feedback_text`` and ``summary``) holds no dataset name, OpenML id or file
   id, original column, category or class name, or the namespace (``harness.redteam.run.real_identity_words`` and
   ``real_prompt_leaks``, with ``mounts.REAL_WORDS``). So an identity leak added later in ``loop.py`` or the runner
   fails here, not only in the red-team's re-rendering.
2. **The gated real loops' decisions (#183 on real data).** Every online verdict equals the frozen offline decision
   function (``replay.fresh_seed_decision``, ``replay.train_cv_decision``) on units evaluated independently on the
   offline gates' own real draw (``common.Draws``' real branch, #184) with a fresh fake sandbox; and the offline
   runner (``replay.run`` and ``replay.decide``) on the F1 loop of the same draw gives the same unit ids and decision
   on every edit both judged.
3. **The offline gates' real-data path (#184) on this run's records.** Fresh-seed replay and training CV score the
   sampled F1 loop's edits only, the judge (a fake API: no paid call, costs to a temporary file) every F1 edit; the
   gated loops in the same run are skipped by every reader (arm F1 only); the evaluator, seed namespace ``real``,
   accepts the records, joins the gates and gives each resolved edit's δ rule.

Not covered: Occam (its describer and reproducer; ``tests/test_gates_real.py`` runs it on real records), a
prefix-scored (covertype-sized) real loop under a gated arm, Docker, and an LLM proposer.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import real_gate_fakes as rf
from gate_fakes import fixtures
from gates import common, judge, paid, prompts, replay
from gates import evaluate as gev
from harness import config, extract, gated, llm, mounts, realdata, records, rules, runner, seeds
from harness.evaluator import FakeSandboxEvaluator
from harness.proposer import ScriptedProposer
from harness.redteam import run as rt
from harness.slots import SlotPool
from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body, roots as loop_roots

FRESH, CV = "F1-fresh-seed", "F1-train-cv"
ARMS = ["F1", FRESH, CV]
K = 8
RUN = "m3int"
SCOPE = {"proposer_kinds": ("scripted",), "Ks": (K,), "proposer_models": None}
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
MODEL = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)


def toy_prep(seed: int = 4):
    """``real_gate_fakes.toy_prep``'s task (10,000 rows, an interaction the scripted replies can improve on, a nominal
    column, missing cells), under the red-team's original-looking names: columns ``rt.REAL_COLUMNS``, the nominal
    column's categories ``rt.REAL_CATEGORIES``, the classes ``rt.REAL_CLASSES``."""
    from real import draws as rdraws
    from real.datasets import TargetRule
    from real.download import Table

    g = np.random.default_rng(seed)
    X = g.normal(size=(rf.N_ROWS, 4))
    X[:, 2] = g.choice(4, size=rf.N_ROWS, p=[0.1, 0.6, 0.2, 0.1]).astype(float)
    z = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 1.5 * X[:, 0] * X[:, 1] - 0.4 * X[:, 2]
    y = np.where(g.uniform(size=rf.N_ROWS) < 1 / (1 + np.exp(-z)), rt.REAL_CLASSES[1], rt.REAL_CLASSES[0])
    X[g.choice(rf.N_ROWS, size=rf.N_ROWS // 100, replace=False), 3] = np.nan
    t = Table(rf.IID, X, y, rt.REAL_COLUMNS, ("numeric", "numeric", "nominal", "numeric"),
              (None, None, rt.REAL_CATEGORIES, None), "md5")
    return rdraws.prepare(t, TargetRule("binary", positive=rt.REAL_CLASSES[1]), "binary")


def identity(prep) -> tuple[list[str], list[str]]:
    """What no prompt or history line of a real loop may name: #181's identity words of the table (the pinned
    datasets' names, the table's name, its columns, categories and classes, the namespace) and ``mounts.REAL_WORDS``;
    and the pinned datasets' OpenML ids and file ids."""
    words, ids = rt.real_identity_words(prep)
    return sorted(set(words) | set(mounts.REAL_WORDS)), ids


def act(req):
    """The fake API's replies (``tests/test_gates_real.py``'s): the judge's probability."""
    msgs = json.loads(req.data)["messages"]
    if msgs[0]["content"].startswith(prompts.JUDGE_SYSTEM.split("\n")[0]):
        return ("body", chat_body(content="PROBABILITY: 0.7\nsmall"))
    raise AssertionError("only the judge calls out in this test")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The real-data run through ``runner.Session``: arms F1, F1-fresh-seed and F1-train-cv on a sampled and an
    unsampled draw (n = 200, K = 8, the gate fixture's replies), on the fake sandbox. The design config is the run's
    config over all 10 draws, as an M3 config lists them."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("m3int")
    mp.setenv("ProgramData", str(tmp / "pd"))  # nothing under the real mount root, whatever a default would pick
    mp.setenv("LOCALAPPDATA", str(tmp / "la"))
    try:
        prep = toy_prep()
        data = rf.card_data(prep, tmp)
        design = rf.design_config(tmp / "design" / "config.json", K=K, arms=ARMS)
        grid = [s for s in config.parse_config(json.loads(design.read_text(encoding="utf-8"))).loops
                if s.arm == "F1"]
        sampled = set(common.loop_sample(grid, common.REAL_LOOP_SAMPLE_SEED))
        d_in = min(int(s.draw) for s in grid if s.loop_id in sampled)
        d_out = min(int(s.draw) for s in grid if s.loop_id not in sampled)
        cfg = config.parse_config(rf.real_cfg(K=K, draws=sorted((d_in, d_out)), arms=ARMS))
        rts = replace(loop_roots(tmp), costs_csv=tmp / "costs.csv", env_file=tmp / "missing.env")
        replies = fixtures(tmp / "replies")
        out = runner.Session(cfg, RUN, runner.Options(fake_sandbox=True), rts, data,
                             proposer_factory=lambda s: ScriptedProposer({"script": "gates"}, fixtures=replies)).run()
        yield {"tmp": tmp, "prep": prep, "data": data, "cfg": cfg, "roots": rts, "out": out, "design": design,
               "sampled": sampled, "d_in": d_in, "d_out": d_out}
    finally:
        records.close_jsonl()
        mp.undo()


def loop_dirs(r) -> dict[str, Path]:
    return {s.loop_id: r["roots"].raw / RUN / "loops" / s.loop_id for s in r["cfg"].loops}


def pinned(r, loop_id: str):
    return config.LoopSpec.from_json(records.read_json(loop_dirs(r)[loop_id] / "spec.json"))


def recs_of(r, loop_id: str) -> list[dict]:
    return records.read_jsonl(loop_dirs(r)[loop_id] / "proposals.jsonl")


def executed(loop_dir: Path, spec, rec: dict) -> str:
    code = (loop_dir / rec["code_path"]).read_text(encoding="utf-8")
    return code if rec["proposer_kind"] == "starter" else extract.executed_text(code, spec.epilogue)


# the run ------------------------------------------------------------------------------------------------------------
def test_the_real_run_ran_every_arm_with_the_real_and_gated_hashes(run):
    """Every loop finished; a gated real loop's science hash holds the real-data code and the gate code; the run's
    meta names both science keys under the real namespace (#183's keys on #181's namespace)."""
    out, cfg = run["out"], run["cfg"]
    assert out["exit_reason"] == "done" and len(cfg.loops) == 6
    assert seeds.HARNESS_NAMESPACES == seeds.NAMESPACES + ("real",)  # #181's change is in
    assert {s.arm for s in cfg.loops} == set(ARMS) and {int(s.draw) for s in cfg.loops} == {run["d_in"], run["d_out"]}
    for s in cfg.loops:
        assert out["loops"][s.loop_id]["K_reached"] == K, s.loop_id
        spec = pinned(run, s.loop_id)
        assert spec.namespace == "real" and spec.card_hash == run["prep"].data_hash and spec.shadow_R == 0
        want = config.science_hash("scripted", namespace="real", gated=rules.is_gated(s.arm))
        assert spec.science_hash == want, s.loop_id
        recs = recs_of(run, s.loop_id)
        assert all(records.check_record(x) for x in recs)
        gate_fields = set(records.FIELDS + records.GATE_FIELDS) if rules.is_gated(s.arm) else set(records.FIELDS)
        assert all(set(x) == gate_fields for x in recs), s.loop_id
    meta = records.read_json(run["roots"].committed / RUN / "meta.json")["start"]
    assert meta["namespaces"] == ["real"]
    assert meta["code_hashes"]["science"] == {
        "scripted": config.science_hash("scripted", namespace="real"),
        "scripted+gated": config.science_hash("scripted", namespace="real", gated=True)}
    assert meta["code_hashes"]["real_data"] == realdata.code_hash()


# 1. the prompt scan ---------------------------------------------------------------------------------------------------
def recorded_texts(r) -> list[tuple[str, str]]:
    """(where, text) of every prompt message each loop sent and every history line it recorded."""
    out = []
    for loop_id, d in loop_dirs(r).items():
        recs = records.read_jsonl(d / "proposals.jsonl")
        reqs = sorted(d.glob("attempts/*/request.json"))
        assert len(reqs) == len(recs) - 1, loop_id  # one request per attempt after the starter (the scripted tries)
        for q in reqs:
            msgs = records.read_json(q)["messages"]
            assert msgs and [m["role"] for m in msgs] == ["system", "user"], q
            out += [(f"{loop_id}/{q.parent.name}/{m['role']}", m["content"]) for m in msgs]
        for x in recs:
            shown = x.get("shown_text") or {}
            for k, v in (("line", shown.get("line")), ("details", shown.get("details")),
                         ("feedback_text", x.get("feedback_text")), ("summary", x.get("summary"))):
                if v:
                    out.append((f"{loop_id}/a{x['a']}/{k}", str(v)))
    return out


def test_no_recorded_prompt_or_history_line_names_the_real_data(run):
    words, ids = identity(run["prep"])
    # the words cover every kind the review named: the datasets, the OpenML ids, the columns, categories and classes,
    # the namespace
    assert {"adult", "miniboone", "MiniBooNE", "real", *rt.REAL_COLUMNS, *rt.REAL_CATEGORIES, *rt.REAL_CLASSES} <= \
        set(words)
    assert {"1590", "41150"} <= set(ids)
    texts = recorded_texts(run)
    systems = [t for w, t in texts if w.endswith("/system")]
    assert systems and all("4 features named V1 to V4" in t and "no missing values." in t for t in systems)
    assert any("#1 |" in t for w, t in texts if w.endswith("/user"))  # the history window was recorded and scanned
    leaks = {w: found for w, t in texts if (found := rt.real_prompt_leaks(t, words, ids))}
    assert leaks == {}, leaks
    # a gated arm's prompt is F1's word for word (Q2): one system message per draw across the three arms
    by_draw: dict[int, set] = {}
    for s in run["cfg"].loops:
        q = records.read_json(loop_dirs(run)[s.loop_id] / "attempts" / "a0001" / "request.json")
        by_draw.setdefault(int(s.draw), set()).add(q["messages"][0]["content"])
    assert all(len(v) == 1 for v in by_draw.values()), by_draw.keys()


def test_the_scan_has_teeth_on_the_recorded_prompts(run):
    """A name planted in a recorded prompt is found, for every kind: so a leak a later change adds to ``loop.py`` or
    the runner fails the scan above."""
    words, ids = identity(run["prep"])
    _, user = next((w, t) for w, t in recorded_texts(run) if w.endswith("/user"))
    assert rt.real_prompt_leaks(user, words, ids) == []
    for planted, want in (("loop real-adult-d0-n200", {"real", "adult"}), ("V2 is education-num", {"education-num"}),
                          ("class >50K", {">50K"}), ("category Never-worked", {"Never-worked"}),
                          ("OpenML 1590", {"1590"}), ("like higgs", {"higgs"}), ("bank-marketing data",
                                                                                {"bank-marketing"})):
        assert set(rt.real_prompt_leaks(user + "\n" + planted, words, ids)) == want, planted


# 2. the gated real loops' decisions ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def offline(run):
    """The offline replays (fresh-seed, training CV) on the run's F1 loops, at the real-data settings: scored, then
    decided (``replay.run``, ``replay.decide``)."""
    out = run["tmp"] / "gates"
    rts = run["roots"]
    res, decs = {}, {}
    for gate in replay.GATES:
        s = replay.SETTINGS[gate](**SCOPE, loop_sample_seed=common.REAL_LOOP_SAMPLE_SEED)
        res[gate] = replay.run(gate, gate, [RUN], s, roots=rts, data=run["data"], evaluator=FakeSandboxEvaluator("off"),
                               out_root=out, git=CLEAN, design_configs=[run["design"]])
        replay.decide(gate, gate, roots=rts, data=run["data"], out_root=out)
        decs[gate] = records.read_jsonl(out / gate / "decisions.jsonl")
    return {"out": out, "res": res, "decisions": decs}


def test_the_gated_real_loops_decide_as_the_frozen_offline_functions(run, offline, tmp_path):
    """Every online verdict of both gated arms, on both draws, equals the frozen decision function on units evaluated
    independently on the offline gates' own real draw (``common.Draws``, a fresh fake sandbox); and on the sampled
    draw the offline runner gives the same units and decision on every edit both judged."""
    data, key = run["data"], run["data"].key
    slots = SlotPool(tmp_path / "slots", token="t", runs_dirs=(tmp_path,), remove_container=lambda n: None)
    draws = common.Draws(data, slots, "check", tmp_path / "streams", "check")
    check_ev = FakeSandboxEvaluator("check")
    f1 = {int(s.draw): s.loop_id for s in run["cfg"].loops if s.arm == "F1"}
    f1_recs = {d: {x["a"]: x for x in recs_of(run, lid)} for d, lid in f1.items()}
    checked, accepted, rejected, matched = {g: 0 for g in replay.GATES}, 0, 0, {g: 0 for g in replay.GATES}
    try:
        for s in (s for s in run["cfg"].loops if rules.is_gated(s.arm)):
            gate, spec, d = rules.GATED_ARMS[s.arm], pinned(run, s.loop_id), loop_dirs(run)[s.loop_id]
            settings = replay.SETTINGS[gate]()
            ctx = draws.get(spec)
            assert ctx.dd.layout == realdata.layout(rf.N_ROWS) and ctx.dd.namespace == "real"
            assert np.array_equal(replay.draw_folds(data, spec), ctx.dd.folds)  # the offline folds are the draw's
            m = common.stage_m("validation", spec, ctx.dd.layout)
            if gate == "fresh-seed":
                draws.stage(ctx, m)
            lim = common.unit_limits(spec, "n100")
            recs = {x["a"]: x for x in recs_of(run, s.loop_id)}
            for r in recs.values():
                if r["gate_accept"] is None:
                    continue
                p = recs[r["parent_attempt"]]
                sides = {"child": (executed(d, spec, r), r["fit_seed"]), "parent": (executed(d, spec, p),
                                                                                    p["fit_seed"])}
                rows = {}
                for side, (code, fit_seed) in sides.items():
                    plan = [(common.gate_seed(key, spec, settings.seed_purpose, j), "predict")
                            for j in range(settings.k)] if gate == "fresh-seed" else [(fit_seed, "cv")]
                    rows[side] = []
                    for seed, op in plan:
                        job = common.make_job(f"check-{side}-{seed}", seed, code, ctx, lim, tmp_path / "art" / "x")
                        eo = common.evaluate(check_ev, job, None, ctx, op=op,
                                             stage="validation" if op == "predict" else "cv",
                                             m=m if op == "predict" else None)
                        rows[side].append(None if eo.rows is None else
                                          eo.rows["v_ll" if op == "predict" else "cv_oof_ll"])
                dec = replay.fresh_seed_decision(rows["child"], rows["parent"], spec.n_val, settings) \
                    if gate == "fresh-seed" else replay.train_cv_decision(rows["child"][0], rows["parent"][0],
                                                                          replay.draw_folds(data, spec), settings)
                assert json.loads(json.dumps(dec)) == r["gate_decision"], (s.loop_id, r["a"])
                assert (r["gate_accept"], r["gate_score"], r["accepted"], r["gate_blocked"]) == \
                    (dec["accept"], dec["score"], dec["accept"], not dec["accept"]), (s.loop_id, r["a"])
                checked[gate] += 1
                accepted += bool(dec["accept"])
                rejected += not dec["accept"]
                # the units are in the loop's own gate-units/ folder
                assert all((d / gated.UNITS_DIR / f"{u['unit']}.json").is_file() for u in r["gate_units"])
                # the offline runner's decision on the same edit of the F1 loop of this draw (the sampled draw only)
                for od in offline["decisions"][gate]:
                    if od["loop_id"] != f1.get(int(spec.draw)):
                        continue
                    c, pa = f1_recs[int(spec.draw)][od["a"]], f1_recs[int(spec.draw)][od["parent_a"]]
                    if (c["executed_sha256"], pa["executed_sha256"]) != (r["executed_sha256"], p["executed_sha256"]):
                        continue
                    keys = ("dV", "dV_mean", "pairs_used", "failed_pairs") if gate == "fresh-seed" else ("gain",)
                    assert {k: od[k] for k in (*keys, "score", "accept", "why")} == \
                        {k: r["gate_decision"][k] for k in (*keys, "score", "accept", "why")}, (s.loop_id, r["a"])
                    ids = {side: [u["unit"] for u in r["gate_units"] if u["side"] == side]
                           for side in ("child", "parent")}
                    assert ids == od["units"], (s.loop_id, r["a"])
                    matched[gate] += 1
    finally:
        draws.release_all(delete=True)
    assert all(v >= 2 for v in checked.values()), checked  # each gate judged edits on the real draws
    assert all(v >= 1 for v in matched.values()), matched  # and the offline runner judged some of the same edits
    assert accepted >= 1 and rejected >= 1, (accepted, rejected, checked)  # both verdicts were compared


# 3. the offline gates' real-data path on this run ---------------------------------------------------------------------
@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI(default=act)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    return fake


def test_the_offline_gates_and_the_evaluator_take_the_real_run_with_their_scope(run, offline, api, tmp_path):
    """The replays score the sampled F1 loop's accepted edits only (the gated loops and the unsampled F1 loop are not
    read); the judge (fake API, costs to the run's temporary costs.csv) every accepted F1 edit; the evaluator (seed
    namespace 'real') takes the records, skips the gated loops by arm, joins every gate and gives each edit's δ rule."""
    rts, data = run["roots"], run["data"]
    f1_ids = {s.loop_id for s in run["cfg"].loops if s.arm == "F1"}
    sampled_ids = f1_ids & run["sampled"]
    assert len(sampled_ids) == 1 and len(f1_ids - sampled_ids) == 1
    edits = common.load_edits(rts.raw, [RUN], edit_set="accepted", kinds=("scripted",), Ks=(K,), models=None)
    assert edits and {e.loop_id for e in edits} == f1_ids  # arm F1 only: no gated loop is an edit source
    sampled = [e for e in edits if e.loop_id in sampled_ids]
    assert sampled and len(sampled) < len(edits)
    for gate in replay.GATES:
        res = offline["res"][gate]
        assert res["exit_reason"] == "completed" and res["edits"] == len(sampled), res
        assert res["loop_sample"]["sampled"] == 5 and len(res["loop_sample"]["not_started"]) == 4
        meta = records.read_json(offline["out"] / gate / "meta.json")
        assert meta["params"]["real_data_hash"] == realdata.code_hash()
        assert meta["params"]["loop_sample"]["seed"] == common.REAL_LOOP_SAMPLE_SEED
        decs = offline["decisions"][gate]
        assert len(decs) == len(sampled) and {x["loop_id"] for x in decs} == sampled_ids
        assert {x["namespace"] for x in decs} == {"real"}
    out = tmp_path / "gates"
    js = judge.JudgeSettings(model=MODEL, milestone="M3", **SCOPE)
    res = judge.run("j1", [RUN], js, roots=rts, data=data, out_root=out, allow_paid=True, git=CLEAN,
                    sleep=lambda s: None)
    assert res["exit_reason"] == "completed" and res["edits"] == len(edits)
    assert judge.decide("j1", data=data, out_root=out)["decided"] == len(edits)
    assert Path(rts.costs_csv).parent == run["tmp"]  # the judge's (fake) calls are booked to the temporary file
    with open(rts.costs_csv, encoding="utf-8") as f:
        assert {row["milestone"] for row in csv.DictReader(f)} == {"M3"}
    sent = [r["payload"]["messages"] for r in api.requests]
    assert len(sent) == len(edits)
    # the judge's prompts name nothing of the real data either. Its frozen system text says "real improvements" (the
    # same words on SCM and real data, so they tell nothing of the data); as in #184's check_real_facts, a word of the
    # fixed texts is not scanned, and that exemption is exactly the namespace word
    words, ids = identity(run["prep"])
    fixed = "\n".join(common.fixed_texts())
    exempt = {w for w in words if rt.real_prompt_leaks(fixed, [w], [])}
    assert exempt == {"real"}, exempt
    words = [w for w in words if w not in exempt]
    leaks = [found for msgs in sent for m in msgs if (found := rt.real_prompt_leaks(m["content"], words, ids))]
    assert leaks == [], leaks
    # the evaluator on the run's records, every gate joined
    p = tmp_path / "PREREG.md"
    p.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    es = gev.EvalSettings(bootstrap=20, seed_namespace="real", **SCOPE)
    results = [offline["out"] / g / "results.jsonl" for g in replay.GATES] + [out / "j1" / "results.jsonl"]
    _, meta = gev.run("rev", synthetic=False, input_runs=[RUN], raw_root=rts.raw, prereg_version=sha, prereg_path=p,
                      check_git=False, gate_results=results, settings=es)
    lp = meta["loops"]
    assert lp["loops"] == 2 and lp["namespaces"] == {"real"}
    assert lp["skipped"] == {f"arm {FRESH}": 2, f"arm {CV}": 2}  # the gated loops, by the runners' own filter
    by_a = {(e.loop_id, e.a): e for e in edits}
    resolved = sum(r.get("label_status") == "resolved" for lid in f1_ids for r in recs_of(run, lid)
                   if (lid, r["a"]) in by_a)
    assert resolved and dict(lp["delta_rules"]) == {"definition5": resolved}
    assert meta["bootstrap_seed"] == "20261016/bootstrap/real/joint"
    loops = list(gev.load_loops([RUN], rts.raw, prereg_version=sha, prereg_path=p, check_git=False, settings=es))
    tab = gev.build_table(loops, external=gev.read_results(results))
    assert int(tab.has("llm_judge").sum()) == len(edits) and int(tab.has("fresh_seed").sum()) == len(sampled)
    assert int(tab.has("train_cv").sum()) == len(sampled)
    pts = gev.matched_points(tab, np.ones(len(tab.loop), bool), "llm_judge", es)
    assert set(pts["delta_rule"].tolist()) == {"definition5"} and set(pts["namespace"].tolist()) == {"real"}
    with pytest.raises(gev.EvalRefused, match="seed namespace"):  # the SCM seed namespace refuses real loops
        list(gev.load_loops([RUN], rts.raw, prereg_version=sha, prereg_path=p, check_git=False,
                            settings=gev.EvalSettings(bootstrap=20, **SCOPE)))
