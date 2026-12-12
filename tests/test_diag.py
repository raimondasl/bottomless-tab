"""The proposer diagnostic (harness/diag.py; exploratory): its sample, the (B) lines, the loop's own failure kinds
for the same replies, resume without paying twice, a costs.csv row per call (never two), the ledger every paid
guard counts, the API conditions, the paid-run refusals, and the summary's statistics on hand-worked examples.

The source runs are finished scripted loops on the public test key (``LoopKit``: the e2e replies, and every fixture
reply once) whose request.json files carry the pilot's llm call parameters. ``urlopen`` is a ``FakeAPI`` that answers
every variant with the reply the source attempt got for the same user message, so each variant should reproduce the
loop's own outcomes on the fake sandbox. No key, master seed, Docker or network is used.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from bottomless.seeds import REPO_ROOT
from harness import budget, config, diag, llm, prompt, providers, records, rules, runner
from harness.evaluator import EvalResult, FakeSandboxEvaluator, _behaviour, stage_rows
from loop_fakes import (DS_MODEL, FAKE_KEY, HAIKU, Crash, FakeAPI, LoopKit, bypass_sandbox_gates, chat_body,
                        messages_body, responses_body, stand_in_host)

DS41, MIMO, GLM, LUNA = providers.DEEPSEEK41, providers.MIMO, providers.GLM, providers.GPT_LUNA
ROUND2 = ("v5", "v6", "v7", "v8")
ROUND3 = ("v4s", "v5s", "v7s", "v8s")

RUN = "diag-t1"
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
DS_CALL = {"provider": "deepinfra", "model": DS_MODEL, "tier": "default", "reasoning_effort": "medium",
           "max_tokens": 16000, "temperature": None, "expected_models": [DS_MODEL]}
TB = "Traceback (most recent call last):\n  File \"/work/train.py\", line 9, in fit\n    model.fit(X, y)\n"
SITE = "/usr/local/lib/python3.12/site-packages"
PILOT_ERRORS = {  # last lines of pilot stderr.txt files (results/raw/loops/pilot-f1-20261006)
    "TypeError: XGBClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'": "library_api",
    "TypeError: cv() got an unexpected keyword argument 'early_stopping_rounds'": "library_api",
    "TypeError: XGBClassifier.fit() got an unexpected keyword argument 'callbacks'": "library_api",
    "ImportError: cannot import name 'EarlyStopping' from 'xgboost' (/usr/local/lib/python3.12/site-packages/"
    "xgboost/__init__.py)": "library_api",
    # pool-000 a0039, pool-003 a0011 and a0012, pool-029 a0051 (early_stopping_rounds without an eval_set)
    f'  File "{SITE}/xgboost/callback.py", line 460, in after_iteration\n    raise ValueError(msg)\n'
    "ValueError: Must have at least 1 validation dataset for early stopping.": "library_api",
    # pool-029 a0038
    f'  File "{SITE}/lightgbm/sklearn.py", line 561, in _validate_eval_set_Xy\n    raise ValueError("You must ...")\n'
    "ValueError: You must specify eval_X and eval_y, not just one of them.": "library_api",
    # pool-007 a0030: an argument xgboost never had, raised inside xgboost
    f'  File "{SITE}/xgboost/core.py", line 569, in inner_f\n    return func(**kwargs)\n'
    "           ^^^^^^^^^^^^^^\nTypeError: Booster.predict() got an unexpected keyword argument 'margin'":
        "library_api",
    "NameError: name 'max_rounds' is not defined": "train_error_other",
    "ValueError: a cannot be empty unless no samples are taken": "train_error_other",
    # pool-000 a0010: raised inside scikit-learn, not an xgboost/lightgbm API
    f'  File "{SITE}/sklearn/utils/_param_validation.py", line 98, in validate_parameter_constraints\n'
    "    raise InvalidParameterError(\nsklearn.utils._param_validation.InvalidParameterError: The 'random_state' "
    "parameter of train_test_split must be an int in the range [0, 4294967295]": "train_error_other",
}


def source_kit(tmp_path_factory, loop_data, name: str, over: dict):
    """A finished scripted loop whose requests carry the pilot's call parameters; ``replies`` maps each attempt's
    user message to the reply it got. Its system messages are rendered as the pilot's were, without the speed line
    (the loop template has it from 2026-10-08; the diagnostic re-sends prompts recorded before that)."""
    kit = LoopKit(tmp_path_factory.mktemp(name), loop_data, over)
    with pytest.MonkeyPatch.context() as mp:
        assert prompt.SYSTEM_TEMPLATE.count("{speed_line}\n") == 1
        mp.setattr(prompt, "SYSTEM_TEMPLATE", prompt.SYSTEM_TEMPLATE.replace("{speed_line}\n", ""))
        kit.loop().run()
    kit.replies = {}
    for ad in sorted(kit.loop_dir().glob("attempts/a*")):
        if not (ad / "request.json").is_file():
            continue
        req = records.read_json(ad / "request.json")
        req["parameters"] = {"kind": "llm", "call": dict(DS_CALL)}
        records.write_json(ad / "request.json", req, kit.loop_dir() / "tmp")
        resp = records.read_json(ad / f"response-{req['try']}.json")
        user = req["messages"][1]["content"]
        assert user not in kit.replies
        kit.replies[user] = (resp["content"], resp["finish_reason"])
    records.close_jsonl()
    return kit


@pytest.fixture(scope="module")
def source(tmp_path_factory, loop_data):
    return source_kit(tmp_path_factory, loop_data, "diag_source", {"K": 6, "max_attempts": 12})


@pytest.fixture(scope="module")
def source_all(tmp_path_factory, loop_data):
    """Every fixture reply once (the dry-run script): each reply, train and predict failure kind."""
    return source_kit(tmp_path_factory, loop_data, "diag_source_all",
                      {"K": 6, "max_attempts": 18,
                       "proposer": {"label": "fake", "kind": "scripted", "params": {"script": "default"}}})


def fake_api(monkeypatch, kit) -> FakeAPI:
    """Every request answered with the source attempt's reply (Chat Completions, the Responses API or Anthropic's
    Messages API)."""
    def answer(req):
        payload = json.loads(req.data)
        content, finish = kit.replies[(payload.get("messages") or payload.get("input"))[-1]["content"]]
        if req.full_url.endswith("/v1/messages"):
            return ("body", messages_body(text=content, model=payload["model"],
                                          stop="end_turn" if finish == "stop" else "max_tokens"))
        if "input" in payload:
            return ("body", responses_body(text=content, model=payload["model"], tier=payload["service_tier"],
                                           status="completed" if finish == "stop" else "incomplete",
                                           reason=None if finish == "stop" else "max_output_tokens"))
        return ("body", chat_body(content=content, finish=finish, model=payload["model"]))

    fake = FakeAPI(default=answer)
    fake.answer = answer
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, FAKE_KEY)
    bypass_sandbox_gates(monkeypatch.setattr)
    return fake


@pytest.fixture
def api(monkeypatch, source) -> FakeAPI:
    return fake_api(monkeypatch, source)


def droots(tmp: Path, kit, host: str = "n100") -> diag.Roots:
    """The diagnostic's roots under ``tmp``, with a stand-in host for the machine check (the source loops are N100
    loops, so the check passes on any machine the tests run on; ``host="h285"`` makes it refuse)."""
    (tmp / "runs").mkdir(parents=True, exist_ok=True)
    return diag.Roots(out=tmp / "out", raw=tmp / "raw", source=kit.roots.raw, loops_raw=tmp / "loops",
                      costs_csv=tmp / "costs.csv", env_file=tmp / "missing.env", redteam=tmp / "redteam",
                      local=tmp / "LOCAL", runs_dirs=(tmp / "runs",), disk_floor_gb=0.0, host=stand_in_host(host))


def run(tmp: Path, kit, *args, variants: str | None = "v0", per_loop: int = 4, git=CLEAN, fault=None,
        run_id: str = RUN, host: str = "n100") -> int:
    """A session of the diagnostic on the fakes (``variants=None``: no --variants, the run's default)."""
    return diag.main(["run", "--run-id", run_id, "--source-run", kit.run_id, "--per-loop", str(per_loop),
                      *(["--variants", variants] if variants is not None else []), "--calls-in-flight", "1", *args],
                     roots=droots(tmp, kit, host), git_state=lambda: dict(git), data=kit.data,
                     evaluator_factory=FakeSandboxEvaluator, fault=fault, sleep=lambda s: None)


def units(tmp: Path, run_id: str = RUN) -> list[dict]:
    return records.read_jsonl(tmp / "out" / run_id / "units.jsonl")


def rows(tmp: Path) -> list[dict]:
    return llm.csv_rows(tmp / "costs.csv")


def spend(tmp: Path) -> budget.Spend:
    return budget.spend_summary(tmp / "loops", "M1", tmp / "costs.csv")


def crash_at(point: str, n: int = 1):
    """A hard kill at the n-th time ``point`` is reached."""
    seen = []

    def fault(p: str, key: str) -> None:
        if p == point:
            seen.append(key)
            if len(seen) == n:
                raise Crash(f"{p} {key}")
    return fault


# the sample and the (B) lines -------------------------------------------------------------------------------------
def test_the_sample_is_deterministic_spread_and_keeps_the_original_outcomes(source):
    s1, m1, specs = diag.build_sample(source.roots.raw, source.run_id, 4)
    s2, m2, _ = diag.build_sample(source.roots.raw, source.run_id, 4)
    assert s1 == s2 and m1 == m2 and list(specs) == [source.spec.loop_id]
    recs = {r["a"]: r for r in source.records()}
    cands = [a for a in sorted(recs) if a >= 1]
    assert [p["a"] for p in s1] == [cands[i] for i in diag.spread(len(cands), 4)]
    assert [p["rank"] for p in s1] == [0, 1, 2, 3]
    for p in s1:
        r = recs[p["a"]]
        assert p["orig"]["status"] == r["status"] and p["orig"]["failure_kind"] == r.get("failure_kind")
        assert p["parent"]["V_ll"] == recs[r["parent_attempt"]]["V_ll"] and p["fit_seed"] == r["fit_seed"]
        assert p["params"]["model"] == DS_MODEL and p["b_refused"] is None
        assert p["prompt_bytes"] == r["prompt_bytes"]
    assert diag.spread(10, 4) == [1, 3, 6, 8] and diag.spread(3, 5) == [0, 1, 2] and diag.spread(0, 3) == []
    assert diag.interleave([[1, 2, 3], [4], [5, 6]]) == [1, 4, 5, 2, 6, 3]  # any prefix covers every loop
    # v4's prompts first, spread over the loop's sampled prompts (not its first two)
    f2, _, _ = diag.build_sample(source.roots.raw, source.run_id, 4, frontier=2)
    assert [p["a"] for p in f2] == [s1[i]["a"] for i in (1, 3, 0, 2)] and [p["rank"] for p in f2] == [0, 1, 2, 3]
    # v4 only on the first --frontier-prompts prompts; v1 never on a prompt refused for the (B) lines
    s1[1] = {**s1[1], "b_refused": "anchor missing"}
    us = diag.units_of(s1, ["v0", "v1", "v4"], 2)
    assert [u.key for u in us if u.v.id == "v4"] == [f"v4/{p['id']}" for p in s1[:2]]
    assert [u.p["id"] for u in us if u.v.id == "v1"] == [p["id"] for p in s1 if p is not s1[1]]


def test_v4s_prompts_span_each_loops_attempts():
    # the defaults: 4 loops of 10 sampled prompts, v4 on 20: every other prompt of each loop, not its first five
    loops = [[f"L{j}a{i}" for i in range(10)] for j in range(4)]
    order = diag.sample_order(loops, 20)
    assert sorted(order) == sorted(x for g in loops for x in g)
    first = order[:20]
    assert first[:4] == ["L0a1", "L1a1", "L2a1", "L3a1"]
    for j in range(4):
        assert [x for x in first if x.startswith(f"L{j}")] == [f"L{j}a{i}" for i in (1, 3, 5, 7, 9)]
    # a share that does not divide evenly goes round-robin, each loop's part still spread over it
    assert diag.sample_order([list(range(10)), list(range(10, 20)), list(range(20, 30))], 4)[:4] == [2, 15, 25, 7]
    assert diag.sample_order([[0, 1, 2], [3]], 0) == [0, 3, 1, 2] == diag.interleave([[0, 1, 2], [3]])
    assert diag.sample_order([[0, 1], [2]], 9) == [0, 2, 1]


def test_the_b_lines_go_exactly_after_their_bullets(source):
    system = records.read_json(next(source.loop_dir().glob("attempts/a0001/request.json")))["messages"][0]["content"]
    out = diag.insert_b(system)
    a1, a2 = diag.B_ANCHOR_1, diag.B_ANCHOR_2
    assert out == system.replace(a1, a1 + diag.B_LINE_1 + "\n").replace(a2, a2 + diag.B_LINE_2 + "\n")
    lines = out.split("\n")
    i1 = lines.index(diag.B_LINE_1.split("\n")[0])
    i2 = lines.index(diag.B_LINE_2.split("\n")[0])
    assert lines[i1 - 1].endswith("xgboost 3.4.1 (CPU).") and lines[i2 - 1].endswith("may be at most 256 MB.")
    assert lines[i2 + 2].startswith("- A proposal that exceeds a limit")
    assert out.replace(diag.B_LINE_1 + "\n", "").replace(diag.B_LINE_2 + "\n", "") == system
    for bad in (system.replace("xgboost 3.4.1 (CPU).", "xgboost 3.4.2 (CPU)."),  # anchor missing
                system.replace(a2, a2 + a2),  # twice
                system.replace("\nENVIRONMENT\n", "\nSETUP\n")):  # not in the ENVIRONMENT block
        with pytest.raises(diag.BRefused):
            diag.insert_b(bad)


def test_b_line_1_states_the_sandbox_libraries_api():
    """The container check is recorded for the image's versions; line 1 differs from the approved text only by the
    correction; and its lightgbm claims hold for the host's lightgbm when it is the sandbox's version."""
    pk = prompt.sandbox_packages()
    assert diag.B_CHECK["image_id"] == config.APPROVED_IMAGE_ID
    assert (diag.B_CHECK["xgboost"], diag.B_CHECK["lightgbm"]) == (pk["xgboost-cpu"], pk["lightgbm"])
    fixed = "with validation data (eval_X and eval_y in LGBMClassifier.fit(); valid_sets in lightgbm.train()),"
    assert " ".join(diag.B_LINE_1.split()) == " ".join(diag.B_LINE_1_APPROVED.split()).replace("with an eval_set,",
                                                                                                fixed)
    assert "eval_set" not in diag.B_LINE_1 and all(len(x) <= 110 for x in diag.B_LINE_1.split("\n"))
    lgb = pytest.importorskip("lightgbm")
    if lgb.__version__ != pk["lightgbm"]:
        pytest.skip(f"host lightgbm {lgb.__version__} is not the sandbox's {pk['lightgbm']}")
    fit = set(inspect.signature(lgb.LGBMClassifier.fit).parameters)
    train, cv = (set(inspect.signature(f).parameters) for f in (lgb.train, lgb.cv))
    assert {"eval_X", "eval_y", "callbacks"} <= fit and "'eval_set' is deprecated" in inspect.getsource(lgb.sklearn)
    assert {"valid_sets", "callbacks"} <= train and not {"eval_set", "early_stopping_rounds"} & train
    assert "callbacks" in cv and "early_stopping_rounds" not in cv
    assert "stopping_rounds" in inspect.signature(lgb.early_stopping).parameters


def test_cause_tags_old_library_apis_from_the_error_output():
    for line, want in PILOT_ERRORS.items():
        assert diag.cause("train", "train_error", f"{TB}{line}\n") == want, line
    inside = TB + f'  File "{SITE}/xgboost/core.py", line 1, in f\nValueError: label must be in [0, 2)\n'
    assert diag.cause("train", "train_error", inside) == "train_error_other" and diag.lib_error("train", "train_error",
                                                                                                 inside)
    assert not diag.lib_error("train", "train_error", TB + "NameError: x") and not diag.lib_error("predict",
                                                                                                    "predict_error")
    assert diag.cause("reply", "no_code") == "reply" and diag.cause(None, None) is None
    assert diag.cause("predict", "predict_timeout") == "predict_timeout"
    assert diag.cause("train", "train_timeout", "TypeError: unexpected keyword argument 'callbacks'") == "train_timeout"
    assert diag.cause("predict", "impure") == "predict_other" and diag.cause("cv", "cv_invalid") == "cv_other"
    assert diag.cause("predict", "predict_error", "") == "predict_other"  # the loop keeps no predict error output


# the paid path on fakes -------------------------------------------------------------------------------------------
def test_every_variant_gets_the_loops_own_outcome_for_the_same_reply(tmp_path, source, api):
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v0,v1,v3,v4", per_loop=20) == 0
    got = units(tmp_path)
    sample = records.read_json(tmp_path / "out" / RUN / "sample.json")["prompts"]
    want = [u.key for u in diag.units_of(sample, ["v0", "v1", "v3", "v4"], 2)]
    n = len(source.records()) - 1  # every attempt (per_loop above their number)
    assert sorted(u["unit"] for u in got) == sorted(want) and len(want) == n * 3 + 2
    recs = {r["a"]: r for r in source.records()}
    kinds = set()
    for u in got:
        r = recs[u["a"]]
        assert (u["status"], u["failure_stage"], u["failure_kind"]) == \
               (r["status"], r.get("failure_stage"), r.get("failure_kind")), u["unit"]
        assert u["cause"] == u["orig"]["cause"], u["unit"]
        kinds.add((u["failure_stage"], u["failure_kind"]))
        if u["status"] == "valid":
            assert (u["V_ll"], u["T_ll"]) == (r["V_ll"], r["T_ll"]) and u["would_accept"] == r["would_accept"]
            parent = recs[r["parent_attempt"]]
            assert u["dV"] == parent["V_ll"] - r["V_ll"] and u["dT_ll"] == parent["T_ll"] - r["T_ll"]
    assert {(None, None), ("reply", "syntax_error"), ("train", "train_error")} <= kinds
    # one call per unit, one costs.csv row per call, each with the unit's arm, instance, n and draw
    assert len(api.requests) == len(want)
    got_rows = rows(tmp_path)
    assert len(got_rows) == len(want)
    names = {v.name for v in diag.VARIANTS.values()}
    for row in got_rows:
        assert (row["run_id"], row["experiment"], row["milestone"], row["instance_id"], row["n_val"], row["draw"]) \
               == (RUN, "proposer-diagnostic", "M1", source.spec.instance_id, "200", "pilot:0") and row["arm"] in names
    assert sum(r["arm"] == "sol-flex" for r in got_rows) == 2
    sol = [q for q in api.requests if q["url"].endswith("/responses")]
    assert len(sol) == 2 and all(q["payload"]["service_tier"] == "flex" and q["payload"]["model"] == providers.GPT_SOL
                                 for q in sol)
    systems = [(q["payload"].get("messages") or q["payload"].get("input"))[0]["content"] for q in api.requests]
    assert all(s.count(diag.B_LINE_1) == s.count(diag.B_LINE_2) <= 1 for s in systems)
    assert sum(diag.B_LINE_1 in s for s in systems) == n  # v1 on every prompt, and only v1
    # every call is batched: the paid guards count costs.csv only, and it equals the units' spend
    s = spend(tmp_path)
    assert s.unbatched == 0 and not s.lost_batches
    assert s.costs_csv == pytest.approx(sum(u["cost_usd"] for u in got))
    # committed files: no reply text, no key; the summary is labelled and generated
    text = (tmp_path / "out" / RUN / "units.jsonl").read_text(encoding="utf-8")
    assert "SUMMARY" not in text and "def fit" not in text and "```" not in text
    summary = (tmp_path / "out" / RUN / "summary.md").read_text(encoding="utf-8")
    assert "EXPLORATORY" in summary and "## What this does not show" in summary and "v3 vs v0: any failure" in summary
    assert "| v0 on v4's prompts |" in summary and "| pilot on v4's prompts |" in summary
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["exit_reason"] == "completed" and meta["exploratory"] and meta["totals"]["calls"] == len(want)
    assert meta["b_lines"] == [diag.B_LINE_1, diag.B_LINE_2] and meta["b_lines_check"]["lightgbm"] == "4.7.0"
    assert meta["sessions"][0]["science_hash"] == meta["science_hash_now"]
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []


def test_every_failure_kind_is_the_loops_own(tmp_path, monkeypatch, source_all):
    """Each fixture reply once: truncated and empty replies, no code, train errors, time-outs and floods, invalid
    and missing predictions, impure models; the diagnostic's (status, stage, kind, cause) is the loop's."""
    fake_api(monkeypatch, source_all)
    assert run(tmp_path, source_all, per_loop=20) == 0
    recs = {r["a"]: r for r in source_all.records()}
    got = units(tmp_path)
    assert len(got) == len(recs) - 1
    for u in got:
        r = recs[u["a"]]
        assert (u["status"], u["failure_stage"], u["failure_kind"], u["cause"]) == \
               (r["status"], r.get("failure_stage"), r.get("failure_kind"), u["orig"]["cause"]), u["unit"]
    kinds = {(u["failure_stage"], u["failure_kind"]) for u in got}
    assert {("reply", "truncated"), ("reply", "no_code"), ("reply", "missing_predict_proba"), ("reply", "empty_reply"),
            ("train", "train_timeout"), ("train", "output_flood"), ("predict", "predict_timeout"),
            ("predict", "impure"), ("predict", "invalid_proba")} <= kinds, kinds


def test_resume_evaluates_a_stored_reply_without_calling_again(tmp_path, source, api):
    with pytest.raises(Crash):
        run(tmp_path, source, fault=crash_at("after_reply", 2))
    first = units(tmp_path)
    assert len(first) == 1 and len(api.requests) == 2  # the second reply is stored, not evaluated
    assert run(tmp_path, source) == 0
    got = units(tmp_path)
    assert len(got) == 4 and len({u["unit"] for u in got}) == 4
    assert len(api.requests) == 4  # never paid twice for a unit
    assert len(rows(tmp_path)) == 4 and all(u["calls"] == 1 for u in got)
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert [s["exit_reason"] for s in meta["sessions"]] == ["error", "completed"]
    # a finished run makes no call at all
    assert run(tmp_path, source) == 0 and len(api.requests) == 4 and len(units(tmp_path)) == 4


def test_a_try_lost_in_a_crash_gets_a_worst_case_row_before_it_is_sent_again(tmp_path, source, api):
    with pytest.raises(Crash):
        run(tmp_path, source, fault=crash_at("after_request", 1))
    assert len(api.requests) == 0 and rows(tmp_path) == []
    assert spend(tmp_path).unbatched > 0  # counted by every paid guard meanwhile
    assert run(tmp_path, source) == 0
    got_rows = rows(tmp_path)
    worst = [r for r in got_rows if "worst-case" in r["notes"]]
    assert len(worst) == 1 and len(got_rows) == 5 and len(api.requests) == 4
    u = next(u for u in units(tmp_path) if u["worst_case_rows"])
    assert (u["tries"], u["calls"], u["worst_case_rows"], u["call"]["try"]) == (2, 2, 1, 1)
    assert float(worst[0]["cost_usd_list"]) == pytest.approx(u["cost_usd"] - u["call"]["cost_usd_list"])
    assert spend(tmp_path).unbatched == 0


def test_a_kill_during_a_call_is_counted_at_once_and_settled_by_the_next_start(tmp_path, source, api):
    """A request sent and never answered (the process killed while it waits): every paid guard counts its worst case
    at once, and the next paid start, under any run id, writes its row."""
    api.script = [api.answer, ("raise", Crash("killed while waiting for the reply"))]
    with pytest.raises(Crash):
        run(tmp_path, source)
    assert len(api.requests) == 2 and len(rows(tmp_path)) == 1
    led = budget.Ledger(diag.ledger_path(droots(tmp_path, source), RUN), owner=False)
    lost = led.unbatched()
    assert len(lost) == 1 and spend(tmp_path).total == pytest.approx(llm.spent_usd(tmp_path / "costs.csv")
                                                                     + lost[0]["cost_usd"])
    assert run(tmp_path, source, run_id="diag-t2") == 0  # a new run id: the old run is settled first
    assert len(rows(tmp_path)) == len(api.requests) == 6
    assert sum("worst-case" in r["notes"] and r["run_id"] == RUN for r in rows(tmp_path)) == 1
    assert spend(tmp_path).unbatched == 0


def test_reconcile_prices_a_stored_reply_and_the_run_evaluates_it_without_a_call(tmp_path, source, api, capsys):
    with pytest.raises(Crash):  # killed after the reply was stored, before its row
        run(tmp_path, source, fault=crash_at("after_response", 2))
    assert len(api.requests) == 2 and len(rows(tmp_path)) == 1 and spend(tmp_path).unbatched > 0
    capsys.readouterr()
    assert diag.main(["reconcile", "--all"], roots=droots(tmp_path, source)) == 0
    assert json.loads(capsys.readouterr().out) == {RUN: 1}
    got = rows(tmp_path)
    assert len(got) == 2 and "worst-case" not in got[1]["notes"] and int(got[1]["output_tokens"]) == 900
    assert spend(tmp_path).unbatched == 0
    assert run(tmp_path, source) == 0
    assert len(api.requests) == len(rows(tmp_path)) == 4 and all(u["calls"] == 1 for u in units(tmp_path))


def test_the_loop_runners_reconcile_settles_a_diagnostic_ledger_too(tmp_path, source, api):
    api.script = [api.answer, ("raise", Crash("killed while waiting for the reply"))]
    with pytest.raises(Crash):
        run(tmp_path, source)
    out = runner.reconcile([RUN], runner.Roots(raw=tmp_path / "loops", costs_csv=tmp_path / "costs.csv"))
    assert out[RUN]["rows_appended"] == 1 and spend(tmp_path).unbatched == 0
    assert "worst-case" in rows(tmp_path)[-1]["notes"]
    assert run(tmp_path, source) == 0  # the resumed run neither pays nor rows that try again
    assert len(rows(tmp_path)) == len(api.requests) == 5
    u = next(u for u in units(tmp_path) if u["worst_case_rows"])
    assert (u["tries"], u["calls"], u["call"]["try"]) == (2, 2, 1)


def test_no_costs_row_is_written_twice(tmp_path, source, api):
    with pytest.raises(Crash):  # killed after a row reached costs.csv, before its batch was committed
        run(tmp_path, source, fault=crash_at("after_row", 2))
    assert len(rows(tmp_path)) == len(api.requests) == 2
    assert run(tmp_path, source) == 0
    assert len(rows(tmp_path)) == len(api.requests) == 4
    # a torn last ledger line (a kill during its write) is cut, and its batch committed without a second row
    path = diag.ledger_path(droots(tmp_path, source), RUN)
    path.write_bytes(path.read_bytes()[:-20])
    assert run(tmp_path, source) == 0
    assert len(rows(tmp_path)) == len(api.requests) == 4 and spend(tmp_path).unbatched == 0
    assert spend(tmp_path).costs_csv == pytest.approx(sum(u["cost_usd"] for u in units(tmp_path)))


def test_api_errors_end_the_run_as_the_loop_does(tmp_path, source, api):
    """Every v4 try fails with a 5xx (possibly billed): after more than 5 failed tries of a variant no new call is
    made (the loop's ``budget.ApiState``), instead of 6 tries for every unit."""
    api.default = lambda req: ("http", 500, "upstream error") if req.full_url.endswith("/responses") else \
        api.answer(req)
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v0,v4") == 1
    tries = providers.get("openai").retry.max_tries
    assert tries > 5 and len(api.requests) == 1 + tries
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["exit_reason"] == "api errors"
    got = units(tmp_path)
    assert [u["variant"] for u in got] == ["v0", "v4"] and got[1]["status"] == "api_error"
    assert (got[1]["tries"], got[1]["worst_case_rows"]) == (tries, tries)
    assert len(rows(tmp_path)) == 1 + tries and sum("worst-case" in r["notes"] for r in rows(tmp_path)) == tries


def test_refusals_come_before_any_call_or_committed_file(tmp_path, source, api, monkeypatch):
    out = tmp_path / "out" / RUN

    def refused(match: str, **kw):
        with pytest.raises(SystemExit, match=match):
            run(tmp_path, source, **kw)
        assert len(api.requests) == 0 and not (tmp_path / "costs.csv").exists() and not out.exists()
        assert not (tmp_path / "loops" / RUN).exists()

    refused("clean tree", git={**CLEAN, "git_untracked_code": True, "untracked_code": ["harness/x.py"]})
    refused("machine: the run is for machine 'n100'", host="h285")  # N100 source loops on the 285H
    refused("must start with 'diag-'", run_id="d1")
    lock = tmp_path / "loops" / budget.PAID_LOCK
    assert records.take_lock(lock, purpose="paid runner", run_id="pilot")
    refused("another paid runner")
    records.release_lock(lock)
    src_lock = Path(source.roots.raw) / budget.PAID_LOCK
    assert records.take_lock(src_lock, purpose="paid runner", run_id="pilot")
    try:
        refused("source root's paid.lock")
    finally:
        records.release_lock(src_lock)
    real_gate = runner.redteam_gate
    runner.redteam_gate = lambda *a, **k: (_ for _ in ()).throw(runner.RunRefused("no red-team run passes"))
    try:
        refused("no red-team run passes")
    finally:
        runner.redteam_gate = real_gate
    (tmp_path / "loops" / "diag-loop" / "loops").mkdir(parents=True)  # a loop run's folder
    with pytest.raises(SystemExit, match="belongs to a loop run"):
        run(tmp_path, source, run_id="diag-loop")
    # the M1 cap refusing by itself: the real M1 cap ($110 from 2026-10-22) is below the approved pieces ($500 from
    # 2026-11-30: $250 from 2026-10-23, S1, piece 4's $181 from M3 day and piece 5's $69), so an M1 row near the cap
    # leaves the pieces about $390 of room
    assert budget.milestone_cap("M1") == 110.0 and llm.APPROVED_USD == 500.0
    row = {c: "" for c in llm.COLUMNS}
    row.update(milestone="M1", cost_usd_list="109.999", cost_usd_billed_est="109.999")
    llm.append_row(row, tmp_path / "costs.csv")
    with pytest.raises(SystemExit, match=r"M1 cap \$110\.00"):
        run(tmp_path, source)
    assert len(api.requests) == 0 and len(rows(tmp_path)) == 1 and not out.exists()


def test_a_resume_after_the_science_code_changed_is_refused(tmp_path, source, api, monkeypatch):
    with pytest.raises(Crash):
        run(tmp_path, source, fault=crash_at("after_reply", 2))
    n = len(api.requests)
    monkeypatch.setattr(config, "science_hash", lambda kind, repo=None: "changed")
    with pytest.raises(SystemExit, match="science code changed"):
        run(tmp_path, source)
    assert len(api.requests) == n and len(units(tmp_path)) == 1


def test_the_dry_run_prints_the_sample_and_checks_and_writes_nothing(tmp_path, source, api, capsys):
    src_lock = Path(source.roots.raw) / budget.PAID_LOCK
    assert records.take_lock(src_lock, purpose="paid runner", run_id="pilot")
    try:
        assert run(tmp_path, source, "--dry-run", variants="v0,v4") == 0
    finally:
        records.release_lock(src_lock)
    text = capsys.readouterr().out
    assert "4 prompts from 1 loops" in text and "v4 sol-flex 4" in text and "worst case $" in text
    assert "paid.lock under the source root" in text and "held by pid" in text and "tree: clean" in text
    assert ": fits" in text and "without a committed row" in text and "none" in text
    assert "machine: ok (n100)" in text
    assert len(api.requests) == 0 and not (tmp_path / "out").exists() and not (tmp_path / "raw").exists()
    assert not (tmp_path / "loops").exists()


def test_the_dry_run_does_not_fit_when_costs_csv_lacks_committed_rows(tmp_path, source, api, capsys):
    path = tmp_path / "loops" / "r9" / budget.LEDGER
    path.parent.mkdir(parents=True)
    led = budget.Ledger(path)
    led.append({"type": "run", "run_id": "r9", "milestone": "M1", "utc": "x"})
    led.append({"type": "batch_pending", "batch_id": "b1", "loop_id": "L", "call_ids": [], "rows": [{"notes": "x"}],
                "utc": "x"})
    led.append({"type": "batch_committed", "batch_id": "b1", "utc": "x"})
    records.close_jsonl(path)
    assert run(tmp_path, source, "--dry-run") == 0
    text = capsys.readouterr().out
    assert "DOES NOT FIT" in text and "lacks the rows of 1 committed batch" in text


# round 2: four more models on the same frozen sample ----------------------------------------------------------------
def test_round2_variants_are_priced_at_list_with_the_dearest_tier_and_the_token_convention_in_the_worst_case():
    """List prices typed from the pages (2026-10-07), never the promotions; each unit's worst case at the model's
    dearest pinned tier (luna: standard, whose cache-write rate is the dearest input rate) and twice max tokens for a
    model whose token convention is not verified (DeepSeek-V4.1-Flash, MiMo-V2.6-Pro, gpt-oss-120b), max tokens for
    one whose convention is pinned (GLM-5.3, gpt-6-luna and gpt-6.1-sol, since 2026-10-08)."""
    q = {"id": "L/a0001", "params": {}, "prompt_bytes": 50_000, "b_refused": None}
    n = 50_000 + budget.TEMPLATE_TOKENS
    # (dearest input rate, output) per 10^6 tokens, and the output multiple; v3, v4 as before
    want = {"v5": (0.20, 0.60, 2), "v5i": (0.20, 0.60, 2), "v6": (0.43, 0.87, 2), "v7": (0.90, 4.00, 1),
            "v8": (0.125, 0.50, 1), "v3": (0.037, 0.17, 2), "v4": (2.50, 10.00, 1)}
    for v, (inp, out, k) in want.items():
        u = diag.Unit(diag.VARIANTS[v], q)
        assert diag.unit_bound(u, diag.unit_bytes(u)) == pytest.approx((n * inp + k * 16000 * out) / 1e6), v
    calls = {v: diag.call_for(diag.Unit(diag.VARIANTS[v], q)) for v in ("v5", "v5i", "v6", "v7", "v8")}
    assert {v: (prov.name, p) for v, (prov, p) in calls.items()} == {
        "v5": ("deepinfra", providers.CallParams(DS41, 16000, "high", "default")),
        "v5i": ("deepinfra", providers.CallParams(DS41, 16000, 100, "default")),
        "v6": ("deepinfra", providers.CallParams(MIMO, 16000, None, "default")),
        "v7": ("deepinfra", providers.CallParams(GLM, 16000, "high", "default")),
        "v8": ("openai", providers.CallParams(LUNA, 16000, "medium", "flex"))}
    assert diag.DEFAULT_VARIANTS == ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"]  # v5i only when named
    assert [v for v, x in diag.VARIANTS.items() if x.round2] == ["v5", "v5i", "v6", "v7", "v8"]
    assert not any(diag.VARIANTS[v].frontier for v in ("v5", "v5i", "v6", "v7", "v8"))  # every prompt
    # a response is priced at list; the provider's own (promotional) cost is recorded beside it, without a flag
    listed = (4000 * 0.90 + 2000 * 0.20 + 900 * 4.00) / 1e6
    glm = llm.parse_response(chat_body(model=GLM, cost=0.625 * listed), GLM, "default", "high", 1.0, 16000)
    assert glm.cost_usd_list == pytest.approx(listed) and glm.cost_usd_provider == pytest.approx(0.625 * listed)
    assert glm.flags == [] and glm.reasoning_effort == "high"
    ds = llm.parse_response(chat_body(model=DS41, cost=0.7 * 0.001352), DS41, "default", 100, 1.0, 16000)
    assert ds.cost_usd_list == pytest.approx((4000 * 0.20 + 2000 * 0.006 + 900 * 0.60) / 1e6)
    assert ds.cost_usd_provider == pytest.approx(0.7 * 0.001352) and ds.flags == [] and ds.reasoning_effort == 100
    mimo = llm.parse_response(chat_body(model=MIMO), MIMO, "default", None, 1.0, 16000)
    assert mimo.cost_usd_list == pytest.approx((4000 * 0.43 + 2000 * 0.0036 + 900 * 0.87) / 1e6)
    assert mimo.reasoning_effort == "unset"
    # luna: flex at flex prices (cache writes $0.0625, as on the page), a reply served at standard at standard's
    flex = llm.parse_response(responses_body(model=LUNA, tier="flex"), LUNA, "flex", "medium", 1.0, 16000,
                              providers.OPENAI)
    assert flex.cost_usd_list == pytest.approx((3000 * 0.05 + 1000 * 0.005 + 2000 * 0.0625 + 3000 * 0.25) / 1e6)
    assert not flex.tier_mismatch
    std = llm.parse_response(responses_body(model=LUNA, tier="default"), LUNA, "flex", "medium", 1.0, 16000,
                             providers.OPENAI)
    assert std.cost_usd_list == pytest.approx((3000 * 0.10 + 1000 * 0.01 + 2000 * 0.125 + 3000 * 0.50) / 1e6)
    assert std.tier_mismatch and std.service_tier == "default"
    # BRK-1: each try is held at the dearest model its reply could be recorded at (DeepInfra: GLM-5.3, at max tokens:
    # its token convention is pinned since 2026-10-08; OpenAI: gpt-6.1-sol at standard, at max tokens: its
    # convention is pinned since 2026-10-08 too); never below unit_bound
    held = {"v3": (0.90, 4.00, 1), "v5": (0.90, 4.00, 1), "v5i": (0.90, 4.00, 1), "v6": (0.90, 4.00, 1),
            "v7": (0.90, 4.00, 1), "v4": (2.50, 10.00, 1), "v8": (2.50, 10.00, 1)}
    for v, (inp, out, k) in held.items():
        u = diag.Unit(diag.VARIANTS[v], q)
        assert diag.try_bound(u, diag.unit_bytes(u)) == pytest.approx((n * inp + k * 16000 * out) / 1e6), v
        assert diag.try_bound(u, diag.unit_bytes(u)) >= diag.unit_bound(u, diag.unit_bytes(u))


def test_variants_join_an_existing_run_without_touching_its_finished_units_or_sample(tmp_path, source, api, capsys):
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v0,v4") == 0
    out = tmp_path / "out" / RUN
    sample_bytes, units_bytes = (out / "sample.json").read_bytes(), (out / "units.jsonl").read_bytes()
    first_rows, n1 = rows(tmp_path), len(api.requests)
    assert n1 == 6 and len(first_rows) == 6
    capsys.readouterr()
    # the dry run of the added variants: their units and worst case, the finished ones left alone, the same science
    assert run(tmp_path, source, "--frontier-prompts", "2", "--dry-run", variants="v5,v6,v7,v8") == 0
    text = capsys.readouterr().out
    assert "variants: this session ['v5', 'v6', 'v7', 'v8']; the run's first session ['v0', 'v4']" in text
    assert "units: 16 (16 to do)" in text and "v8 luna-flex 4 (4 to do, $" in text
    assert "finished units of other variants (never called or written again): v0 4, v4 2" in text
    assert "science hash: same as the first session" in text and len(api.requests) == n1
    # the session that adds them
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v5,v6,v7,v8") == 0
    assert (out / "sample.json").read_bytes() == sample_bytes  # the frozen sample is not rewritten
    after = (out / "units.jsonl").read_bytes()
    assert after.startswith(units_bytes)  # finished units untouched, new ones appended
    new = records.read_jsonl(out / "units.jsonl")[6:]
    sample = records.read_json(out / "sample.json")["prompts"]
    assert sorted(u["unit"] for u in new) == sorted(f"{v}/{p['id']}" for v in ROUND2 for p in sample)
    old = {u["prompt"]: u for u in records.read_jsonl(out / "units.jsonl")[:6] if u["variant"] == "v0"}
    for u in new:  # the same replies: the loop's own outcome, as v0's
        assert (u["status"], u["failure_kind"]) == (old[u["prompt"]]["status"], old[u["prompt"]]["failure_kind"])
        assert u["call"]["reasoning_reported"] is True
        assert u["call"]["reasoning_chars"] == (0 if u["variant"] == "v8" else len("thinking"))
    sent = api.requests[n1:]
    assert len(sent) == 16 and not {q["payload"]["model"] for q in sent} & {DS_MODEL, providers.GPT_SOL}
    by_model = {}
    for q in sent:
        by_model.setdefault(q["payload"]["model"], []).append(q)
    assert sorted(by_model) == sorted([DS41, MIMO, GLM, LUNA]) and all(len(x) == 4 for x in by_model.values())
    assert all(q["payload"]["reasoning_effort"] == "high" for q in by_model[DS41] + by_model[GLM])
    assert all("reasoning_effort" not in q["payload"] and "service_tier" not in q["payload"] for q in by_model[MIMO])
    assert all(q["url"].endswith("/responses") and q["payload"]["service_tier"] == "flex"
               and q["payload"]["reasoning"] == {"effort": "medium"} for q in by_model[LUNA])
    got_rows = rows(tmp_path)
    assert got_rows[:6] == first_rows and len(got_rows) == 22
    assert sorted(r["arm"] for r in got_rows[6:]) == sorted(["ds41-high", "mimo", "glm-high", "luna-flex"] * 4)
    assert {r["price_source_date"] for r in got_rows[6:]} == {"2026-10-07"}
    assert {r["price_source_date"] for r in got_rows[:6]} == {"2026-10-04"}
    assert {r["reasoning_effort"] for r in got_rows if r["arm"] == "mimo"} == {"unset"}
    meta = records.read_json(out / "meta.json")
    assert meta["args"]["variants"] == ["v0", "v4"] and list(meta["variants"]) == ["v0", "v4", *ROUND2]
    assert meta["variants"]["v6"]["setting"] == f"{MIMO} default effort unset"
    assert meta["variants"]["v8"]["setting"] == f"{LUNA} flex medium"
    assert [s["variants"] for s in meta["sessions"]] == [["v0", "v4"], list(ROUND2)]
    assert meta["units_done"] == meta["units_total"] == 22 and meta["exit_reason"] == "completed"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Variants of the first session: v0, v4; added in later sessions on the same frozen sample: v5, v6, v7, " \
           "v8" in summary
    assert f"## Paired against v4 ({providers.GPT_SOL} flex medium) on its prompts" in summary
    for v in ROUND2:
        assert f"| {v} vs v4: any failure | 2 | " in summary and f"| {v} vs v0: any failure | 4 | " in summary
    assert "| v4 vs v0: any failure | 2 | " in summary and "v4 vs v4" not in summary
    # without --variants an existing run keeps its first session's set; finished units are never asked again
    capsys.readouterr()
    assert run(tmp_path, source, "--frontier-prompts", "2", variants=None) == 0
    assert "variants: this session ['v0', 'v4']" in capsys.readouterr().out
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v0,v5") == 0
    assert len(api.requests) == n1 + 16 and len(rows(tmp_path)) == 22 and (out / "units.jsonl").read_bytes() == after
    # the sample's own arguments still decide: another --per-loop or --frontier-prompts is refused
    for args in (("--frontier-prompts", "3"), ("--frontier-prompts", "2", "--per-loop", "3")):
        with pytest.raises(SystemExit, match="was started with"):
            run(tmp_path, source, *args, variants="v5i")
    assert len(api.requests) == n1 + 16 and (out / "sample.json").read_bytes() == sample_bytes


def test_an_integer_effort_reaches_the_request_and_costs_csv_as_given(tmp_path, source, api):
    """v5i: DeepSeek-V4.1-Flash at the integer effort 100 (DeepInfra's documented form for it)."""
    assert run(tmp_path, source, variants="v5i", per_loop=2) == 0
    assert len(api.requests) == 2
    for q in api.requests:
        assert q["payload"]["model"] == DS41 and q["payload"]["reasoning_effort"] == 100
        assert type(q["payload"]["reasoning_effort"]) is int
    got = units(tmp_path)
    assert [u["call"]["reasoning_effort"] for u in got] == [100, 100]
    assert [(r["arm"], r["reasoning_effort"], r["model_requested"]) for r in rows(tmp_path)] == \
           [("ds41-100", "100", DS41)] * 2
    led = budget.Ledger(diag.ledger_path(droots(tmp_path, source), RUN), owner=False)
    assert {c["reasoning_effort"] for c in led.calls.values()} == {100}
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["variants"]["v5i"]["setting"] == f"{DS41} default 100 (integer)"
    assert meta["variants"]["v5i"]["reasoning_effort"] == 100


def test_a_round2_probe_is_a_new_run_and_flags_a_redirected_model(tmp_path, source, api, capsys):
    """The probe before round 2 (as round 1's): a separate run id, one prompt per loop, the four new variants. A
    returned model other than the requested one is used (the diagnostic refuses none, pinned or not; MiMo-V2.6-Pro's
    entry is not pinned) and flagged."""
    def answer(req):
        kind, body = api.answer(req)
        return kind, ({**body, "model": f"{MIMO}-0930"} if body.get("model") == MIMO else body)

    api.default = answer
    assert run(tmp_path, source, variants="v5,v6,v7,v8", per_loop=1, run_id="diag-t1-probe2") == 0
    out = tmp_path / "out" / "diag-t1-probe2"
    sample = records.read_json(out / "sample.json")
    assert sample["args"] == {"source_run": source.run_id, "per_loop": 1, "variants": list(ROUND2),
                              "frontier_prompts": 20} and len(sample["prompts"]) == 1
    got = units(tmp_path, "diag-t1-probe2")
    assert sorted(u["variant"] for u in got) == list(ROUND2) and len(api.requests) == 4
    mimo = next(u for u in got if u["variant"] == "v6")
    assert mimo["call"]["model_returned"] == f"{MIMO}-0930" and mimo["status"] in ("valid", "failed")
    assert any("differs from requested" in f for f in mimo["call"]["flags"])
    assert next(r for r in rows(tmp_path) if r["arm"] == "mimo")["model_returned"] == f"{MIMO}-0930"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert f"Redirects (returned model differs from the requested): v6: `{MIMO}` -> `{MIMO}-0930` x1." in summary
    assert "**1 returned model(s) differ from the requested (redirect)**" in summary
    assert "## Paired against v4" not in summary and "## Paired against v0" not in summary
    meta = records.read_json(out / "meta.json")
    assert meta["units_done"] == meta["units_total"] == 4 and meta["exit_reason"] == "completed"


def test_the_per_try_guard_holds_a_reply_that_returns_a_dearer_registered_model(tmp_path, source, api):
    """BRK-1: a reply whose returned model is another, dearer model the provider prices (DeepSeek-V4.1-Flash answered
    as GLM-5.3) is recorded at the dearer model. The per-try guard holds that much (``try_bound``), so recorded spend
    never passes the cap through it; the batch check and a try's worst-case record stay at the requested model."""
    def glm(req):
        kind, body = api.answer(req)
        usage = {**body["usage"], "completion_tokens": 16000, "completion_tokens_details": {"reasoning_tokens": 15000}}
        return kind, {**body, "model": GLM, "usage": usage}

    api.default = glm
    sample, _, _ = diag.build_sample(source.roots.raw, source.run_id, 1)
    u = diag.Unit(diag.VARIANTS["v5"], sample[0])
    unit, held = diag.unit_bound(u, diag.unit_bytes(u)), diag.try_bound(u, diag.unit_bytes(u))
    # GLM-5.3 at max tokens: its token convention is pinned since 2026-10-08
    assert held == pytest.approx(((u.p["prompt_bytes"] + budget.TEMPLATE_TOKENS) * 0.90 + 16000 * 4.00) / 1e6)
    # room for the batch at the requested model's worst case, not for a reply recorded at GLM's price (the M1 cap, $110
    # from 2026-10-20, which binds before the $500 of approved pieces, from 2026-11-30: piece 5's $69 on top of M3
    # day's $431, piece 4 on top of 2026-10-23's $250)
    cap = budget.milestone_cap("M1")
    assert cap == 110.0 and llm.APPROVED_USD == 500.0
    row = {c: "" for c in llm.COLUMNS}
    row.update(milestone="M1", cost_usd_list=f"{cap - 1.05 * unit:.10f}", cost_usd_billed_est="")
    llm.append_row(row, tmp_path / "costs.csv")
    assert run(tmp_path, source, variants="v5", per_loop=1) == 1
    assert len(api.requests) == 0 and spend(tmp_path).milestone <= cap
    assert records.read_json(tmp_path / "out" / RUN / "meta.json")["exit_reason"] == "budget"
    # with room, the redirected reply is used, flagged and recorded at GLM's price: within what the guard held
    assert run(tmp_path / "room", source, variants="v5", per_loop=1) == 0
    got = units(tmp_path / "room")[0]
    assert got["call"]["model_returned"] == GLM and any("differs from requested" in f for f in got["call"]["flags"])
    assert 2 * unit < got["cost_usd"] <= held


def test_a_session_that_finishes_its_variants_leaves_the_run_incomplete_while_others_are_pending(tmp_path, source,
                                                                                                   api):
    """BRK-2: a session on some of a run's variants that finishes them ends "completed" itself, but the run's exit
    (meta.json and the summary) names the units of its other variants still pending."""
    raw = tmp_path / "raw" / RUN

    def stop_after_first(point, key):
        if point == "after_eval":
            (raw / "STOP").write_text("", encoding="utf-8")

    assert run(tmp_path, source, variants="v0,v5", fault=stop_after_first) == 0
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["exit_reason"] == "stopped by request" and (meta["units_done"], meta["units_total"]) == (1, 8)
    (raw / "STOP").unlink()
    assert run(tmp_path, source, variants="v0") == 0
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["sessions"][-1]["exit_reason"] == "completed" and (meta["units_done"], meta["units_total"]) == (4, 8)
    assert meta["exit_reason"] == "incomplete: 4 units of the run's other variants pending (this session completed)"
    summary = (tmp_path / "out" / RUN / "summary.md").read_text(encoding="utf-8")
    assert "4 of 8 units finished. Exit: incomplete: 4 units of the run's other variants pending" in summary
    assert run(tmp_path, source, variants="v5") == 0
    meta = records.read_json(tmp_path / "out" / RUN / "meta.json")
    assert meta["exit_reason"] == "completed" and meta["units_done"] == meta["units_total"] == 8


def test_an_empty_variants_list_is_refused_not_read_as_the_default(tmp_path, source, api):
    """BRK-3: --variants "" (an unset shell variable, say) is refused, on a new run and on an existing one."""
    with pytest.raises(SystemExit, match="--variants must be distinct ids"):
        run(tmp_path, source, "--dry-run", variants="")
    assert run(tmp_path, source) == 0 and len(api.requests) == 4
    with pytest.raises(SystemExit, match="--variants must be distinct ids"):
        run(tmp_path, source, variants="")
    assert len(api.requests) == 4


def test_reasoning_reported_follows_the_parsers_rule():
    """BRK-4: whether usage carried a reasoning count agrees with the count the parser reads (``llm_wire._int``)."""
    from harness import llm_wire

    for name, (value, want) in {"zero": (0, True), "missing": (None, False), "string": ("600", True),
                                "float": (600.0, True), "junk": ("x", False)}.items():
        body = chat_body()
        body["usage"]["completion_tokens_details"] = {} if value is None else {"reasoning_tokens": value}
        assert diag.reasoning_reported(body["usage"]) is want, name
        assert llm_wire.parse_chat_completions(body).reasoning_tokens == (int(value) if want else 0), name
    rb = responses_body()
    rb["usage"]["output_tokens_details"]["reasoning_tokens"] = "600"
    assert diag.reasoning_reported(rb["usage"]) and llm_wire.parse_openai_responses(rb).reasoning_tokens == 600
    assert not diag.reasoning_reported({}) and not diag.reasoning_reported(None)


def test_a_variant_its_model_would_run_at_another_effort_is_refused_before_any_call(tmp_path, source, api,
                                                                                     monkeypatch):
    """R2-RULE-1: an effort the provider would map onto another one is refused before anything is written."""
    assert diag.VARIANTS["v7"].effort in providers.DEEPINFRA.efforts[GLM]  # GLM-5.3 at "high" runs at high
    monkeypatch.setitem(providers.DEEPINFRA.efforts, DS41, frozenset({"low"}))
    with pytest.raises(SystemExit, match="v5: deepinfra .* does not take reasoning_effort 'high'"):
        run(tmp_path, source, "--dry-run", variants="v5")
    with pytest.raises(SystemExit, match="does not take reasoning_effort"):
        run(tmp_path, source, variants="v0,v5")
    assert len(api.requests) == 0 and not (tmp_path / "out").exists() and not (tmp_path / "costs.csv").exists()


# the summary's statistics -----------------------------------------------------------------------------------------
def test_wilson_mcnemar_and_the_paired_bootstrap_on_hand_worked_examples():
    # Wilson: centre (p + z²/2n) / (1 + z²/n), half-width z sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n)
    assert diag.wilson(3, 10) == pytest.approx((0.107791, 0.603222), abs=1e-6)
    assert diag.wilson(0, 10) == pytest.approx((0.0, 3.841459 / 13.841459), abs=1e-6)  # z² / (n + z²)
    assert diag.wilson(2, 4) == pytest.approx((0.150039, 0.849961), abs=1e-6) and diag.wilson(0, 0) is None
    # exact McNemar: 2 P(X <= min(b, c)), X ~ Bin(b + c, 1/2)
    assert diag.mcnemar_exact(1, 6) == pytest.approx(2 * (1 + 7) / 128)
    assert diag.mcnemar_exact(0, 5) == pytest.approx(2 / 32) and diag.mcnemar_exact(2, 1) == 1.0
    assert diag.mcnemar_exact(0, 0) == 1.0
    # paired bootstrap: d = x - y; with d = (1, 0) the resampled means are 0, 1/2, 1 with probabilities 1/4, 1/2, 1/4
    assert diag.paired_diff([1, 0], [0, 0]) == (0.5, 0.0, 1.0)
    d = diag.paired_diff([1, 1, 0, 0, 1], [0, 1, 0, 1, 0])
    assert d[0] == pytest.approx(0.2) and d[1] <= 0.2 <= d[2] and d == diag.paired_diff([1, 1, 0, 0, 1],
                                                                                         [0, 1, 0, 1, 0])
    assert diag.paired_diff([1, 1, 1], [0, 0, 0]) == (1.0, 1.0, 1.0) and diag.paired_diff([], []) is None


def hw_prompt(i, status="valid"):
    """A prompt of the hand-worked summary examples (incumbent V 0.5, T 0.6)."""
    return {"id": f"L/a{i:04d}", "loop_id": "L", "a": i, "b_refused": None, "parent": {"V_ll": 0.5, "T_ll": 0.6},
            "orig": {"status": status, "failure_stage": "train" if status == "failed" else None,
                     "failure_kind": "train_error" if status == "failed" else None,
                     "cause": "library_api" if status == "failed" else None, "V_ll": 0.4, "T_ll": 0.55,
                     "accepted": True}}


def hw_unit(v, i, failed, cause="library_api", V=0.45, T=0.58, usage=True, **call):
    """A units.jsonl line of the hand-worked examples; ``call`` overrides fields of its call record."""
    stage, kind = {"library_api": ("train", "train_error"), "predict_timeout": ("predict", "predict_timeout"),
                   "reply": ("reply", "syntax_error")}[cause] if failed else (None, None)
    return {"unit": f"{v}/L/a{i:04d}", "variant": v, "prompt": f"L/a{i:04d}", "status": "failed" if failed
            else "valid", "failure_stage": stage, "failure_kind": kind, "cause": cause if failed else None,
            "V_ll": None if failed else V, "T_ll": None if failed else T, "dV": None if failed else 0.5 - V,
            "dT_ll": None if failed else 0.6 - T, "would_accept": not failed, "calls": 1,
            "worst_case_rows": 0 if usage else 1, "cost_usd": 0.001 if usage else 0.005,
            "call": {"cost_usd_list": 0.001 if usage else 0.0, "cost_usd_provider": None,
                     "output_tokens": 100 if usage else 0, "reasoning_tokens": 50 if usage else 0, "seconds": 2.0,
                     "model_requested": "m", "model_returned": "m", "served_tier": "default",
                     "flags": [] if usage else [llm.USAGE_MISSING], **call}}


def test_the_summary_tables_on_a_hand_worked_example():
    p, u = hw_prompt, hw_unit
    sample = [p(1, "failed"), p(2, "failed"), p(3), p(4)]
    # v0 fails on prompts 1 and 2, v1 on 2 and 3: any failure b = 1 (prompt 3), c = 1 (prompt 1), p = 1
    # library_api: v1 only on 2, v0 on 1 and 2: rates 0.25 and 0.50, b = 0, c = 1, p = 2 P(X <= 0 | 1) = 1
    units_ = [u("v0", 1, True), u("v0", 2, True), u("v0", 3, False), u("v0", 4, False),
              u("v1", 1, False), u("v1", 2, True), u("v1", 3, True, "predict_timeout"),
              u("v1", 4, False, V=0.40, T=0.57, usage=False),
              u("v4", 1, False), u("v4", 2, True, "reply")]  # v4 on the first two prompts only
    meta = {"run_id": "d", "source_run": "s", "args": {"per_loop": 4, "frontier_prompts": 2},
            "variants": {"v0": {"setting": "ds medium"}, "v1": {"setting": "ds medium + (B)"},
                         "v4": {"setting": "sol flex medium"}}}
    text = diag.summarise(meta, sample, units_)
    assert "| v0 | ds medium | 4 | 0 | 4 | 2 | 2/4 = 0.50 [0.15, 0.85] |" in text
    assert "| v1 | ds medium + (B) | 4 | 0 | 4 | 2 | 2/4 = 0.50 [0.15, 0.85] |" in text
    # v4 beside v0 and the pilot on its own two prompts: Wilson (1, 2) = [0.09, 0.91], (2, 2) = [0.34, 1.00]
    assert "| v4 | sol flex medium | 2 | 0 | 2 | 1 | 1/2 = 0.50 [0.09, 0.91] |" in text
    assert "| v0 on v4's prompts | ds medium |  |  | 2 | 0 | 2/2 = 1.00 [0.34, 1.00] |" in text
    assert "| pilot on v4's prompts |  |  |  | 2 | 0 | 2/2 = 1.00 [0.34, 1.00] |" in text
    assert "| v1 vs v0: any failure | 4 | 0.50 | 0.50 | +0.00 [" in text and "| 1 | 1 | 1 |" in text
    assert "| v1 vs v0: library_api | 4 | 0.25 | 0.50 | -0.25 [" in text and "| 0 | 1 | 1 |" in text
    assert "| v4 vs v0: any failure | 2 | 0.50 | 1.00 | -0.50 [" in text
    assert "| v0 vs pilot: any failure | 4 | 0.50 | 0.50 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |" in text
    assert "Same outcome kind (valid, or the same failure kind) on 4 of 4 prompts." in text
    # causes and kinds as k/n of each column's evaluated units
    assert "| library_api | 2/4 | 1/4 | 0/2 | 2/4 |" in text and "| predict_timeout | 0/4 | 1/4 | 0/2 | 0/4 |" in text
    assert "| reply | 0/4 | 0/4 | 1/2 | 0/4 |" in text and "| train / train_error | 2/4 | 1/4 | 0/2 | 2/4 |" in text
    assert "| predict / predict_timeout | 0/4 | 1/4 | 0/2 | 0/4 |" in text
    assert "| reply / syntax_error | 0/4 | 0/4 | 1/2 | 0/4 |" in text
    assert "not tagged: v0 0, v1 0, v4 0, pilot 0." in text
    # the call without usage is left out of the per-call means, in the total at its worst case
    assert "| v1 | 4 | 1 | 1 | 0.00100 |  | 100 | 50 | 2.0 | 0.0080 |" in text
    assert "| v0 | 4 | 0 | 0 | 0.00100 |  | 100 | 50 | 2.0 | 0.0040 |" in text
    # valid proposals: v1 on prompts 1 and 4; paired with v0 on prompt 4 only
    assert "| v1 | 2 | 0.4250 | 0.5750 | 0.0750 | 0.0250 | 2 |" in text
    assert "| v1 | 1 | -0.0500 | -0.0100 |" in text and "| v4 | 0 |  |  |" in text
    assert "4 prompts from 1 loops (v4 on 2 of them)" in text and "unadjusted" in text
    assert "## Paired against v4" not in text and "Variants of the first session" not in text


def test_the_summary_pairs_round2_variants_with_v4_and_reports_tokens_and_redirects():
    """A hand-worked example: v4 on prompts 1 and 2 (valid, then a reply failure); v5 (round 2) on all four: valid
    on 1 (V 0.40, T 0.56), library_api on 2, valid on 3 (a redirected, flex-served, bound-breaking call), predict
    time-out on 4 (cut at max tokens)."""
    p, u = hw_prompt, hw_unit
    sample = [p(1), p(2), p(3), p(4)]
    tok = {"input_tokens": 1000, "cached_input_tokens": 200, "tier_requested": "default", "finish_reason": "stop"}
    units_ = [u("v0", 1, True), u("v0", 2, True), u("v0", 3, False), u("v0", 4, False),
              u("v4", 1, False), u("v4", 2, True, "reply"),
              u("v5", 1, False, V=0.40, T=0.56, **tok, reasoning_reported=True, reasoning_chars=120),
              u("v5", 2, True, **tok, reasoning_reported=True, reasoning_chars=0),
              u("v5", 3, False, **{**tok, "served_tier": "flex"}, model_returned="other/m", reasoning_reported=False,
                reasoning_chars=0, flags=[f"{llm.BOUND_BROKEN}: reasoning tokens exceed completion tokens"]),
              u("v5", 4, True, "predict_timeout", **{**tok, "finish_reason": "length"}, reasoning_reported=True,
                reasoning_chars=5, reasoning_tokens=0)]
    meta = {"run_id": "d", "source_run": "s", "args": {"per_loop": 4, "frontier_prompts": 2, "variants": ["v0", "v4"]},
            "variants": {"v0": {"setting": "ds medium"}, "v4": {"setting": "sol flex medium"},
                         "v5": {"setting": "ds41 default high"}}}
    text = diag.summarise(meta, sample, units_)
    assert "Variants of the first session: v0, v4; added in later sessions on the same frozen sample: v5 " in text
    assert "| v5 | ds41 default high | 4 | 0 | 4 | 2 | 2/4 = 0.50 [0.15, 0.85] |" in text
    # paired against v4 on its two prompts: v5 (0, 1) vs v4 (0, 1) for any failure; library_api (0, 1) vs (0, 0);
    # reply (0, 0) vs (0, 1); d = (0, 1) resamples to means 0, 1/2, 1, so the interval is [0, 1]
    assert "## Paired against v4 (sol flex medium) on its prompts" in text
    assert "| v5 vs v4: any failure | 2 | 0.50 | 0.50 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |" in text
    assert "| v5 vs v4: library_api | 2 | 0.50 | 0.00 | +0.50 [+0.00, +1.00] | 1 | 0 | 1 |" in text
    assert "| v5 vs v4: predict_timeout | 2 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |" in text
    assert "| v5 vs v4: reply | 2 | 0.00 | 0.50 | -0.50 [-1.00, +0.00] | 0 | 1 | 1 |" in text
    assert "| v4 vs v4" not in text and "| v4 vs v0: any failure | 2 | 0.50 | 1.00 |" in text
    # and against v0 on all four: v5 fails 2 and 4, v0 fails 1 and 2
    assert "| v5 vs v0: any failure | 4 | 0.50 | 0.50 | +0.00 [" in text and "| 1 | 1 | 1 |" in text
    # valid proposals paired: with v0 on prompt 3 (both V 0.45), with v4 on prompt 1 (0.40 - 0.45, 0.56 - 0.58)
    i0, i4 = text.index("valid with v0"), text.index("valid with v4")
    assert "| v5 | 1 | 0.0000 | 0.0000 |" in text[i0:i4] and "| v4 | 0 |  |  |" in text[i0:i4]
    assert "| v5 | 1 | -0.0500 | -0.0200 |" in text[i4:]
    # tokens: the reasoning fields are recorded from round 2 on ("not recorded" for v0's units); v5's call 3 carried
    # no reasoning count, so it is left out of the mean reasoning tokens and of the ceiling column (3 calls)
    assert "| v5 | 4 | 1000 | 200 | 3/4 | 3/4 | 2/4 | 1/4 | 1/4 | 0/0 | 50 (2/3) |" in text
    assert "| v5 | 4 | 0 | 0 | 0.00100 |  | 100 | 33 (1 not reported) | 2.0 | 0.0040 |" in text
    assert diag.UNREPORTED_NOTE in text
    assert "| v0 | 4 |  |  | not recorded | 4/4 | not recorded | 0/4 | 0/4 | 0/0 | 50 (4/4) |" in text
    assert "| v4 | 2 |  |  | not recorded | 2/2 | not recorded | 0/2 | 0/2 | 0/1 | 50 (2/2) |" in text
    # v5's rate on v4's prompts beside v4's (CI-5): valid on 1, library_api on 2
    assert "| v5 on v4's prompts | ds41 default high |  |  | 2 | 1 | 1/2 = 0.50 [0.09, 0.91] |" in text
    # the redirect and the other tier are flagged
    assert ("| v5 | `m` x4 | `m` x3, `other/m` x1 | `default` x3, `flex` x1 | **1 returned model(s) differ from the "
            "requested (redirect)**; **1 served at a tier other than the requested** |") in text
    assert "Redirects (returned model differs from the requested): v5: `m` -> `other/m` x1." in text
    assert "- The variants did not all run in one session (v0, v4 in the first, v5 later;" in text
    assert (f"- Registry pin status when this summary was written (harness/providers.py; a pin may postdate these "
            f"calls): v5 (`{DS41}` on deepinfra): returned model not pinned, token convention not pinned. The "
            "diagnostic refuses no returned model either way (redirects are flagged above), and what is not pinned "
            "(returned model strings, token conventions) is only what these calls show. Each model ran") in text
    # a variant without a recorded setting falls back to the registry's
    del meta["variants"]["v5"]
    assert f"| v5 | {DS41} default high | 4 |" in diag.summarise(meta, sample, units_)


def test_the_summary_states_each_entrys_pin_status_as_the_registry_holds_it(monkeypatch):
    """The pin-status note reads the registry when the summary is written (expected_returned_model and
    reasoning_in_completion), one entry per (provider, model): GLM-5.3 and gpt-6-luna are pinned since 2026-10-08,
    Haiku 5.5 since 2026-10-13 (the researcher's decision, for the M2 LLM judge), DeepSeek-V4.1-Flash and
    MiMo-V2.6-Pro are not; with every entry pinned, the "only what these calls show" clause is left out."""
    status, unpinned = diag.pin_status(["v5", "v6", "v7", "v8", "v5s", "v7s", "v8s", "v9s"])
    assert status == (f"v5, v5s (`{DS41}` on deepinfra): returned model not pinned, token convention not pinned; "
                      f"v6 (`{MIMO}` on deepinfra): returned model not pinned, token convention not pinned; "
                      f"v7, v7s (`{GLM}` on deepinfra): returned model pinned (`{GLM}`), token convention pinned; "
                      f"v8, v8s (`{LUNA}` on openai): returned model pinned (`{LUNA}`), token convention pinned; "
                      f"v9s (`{HAIKU}` on anthropic): returned model pinned (`{HAIKU}`), token convention pinned")
    assert unpinned
    assert diag.pin_status(["v7", "v8s"]) == (f"v7 (`{GLM}` on deepinfra): returned model pinned (`{GLM}`), token "
                                              f"convention pinned; v8s (`{LUNA}` on openai): returned model pinned "
                                              f"(`{LUNA}`), token convention pinned", False)
    p, u = hw_prompt, hw_unit
    meta = {"run_id": "d", "source_run": "s", "args": {"per_loop": 2, "frontier_prompts": 2},
            "variants": {"v0": {"setting": "ds medium"}, "v7": {"setting": "glm default high"}}}
    text = diag.summarise(meta, [p(1), p(2)], [u("v0", 1, False), u("v0", 2, True), u("v7", 1, False),
                                                u("v7", 2, False)])
    assert (f"- Registry pin status when this summary was written (harness/providers.py; a pin may postdate these "
            f"calls): v7 (`{GLM}` on deepinfra): returned model pinned (`{GLM}`), token convention pinned. The "
            "diagnostic refuses no returned model either way (redirects are flagged above). Each model ran") in text
    assert "is only what these calls show" not in text and "not pinned" not in text
    # a later pin shows in the next summary written; a returned model pinned without its token convention is partial
    returned = replace(providers.ANTHROPIC, expected_returned_model={HAIKU: frozenset({HAIKU})},
                       reasoning_in_completion={HAIKU: None})
    monkeypatch.setitem(providers.REGISTRY, "anthropic", returned)
    assert diag.pin_status(["v9s"]) == (f"v9s (`{HAIKU}` on anthropic): returned model pinned (`{HAIKU}`), token "
                                        "convention not pinned", True)
    monkeypatch.setitem(providers.REGISTRY, "anthropic", replace(returned, reasoning_in_completion={HAIKU: True}))
    assert diag.pin_status(["v9s"])[1] is False


def test_the_summary_notes_each_models_effort_and_licence_and_a_reasoning_ceiling():
    """A hand-worked example of the review's additions: the round-2 models' licence and effort notes (CI-1, CI-3), v5
    paired with v2 at the same effort string (CI-1), signs of a reasoning ceiling (CI-2: v2's replies stop at about
    11,900 reasoning tokens, two of them empty), wall-clock medians (CI-4), the sign of the paired V and T (CI-6) and
    the run's own count and exit (BRK-2)."""
    p, u = hw_prompt, hw_unit
    sample = [p(1), p(2), p(3), p(4)]
    timed = {"train_seconds": 10.0, "predict_seconds": 2.0, "predict_timeout_s": 30.0}
    units_ = [u("v0", 1, True), u("v0", 2, True), u("v0", 3, False), u("v0", 4, False),
              u("v2", 1, True, "reply", output_tokens=11906, reasoning_tokens=11900),
              u("v2", 2, True, "reply", output_tokens=11906, reasoning_tokens=11901),
              {**u("v2", 3, False, output_tokens=13442, reasoning_tokens=11904), **timed},
              u("v2", 4, True, "predict_timeout", output_tokens=12849, reasoning_tokens=11904),
              u("v4", 1, False), u("v4", 2, True, "reply"),
              u("v5", 1, True, "reply"), u("v5", 2, False), u("v5", 3, False), u("v5", 4, False)]
    meta = {"run_id": "d", "source_run": "s", "units_total": 16,
            "exit_reason": "incomplete: 2 units of the run's other variants pending (this session completed)",
            "args": {"per_loop": 4, "frontier_prompts": 2, "variants": ["v0", "v2", "v4"]},
            "variants": {"v0": {"setting": "ds medium"}, "v2": {"setting": "ds high"},
                         "v4": {"setting": "sol flex medium"}, "v5": {"setting": "ds41 default high"}}}
    text = diag.summarise(meta, sample, units_)
    assert "14 of 16 units finished. Exit: incomplete: 2 units of the run's other variants pending" in text
    assert "## Round-2 models: licence and effort setting" in text
    assert '- v5 (ds41 default high): MIT licence; effort: "high" sent as a string;' in text
    assert "how \"high\" maps for this model is not verified" in text and "Effort levels are not matched" in text
    # v5 vs v2: any failure (1, 0, 0, 0) vs (1, 1, 0, 1): b = 0, c = 2, p = 2 / 4; reply (1, 0, 0, 0) vs (1, 1, 0, 0)
    assert "## The same effort string on the earlier model" in text
    assert "| v5 vs v2: any failure | 4 | 0.25 | 0.75 | -0.50 [" in text and "| 0 | 2 | 0.5 |" in text
    assert "| v5 vs v2: reply | 4 | 0.25 | 0.50 | -0.25 [" in text
    # the reasoning ceiling: v2's two reply failures are nearly all reasoning; all four calls within 1% of 11,904
    assert "| v2 | 4 |  |  | not recorded | 4/4 | not recorded | 0/4 | 0/4 | 2/2 | 11904 (4/4) |" in text
    assert "| v5 | 4 |  |  | not recorded | 4/4 | not recorded | 0/4 | 0/4 | 0/1 | 50 (4/4) |" in text
    assert 'finish_reason "stop"' in text and "Reply-stage failures at a high effort may be the provider's" in text
    # wall-clock medians (round 1's units carry them; these hand-worked ones only on v2's prompt 3)
    assert "| v2 | 1 | 10.0 | 2.0 | 30.0 |" in text and "| v0 | 0 |  |  |  |" in text
    # the sign of the paired V and T, on both tables
    assert "lower is better: a negative difference is a lower log loss than v0's" in text
    assert "lower is better: a negative difference is a lower log loss than v4's" in text
    # what it does not show
    assert "Licences differ" in text and "training cut-offs differ" in text
    assert "v5 (DeepSeek-V4.1-Flash) is of the same family" in text and "machine's load" in text
    # without a round-2 variant none of the round-2 blocks appears
    old = [x for x in units_ if x["variant"] != "v5"]
    plain = diag.summarise({**meta, "variants": {k: v for k, v in meta["variants"].items() if k != "v5"}}, sample, old)
    assert "Round-2 models" not in plain and "same effort string" not in plain and "Licences differ" not in plain


# round 3: the speed line alone, and the offline recheck of predict time-outs ---------------------------------------
def test_the_speed_line_alone_goes_after_its_bullet_and_is_refused_without_its_anchor(source):
    system = records.read_json(next(source.loop_dir().glob("attempts/a0001/request.json")))["messages"][0]["content"]
    a2 = diag.B_ANCHOR_2
    out = diag.insert_speed(system)
    assert out == system.replace(a2, a2 + diag.B_LINE_2 + "\n")  # verbatim, at line 2's anchor, line 1 left out
    assert out.count(diag.B_LINE_2) == 1 and diag.B_LINE_1 not in out
    lines = out.split("\n")
    i2 = lines.index(diag.B_LINE_2.split("\n")[0])
    assert lines[i2 - 1].endswith("may be at most 256 MB.") and lines[i2 + 2].startswith("- A proposal that exceeds")
    assert out.replace(diag.B_LINE_2 + "\n", "") == system
    assert diag.insert_b(system) == diag._insert(out, diag.B_BULLETS[:1])  # v1's line 2 at the same place
    for bad in (system.replace("may be at most 256 MB.", "may be at most 512 MB."),  # anchor missing
                system.replace(a2, a2 + a2),  # twice
                system.replace("\nENVIRONMENT\n", "\nSETUP\n")):  # not in the ENVIRONMENT block
        with pytest.raises(diag.BRefused):
            diag.insert_speed(bad)
        assert diag.speed_refusal([{"role": "system", "content": bad}, {"role": "user", "content": "x"}])
    # line 1's anchor is not the speed line's: a prompt refused for v1 can still take it
    no_pkg = system.replace("xgboost 3.4.1 (CPU).", "xgboost 3.4.2 (CPU).")
    with pytest.raises(diag.BRefused):
        diag.insert_b(no_pkg)
    assert diag.insert_speed(no_pkg) == no_pkg.replace(a2, a2 + diag.B_LINE_2 + "\n")
    assert diag.speed_refusal([{"role": "user", "content": system}]) == "no system message"
    # the sample records the refusal; units_of leaves refused prompts out of the speed-line variants only
    s1, msgs, _ = diag.build_sample(source.roots.raw, source.run_id, 4)
    assert all(p["s_refused"] is None for p in s1)
    s1[1] = {**s1[1], "s_refused": "anchor missing"}
    us = diag.units_of(s1, ["v5", "v5s", "v1"], 20)
    assert [u.p["id"] for u in us if u.v.id == "v5s"] == [p["id"] for p in s1 if p is not s1[1]]
    assert [u.p["id"] for u in us if u.v.id == "v5"] == [u.p["id"] for u in us if u.v.id == "v1"] == \
           [p["id"] for p in s1]
    # a sample frozen before round 3 (no s_refused): its (B) check implies line 2's anchor; else refused until checked
    old = [{k: x for k, x in p.items() if k != "s_refused"} for p in s1[:2]]
    old[1]["b_refused"] = "anchor 'xgboost 3.4.1 (CPU).' occurs 0 times"
    assert diag.s_refused(old[0]) is None and diag.s_refused(old[1]).startswith("not checked")
    assert [u.p["id"] for u in diag.units_of(old, ["v5s"], 20)] == [old[0]["id"]]
    # ... and its stored prompt copy decides (the copy must match the prompt's hash)
    raw = source.tmp / "speed_raw"
    changed = [{**msgs[old[1]["id"]][0], "content": no_pkg}, *msgs[old[1]["id"]][1:]]
    old[1]["prompt_sha256"] = prompt.prompt_sha256(changed)
    (source.tmp / "speed_tmp").mkdir(exist_ok=True)
    records.write_json(raw / "prompts" / old[1]["loop_id"] / f"a{old[1]['a']:04d}.json",
                       {"id": old[1]["id"], "messages": changed, "prompt_sha256": old[1]["prompt_sha256"]},
                       source.tmp / "speed_tmp")
    diag.speed_refusals(old, raw)
    assert "s_refused" not in old[0] and old[1]["s_refused"] is None
    assert [u.p["id"] for u in diag.units_of(old, ["v5s"], 20)] == [p["id"] for p in old]
    # the variants: their base's settings plus the line; v4s on v4's prompts only; not in the default set
    q = {"id": "L/a0001", "params": {}, "prompt_bytes": 50_000, "b_refused": None}
    for v, base in (("v4s", "v4"), ("v5s", "v5"), ("v7s", "v7"), ("v8s", "v8")):
        x, b = diag.VARIANTS[v], diag.VARIANTS[base]
        assert (x.base, x.speed_line, x.b_lines, x.frontier) == (base, True, False, b.frontier)
        assert diag.call_for(diag.Unit(x, q)) == diag.call_for(diag.Unit(b, q)) and x.name == b.name + "-S"
        assert diag.unit_bytes(diag.Unit(x, q)) == 50_000 + len((diag.B_LINE_2 + "\n").encode("utf-8"))
        assert diag.variant_setting(v, [q])["setting"] == diag.variant_setting(base, [q])["setting"] + " + speed line"
    assert not set(ROUND3) & set(diag.DEFAULT_VARIANTS)
    assert [v for v, x in diag.VARIANTS.items() if x.vs_frontier] == ["v5", "v5i", "v6", "v7", "v8", "v5s", "v7s",
                                                                       "v8s", "v9s"]


def test_speed_line_variants_join_the_frozen_run_without_touching_its_finished_units(tmp_path, source, api, capsys):
    assert run(tmp_path, source, "--frontier-prompts", "2", variants="v0,v4,v5") == 0
    out = tmp_path / "out" / RUN
    # as diag-20261007's: a sample frozen before round 3 (no speed-line refusals recorded)
    frozen = records.read_json(out / "sample.json")
    frozen["prompts"] = [{k: x for k, x in p.items() if k != "s_refused"} for p in frozen["prompts"]]
    records.write_json(out / "sample.json", frozen, tmp_path / "raw" / RUN / "tmp")
    sample_bytes, units_bytes = (out / "sample.json").read_bytes(), (out / "units.jsonl").read_bytes()
    first_rows, n1 = rows(tmp_path), len(api.requests)
    assert n1 == 10
    capsys.readouterr()
    assert run(tmp_path, source, "--frontier-prompts", "2", "--dry-run", variants=",".join(ROUND3)) == 0
    text = capsys.readouterr().out
    assert "units: 14 (14 to do)" in text and "v4s sol-flex-S 2 (2 to do, $" in text
    assert "v5s ds41-high-S 4 (4 to do, $" in text and "speed line refused (anchor missing): []" in text
    assert "finished units of other variants (never called or written again): v0 4, v4 2, v5 4" in text
    assert "science hash: same as the first session" in text and len(api.requests) == n1
    assert run(tmp_path, source, "--frontier-prompts", "2", variants=",".join(ROUND3)) == 0
    assert (out / "sample.json").read_bytes() == sample_bytes
    assert (out / "units.jsonl").read_bytes().startswith(units_bytes)  # finished units untouched, new ones appended
    new = records.read_jsonl(out / "units.jsonl")[10:]
    sample = frozen["prompts"]
    assert sorted(u["unit"] for u in new) == sorted([f"v4s/{p['id']}" for p in sample[:2]]
                                                   + [f"{v}/{p['id']}" for v in ROUND3[1:] for p in sample])
    sent, before = api.requests[n1:], api.requests[:n1]
    assert len(sent) == 14 and rows(tmp_path)[:10] == first_rows and len(rows(tmp_path)) == 24

    def msgs(q):
        return q["payload"].get("messages") or q["payload"].get("input")

    base = {(q["payload"]["model"], msgs(q)[-1]["content"]): q for q in before}
    paired = 0
    for q in sent:  # the base variant's request for the same prompt, with the speed line alone in its system message
        assert msgs(q)[0]["content"].count(diag.B_LINE_2) == 1 and diag.B_LINE_1 not in msgs(q)[0]["content"]
        b = base.get((q["payload"]["model"], msgs(q)[-1]["content"]))
        if b is not None:  # v4s and v5s (v4 and v5 ran in the first session)
            paired += 1
            assert msgs(q)[0]["content"] == diag.insert_speed(msgs(b)[0]["content"]) and msgs(q)[1:] == msgs(b)[1:]
            assert {k: x for k, x in q["payload"].items() if k not in ("messages", "input")} == \
                   {k: x for k, x in b["payload"].items() if k not in ("messages", "input")}
    assert paired == 6
    assert sorted(r["arm"] for r in rows(tmp_path)[10:]) == sorted(["sol-flex-S"] * 2 + ["ds41-high-S", "glm-high-S",
                                                                                        "luna-flex-S"] * 4)
    meta = records.read_json(out / "meta.json")
    assert meta["variants"]["v5s"]["setting"] == f"{DS41} default high + speed line"
    assert meta["variants"]["v5s"]["speed_line"] is True and meta["sessions"][-1]["speed_line"] == diag.B_LINE_2
    assert meta["units_done"] == meta["units_total"] == 24 and meta["exit_reason"] == "completed"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## The speed line against the same setting without it" in summary
    assert "| v5s vs v5: any failure | 4 | " in summary and "| v5s vs v5: predict_timeout | 4 | " in summary
    assert "| v4s vs v4: any failure | 2 | " in summary and summary.count("| v4s vs v4: any failure") == 1
    assert "| v5s vs v0: any failure | 4 | " in summary and "| v5s vs v4: any failure | 2 | " in summary
    assert "| v5s vs v5 | 4 | " in summary and "| v4s vs v4 | 2 | " in summary
    assert "v7s vs v7" not in summary  # no base, no pair
    assert "| v5s on v4's prompts |" in summary and "v4s's prompts" not in summary
    assert "The speed line (v4s, v5s, v7s, v8s) refused (anchor missing): 0 prompts." in summary


def test_every_writer_of_the_summary_counts_the_speed_line_refusals_of_a_pre_round3_sample_alike(tmp_path, source,
                                                                                                api, capsys):
    """A sample frozen before round 3 (no s_refused) with two (B)-refused prompts: the first's stored copy takes the
    speed line (v1's line 1 anchor was the problem), the second's copy is gone (not checked, left out). The run's own
    summary and ``summary`` agree, and the dry run tells the two apart (R3-4, F1, CI-6)."""
    assert run(tmp_path, source) == 0
    out, raw = tmp_path / "out" / RUN, tmp_path / "raw" / RUN
    frozen = records.read_json(out / "sample.json")
    frozen["prompts"] = [{k: x for k, x in p.items() if k != "s_refused"} for p in frozen["prompts"]]
    p0, p1 = frozen["prompts"][:2]
    for p in (p0, p1):
        p["b_refused"] = "anchor 'xgboost 3.4.1 (CPU).' occurs 0 times"
    records.write_json(out / "sample.json", frozen, raw / "tmp")
    (raw / "prompts" / p1["loop_id"] / f"a{p1['a']:04d}.json").unlink()
    capsys.readouterr()
    assert run(tmp_path, source, "--dry-run", variants="v5s") == 0
    text = capsys.readouterr().out
    assert (f"speed line refused (anchor missing): []; not checked (no matching stored prompt copy; left out too): "
            f"['{p1['id']}']") in text and "v5s ds41-high-S 3 (3 to do" in text
    assert run(tmp_path, source, variants="v5s") == 0
    assert sorted(u["prompt"] for u in units(tmp_path) if u["variant"] == "v5s") == \
           sorted(p["id"] for p in frozen["prompts"] if p is not p1)
    by_run = (out / "summary.md").read_text(encoding="utf-8")
    assert ("The speed line (v5s) refused (anchor missing): 0 prompts; not checked (a sample frozen before round 3, "
            "with no matching stored prompt copy), left out too: 1 prompts.") in by_run
    assert diag.main(["summary", "--run-id", RUN], roots=droots(tmp_path, source)) == 0
    assert (out / "summary.md").read_text(encoding="utf-8") == by_run
    assert "s_refused" not in json.dumps(records.read_json(out / "sample.json"))  # never written back


def test_a_round3_probe_is_a_new_run(tmp_path, source, api):
    """The probe before round 3 (as round 2's): a separate run id, one prompt per loop, the new variants only."""
    assert run(tmp_path, source, variants=",".join(ROUND3), per_loop=1, run_id="diag-t1-probe3") == 0
    out = tmp_path / "out" / "diag-t1-probe3"
    sample = records.read_json(out / "sample.json")
    assert sample["args"]["variants"] == list(ROUND3) and sample["prompts"][0]["s_refused"] is None
    got = units(tmp_path, "diag-t1-probe3")
    assert sorted(u["variant"] for u in got) == sorted(ROUND3) and len(api.requests) == 4
    assert all(diag.B_LINE_2 in (q["payload"].get("messages") or q["payload"].get("input"))[0]["content"]
               for q in api.requests)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## The speed line against" not in summary and "| pilot on v4s's prompts |" in summary
    assert "- v5s (" in summary and "MIT licence" in summary  # its base's note: the base is not in this run


def test_the_summary_pairs_each_speed_line_variant_with_its_base_on_a_hand_worked_example():
    """v5 times out on prompts 1 and 2 and is valid on 3 and 4; v5s is valid on 1 and 3, times out on 2 and fails on
    a library API on 4. v4 (prompts 1 and 2): valid, then a reply failure; v4s: valid on both."""
    p, u = hw_prompt, hw_unit
    sample = [p(1), p(2), p(3), p(4)]
    units_ = [u("v0", 1, True), u("v0", 2, True), u("v0", 3, False), u("v0", 4, False),
              u("v4", 1, False), u("v4", 2, True, "reply"), u("v4s", 1, False), u("v4s", 2, False),
              u("v5", 1, True, "predict_timeout"), u("v5", 2, True, "predict_timeout"), u("v5", 3, False),
              u("v5", 4, False, V=0.40, T=0.57),
              u("v5s", 1, False, V=0.42, T=0.56), u("v5s", 2, True, "predict_timeout"),
              u("v5s", 3, False, V=0.44, T=0.59), u("v5s", 4, True)]
    # when they ran: v5 in a round-2 session, v5s a day later (v4 and v4s: not recorded)
    for x, t in zip([x for x in units_ if x["variant"] in ("v5", "v5s")],
                    ("2026-10-07T18:10:06", "2026-10-07T19:00:00", "2026-10-07T21:12:00", "2026-10-07T22:30:15",
                     "2026-10-08T09:01:00", "2026-10-08T09:02:00", "2026-10-08T09:20:00", "2026-10-08T09:31:59")):
        x["committed_utc"] = t + ".000000+00:00"
    meta = {"run_id": "d", "source_run": "s", "args": {"per_loop": 4, "frontier_prompts": 2, "variants": ["v0", "v4"]},
            "variants": {"v0": {"setting": "ds medium"}, "v4": {"setting": "sol flex medium"},
                         "v4s": {"setting": "sol flex medium + speed line"}, "v5": {"setting": "ds41 high"},
                         "v5s": {"setting": "ds41 high + speed line"}}}
    text = diag.summarise(meta, sample, units_)
    i = text.index("## The speed line against the same setting without it")
    sec = text[i:text.index("## Cost, tokens")]
    assert "v4s is v4 (sol flex medium) with the speed line; v5s is v5 (ds41 high) with the speed line" in sec
    # any failure: v5s (0, 1, 0, 1) vs v5 (1, 1, 0, 0): b = 1 (prompt 4), c = 1 (prompt 1)
    assert "| v5s vs v5: any failure | 4 | 0.50 | 0.50 | +0.00 [" in sec and "| 1 | 1 | 1 |" in sec
    # predict_timeout (0, 1, 0, 0) vs (1, 1, 0, 0); library_api (0, 0, 0, 1) vs none; every cause tag has a row
    assert "| v5s vs v5: predict_timeout | 4 | 0.25 | 0.50 | -0.25 [" in sec
    assert "| v5s vs v5: library_api | 4 | 0.25 | 0.00 | +0.25 [" in sec
    assert all(f"| v5s vs v5: {c} | 4 |" in sec for c in diag.CAUSES)
    # v4s vs v4 on v4's two prompts: (0, 0) vs (0, 1); d = (0, -1) resamples to 0, -1/2, -1
    assert "| v4s vs v4: any failure | 2 | 0.00 | 0.50 | -0.50 [-1.00, +0.00] | 0 | 1 | 1 |" in sec
    # valid proposals: v5s on 1 and 3 (dV 0.08, 0.06; dT 0.04, 0.01), v5 on 3 and 4 (dV 0.05, 0.10; dT 0.02, 0.03);
    # both valid on prompt 3 only: dV 0.06 - 0.05, dT 0.01 - 0.02
    assert ("| v5s vs v5 | 4 | 2 | 2 | 0.0700 | 0.0750 | 0.0250 | 0.0250 | 2 | 2 | 1 | +0.0100 [+0.0100, +0.0100] | "
            "-0.0100 [-0.0100, -0.0100] |") in sec
    assert "| v4s vs v4 | 2 | 2 | 1 | 0.0500 | 0.0500 | 0.0200 | 0.0200 | 2 | 1 | 1 | +0.0000 [" in sec
    # the S variants are also paired with v0 and (v5s, on every prompt) with v4; v4s vs v4 only in its own section
    assert "| v5s vs v0: any failure | 4 | 0.50 | 0.50 |" in text
    assert "| v4s vs v0: any failure | 2 | 0.00 | 1.00 |" in text
    assert "| v5s vs v4: any failure | 2 | 0.50 | 0.50 |" in text and text.count("| v4s vs v4: any failure") == 1
    assert "| v5s on v4's prompts | ds41 high + speed line |" in text and "v4s's prompts" not in text
    assert "and v4s on the same prompts" in text
    assert "The speed line (v4s, v5s) refused (anchor missing): 0 prompts." in text
    assert "The speed line (v4s, v5s; round 3) is the second of these lines alone" in text
    # the pairs cross sessions: when each ran, in the section, the timing table and the caveats (R3-2, CI-1, CI-2)
    assert ("When each ran (units committed, UTC): v4s not recorded, v4 not recorded; v5s 2026-10-08 09:01-09:31, "
            "v5 2026-10-07 18:10-22:30. A pair that ran at different times differs in the session as well as in the "
            "line") in sec and "median predict seconds (the timing table)" in sec
    assert "| v5s | 0 |  |  |  | 2026-10-08 09:01-09:31 |" in text and "| v4 | 0 |  |  |  | not recorded |" in text
    assert "only the system message's line" not in text
    assert "- The speed-line pairs differ in the system message's line and, where they ran at different times, in " \
           "the session" in text
    assert "- The speed line is one wording of a hint" in text and "not a test of speed hints in general" in text
    assert "- The variants did not all run in one session (v0, v4 in the first, v4s, v5, v5s later;" in text
    assert diag._span("2026-10-07T23:50:00+00:00", "2026-10-08T00:10:00+00:00") == \
           "2026-10-07 23:50 to 2026-10-08 00:10"
    assert diag._span("2026-10-07T23:50:00+00:00", None) == "2026-10-07 23:50, not ended"
    assert "- v5 (ds41 high): MIT licence" in text and "- v5s (" not in text  # the base's note, shown once
    plain = diag.summarise(meta, sample, [x for x in units_ if x["variant"] in ("v0", "v4", "v5")])
    assert "speed line" not in plain and "speed-line" not in plain


class SlowPredict(FakeSandboxEvaluator):
    """The fake sandbox, where a reply whose directive times predict out needs ``NEED`` times the spec's predict
    limit: below that it times out at the limit, at or above it it finishes in ``NEED`` x the spec's limit. Every
    train limit, and every predict and purity limit as a multiple of the spec's rule, is recorded."""
    NEED = 1.4

    def __init__(self, token: str = "test"):
        super().__init__(token)
        self.seen = []

    def begin(self, job, slot):
        h = super().begin(job, slot)
        h.spec_time = dict(job.predict_time)  # the job as built
        return h

    def fit(self, h):
        self.seen.append(("train", float(h.job.limits["train_seconds"])))
        return super().fit(h)

    def predict(self, h, stage, m):
        n = stage_rows(h.job.stream, stage, m)
        limit, base = (rules.predict_timeout_s(n, **pt) for pt in (h.job.predict_time, h.spec_time))
        self.seen.append(("predict", limit / base))
        if _behaviour(h.directive, "predict", stage) != "timeout":
            return super().predict(h, stage, m)
        if limit < self.NEED * base:
            return EvalResult("predict", "failed", "predict_timeout", "killed at the time limit", seconds=limit,
                              timeout_s=limit)
        h.directive = {**h.directive, "predict": "ok"}
        return replace(super().predict(h, stage, m), seconds=self.NEED * base)

    def purity(self, h, stage, m, positions, reference, *, chunk_rows, tol):
        n = len(positions)
        self.seen.append(("purity", rules.predict_timeout_s(n, **h.job.predict_time)
                          / rules.predict_timeout_s(n, **h.spec_time)))
        return super().purity(h, stage, m, positions, reference, chunk_rows=chunk_rows, tol=tol)


class TrainTimesOutOnce(SlowPredict):
    """The session's first fit times out (as under another run's load); every later one trains as usual."""

    def fit(self, h):
        if any(op == "train" for op, _ in self.seen):
            return super().fit(h)
        limit = float(h.job.limits["train_seconds"])
        self.seen.append(("train", limit))
        return EvalResult("fit", "failed", "train_timeout", "killed at the time limit", seconds=limit, timeout_s=limit)


def slow_factory(made: list, cls=SlowPredict):
    def make(token):
        made.append(cls(token))
        return made[-1]
    return make


@pytest.fixture(scope="module")
def timed_out(tmp_path_factory, source_all):
    """A finished run of v0, v5 and v8 on every fixture reply: each variant times out on the slow-predict reply."""
    tmp = tmp_path_factory.mktemp("diag_timed_out")
    with pytest.MonkeyPatch.context() as mp:
        fake_api(mp, source_all)
        assert run(tmp, source_all, variants="v0,v5,v8", per_loop=20) == 0
    records.close_jsonl()
    return tmp


def test_every_path_gives_the_red_team_gate_the_diagnostic_s_host(tmp_path, timed_out, source_all, monkeypatch,
                                                                   capsys):
    """The red-team gate takes only a record of this host's machine (``docs/h285-support-design.md`` option 9), so
    the run, the recheck and both dry runs give it the diagnostic's own host (``Roots.host``, the stand-in here), not
    this machine's."""
    rechecked(tmp_path, timed_out, monkeypatch)
    seen = []

    def gate(root, repo=None, host=None):
        seen.append(host)
        raise runner.RunRefused("stopped at the red-team gate")

    monkeypatch.setattr(runner, "redteam_gate", gate)
    assert run(tmp_path, source_all, "--dry-run", run_id="diag-gate") == 0
    assert "red-team gate: REFUSED: stopped at the red-team gate" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="stopped at the red-team gate"):
        run(tmp_path, source_all, run_id="diag-gate")
    assert recheck(tmp_path, source_all, "--dry-run", made=[]) == 0
    assert "red-team gate: REFUSED: stopped at the red-team gate" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="stopped at the red-team gate"):
        recheck(tmp_path, source_all, made=[])
    records.close_jsonl()
    assert seen == [stand_in_host("n100")] * 4


def rechecked(tmp_path, timed_out, monkeypatch) -> FakeAPI:
    """A copy of the timed-out run (with its own LOCAL), the sandbox gates bypassed and an API that fails any call."""
    shutil.copytree(timed_out, tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("LOCAL"))
    fake = FakeAPI(default=("raise", AssertionError("the recheck makes no API call")))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    bypass_sandbox_gates(monkeypatch.setattr)
    return fake


def recheck(tmp: Path, kit, *args, made: list | None = None, fault=None, cls=SlowPredict, host: str = "n100") -> int:
    return diag.main(["recheck", "--run-id", RUN, "--workers", "1", *args], roots=droots(tmp, kit, host),
                     git_state=lambda: dict(CLEAN), data=kit.data,
                     evaluator_factory=slow_factory(made if made is not None else [], cls), fault=fault,
                     sleep=lambda s: None)


def test_the_recheck_evaluates_only_the_predict_timeouts_again_with_only_the_predict_limit_scaled(
        tmp_path, timed_out, source_all, monkeypatch):
    fake = rechecked(tmp_path, timed_out, monkeypatch)
    out = tmp_path / "out" / RUN
    kept = {f: f.read_bytes() for f in (out / "units.jsonl", out / "sample.json", out / "meta.json",
                                         tmp_path / "costs.csv", diag.ledger_path(droots(tmp_path, source_all), RUN))}
    lock = tmp_path / "loops" / budget.PAID_LOCK  # held by another paid runner: the recheck does not need it
    assert records.take_lock(lock, purpose="paid runner", run_id="pilot")
    # every rechecked item goes through the purity check (as a sampled or would-be-accepted one), so its limit is seen
    monkeypatch.setattr(rules, "purity_plan", lambda *a, **k: (True, True))
    made: list = []
    try:
        assert recheck(tmp_path, source_all, "--variants", "v0,v5", made=made) == 0
    finally:
        records.release_lock(lock)
    us = units(tmp_path)
    want = [u["unit"] for u in us if u["variant"] in ("v0", "v5") and u["failure_kind"] == "predict_timeout"]
    assert len(want) == 2 and len({u["prompt"] for u in us if u["unit"] in want}) == 1
    assert [u["unit"] for u in diag.recheck_items(us, ["v0", "v5"])] == want
    got = records.read_jsonl(out / "recheck-2.jsonl")
    assert [r["unit"] for r in got] == want  # only the time-outs of the named variants, in units.jsonl order
    parent = next(p for p in records.read_json(out / "sample.json")["prompts"] if p["id"] == got[0]["prompt"])
    for r in got:
        assert (r["factor"], r["predict"], r["orig"]["failure_kind"]) == (2.0, "finished", "predict_timeout")
        assert r["time_needed_x"] == r["predict_seconds_x"] == pytest.approx(SlowPredict.NEED)
        assert r["limit_as_recorded"] and r["censored"] is False
        assert (r["purity_checked"], r["purity_ok"]) == (True, True)
        assert r["predict_limit_s"] == pytest.approx(r["orig"]["predict_timeout_s"])
        assert r["predict_limit_scaled_s"] == pytest.approx(2 * r["predict_limit_s"]) == r["predict_timeout_s"]
        assert r["status"] == "valid" and r["failure_kind"] is None and r["T_ll"] is not None
        assert r["dV"] == parent["parent"]["V_ll"] - r["V_ll"] and r["dT_ll"] == parent["parent"]["T_ll"] - r["T_ll"]
        assert r["science_hash"] == records.read_json(out / "meta.json")["science_hash_now"]
    assert (got[0]["V_ll"], got[0]["T_ll"]) == (got[1]["V_ll"], got[1]["T_ll"])  # the same reply, seed and data
    # only the predict container's limit is scaled: train and purity limits are the spec's
    seen = made[0].seen
    assert [x for op, x in seen if op == "predict"] == [pytest.approx(2.0)] * 2
    assert [x for op, x in seen if op == "purity"] == [pytest.approx(1.0)] * 2  # it ran, at the spec's limit (R3-1)
    assert {x for op, x in seen if op == "train"} == {float(source_all.spec.limits["train_seconds"])}
    # nothing of the run is written (its units, its sample with the stored specs, meta, costs.csv, ledger); no call
    assert all(f.read_bytes() == b for f, b in kept.items()) and fake.requests == []
    assert records.lock_holder(tmp_path / "raw" / RUN / "recheck-2" / "recheck.lock") is None
    meta = records.read_json(out / "recheck-2-meta.json")
    assert meta["factor"] == 2.0 and meta["variants"] == ["v0", "v5"] and meta["exit_reason"] == "completed"
    assert meta["sessions"][0]["items"] == 2 and meta["sessions"][0]["done"] == 2
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Timed-out replies at 2x the predict limit (offline recheck)" in summary
    assert "Evidence about the current limit, not a proposed change" in summary
    assert "| v0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 1.40 | 1.40 |" in summary
    assert "Recheck sessions (UTC): " in summary and ", 1 at once." in summary and "**Not complete**" not in summary
    assert "equals the one the run recorded for 2 of 2 records." in summary
    # again: every item is done, nothing is evaluated
    assert recheck(tmp_path, source_all, "--variants", "v0,v5", made=made) == 0
    assert len(records.read_jsonl(out / "recheck-2.jsonl")) == 2 and made[1].seen == []
    # at 1.25x the same replies time out again, in their own file; both sections in the summary
    assert recheck(tmp_path, source_all, "--variants", "v0,v5", "--predict-factor", "1.25", made=made) == 0
    again = records.read_jsonl(out / "recheck-1.25.jsonl")
    assert [r["unit"] for r in again] == want
    for r in again:  # censored at the scaled limit: no time needed recorded (CI-4)
        assert (r["predict"], r["status"], r["failure_kind"]) == ("timed_out", "failed", "predict_timeout")
        assert r["time_needed_x"] is None and r["predict_seconds_x"] == pytest.approx(1.25) and r["censored"] is True
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Timed-out replies at 1.25x the predict limit" in summary and "at 2x the predict limit" in summary
    assert "| v0 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |  |  |" in summary
    assert diag.main(["summary", "--run-id", RUN], roots=droots(tmp_path, source_all)) == 0
    assert (out / "summary.md").read_text(encoding="utf-8") == summary
    assert all(f.read_bytes() == b for f, b in kept.items()) and fake.requests == []


def test_the_recheck_resumes_without_evaluating_a_recorded_item_again(tmp_path, timed_out, source_all, monkeypatch):
    rechecked(tmp_path, timed_out, monkeypatch)
    out = tmp_path / "out" / RUN
    made: list = []
    with pytest.raises(Crash):  # killed after the second item's evaluation, before its line
        recheck(tmp_path, source_all, "--variants", "v0,v5,v8", made=made, fault=crash_at("after_eval", 2))
    assert len(records.read_jsonl(out / "recheck-2.jsonl")) == 1
    assert records.read_json(out / "recheck-2-meta.json")["sessions"][0]["exit_reason"] == "error"
    assert recheck(tmp_path, source_all, "--variants", "v0,v5,v8", made=made) == 0
    got = records.read_jsonl(out / "recheck-2.jsonl")
    assert len(got) == 3 and len({r["unit"] for r in got}) == 3 and {r["variant"] for r in got} == {"v0", "v5", "v8"}
    assert sum(op == "predict" for op, _ in made[1].seen) == 2  # the recorded item is not evaluated again
    # a torn last line (a kill during its write) is cut and that item evaluated again; never two lines for a unit
    path = out / "recheck-2.jsonl"
    path.write_bytes(path.read_bytes()[:-15])
    assert recheck(tmp_path, source_all, "--variants", "v0,v5,v8", made=made) == 0
    got = records.read_jsonl(path)
    assert len(got) == 3 and len({r["unit"] for r in got}) == 3
    assert sum(op == "predict" for op, _ in made[2].seen) == 1
    meta = records.read_json(out / "recheck-2-meta.json")
    assert [s["exit_reason"] for s in meta["sessions"]] == ["error", "completed", "completed"]
    assert [s["todo"] for s in meta["sessions"]] == [3, 2, 1]


def test_a_reply_whose_train_fails_in_the_recheck_is_tried_again_and_a_recorded_item_needs_no_stored_reply(
        tmp_path, timed_out, source_all, monkeypatch, capsys):
    """F3: a train time-out under the recheck's load answers nothing, so it gets no line and a later session tries
    it again. F4: once an item is recorded, its stored reply is no longer needed to recheck other variants. CI-5: a
    variant asked for is shown even before it has a record."""
    rechecked(tmp_path, timed_out, monkeypatch)
    out, raw = tmp_path / "out" / RUN, tmp_path / "raw" / RUN
    made: list = []
    assert recheck(tmp_path, source_all, "--variants", "v0,v5", made=made, cls=TrainTimesOutOnce) == 1
    got = records.read_jsonl(out / "recheck-2.jsonl")
    v0 = next(u["unit"] for u in units(tmp_path) if u["variant"] == "v0" and u["failure_kind"] == "predict_timeout")
    assert [r["variant"] for r in got] == ["v5"] and got[0]["predict"] == "finished"  # v0's (the first) trained out
    meta = records.read_json(out / "recheck-2-meta.json")
    s = meta["sessions"][-1]
    assert s["not_reached"] == {v0: "train/train_timeout"} and s["done"] == 1
    assert s["exit_reason"] == ("incomplete: 1 items pending (1 failed before predict in this session; a later "
                                "session tries them again)")
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| v0 | 1 | 0 | 1 (1 failed before predict) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |" in summary
    assert "**Not complete**: the last session's exit was incomplete: 1 items pending" in summary
    assert recheck(tmp_path, source_all, "--variants", "v0,v5", made=made) == 0  # tried again, and it finishes
    got = records.read_jsonl(out / "recheck-2.jsonl")
    assert [r["variant"] for r in got] == ["v5", "v0"] and got[1]["predict"] == "finished"
    assert sum(op == "predict" for op, _ in made[1].seen) == 1
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| v0 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 1.40 | 1.40 |" in summary
    assert "**Not complete**" not in summary
    # a recorded item's stored reply removed: adding v8 is not refused for it
    diag.stored_reply(raw, next(u for u in units(tmp_path) if u["unit"] == v0)).unlink()
    capsys.readouterr()
    assert recheck(tmp_path, source_all, "--variants", "v0,v5,v8", "--dry-run", made=made) == 0
    assert "stored replies missing (items to do): none" in capsys.readouterr().out
    assert recheck(tmp_path, source_all, "--variants", "v0,v5,v8", made=made) == 0
    assert [r["variant"] for r in records.read_jsonl(out / "recheck-2.jsonl")] == ["v5", "v0", "v8"]
    # a variant asked for before it has a record gets its row (here: a session stopped before any item)
    rc = diag.read_rechecks(out)[2.0]
    rc = {"records": [r for r in rc["records"] if r["variant"] != "v8"], "meta": rc["meta"]}
    lines = "\n".join(diag._recheck_lines(2.0, rc, units(tmp_path)))
    assert "every unit of v0, v5, v8 that failed" in lines
    assert "| v8 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |" in lines


def test_the_recheck_dry_run_lists_its_items_and_refusals_come_before_anything_is_written(
        tmp_path, timed_out, source_all, monkeypatch, capsys):
    rechecked(tmp_path, timed_out, monkeypatch)
    out, raw = tmp_path / "out" / RUN, tmp_path / "raw" / RUN

    def nothing_written():
        assert not list(out.glob("recheck-*")) and not list(raw.glob("recheck-*"))

    made: list = []
    capsys.readouterr()
    assert recheck(tmp_path, source_all, "--dry-run", made=made) == 0  # default variants: v4, v5, v7, v8
    text = capsys.readouterr().out
    assert "variants: ['v4', 'v5', 'v7', 'v8']" in text and "v5 ds41-high: 1 timed out (1 to do)" in text
    assert "v4 sol-flex: 0 timed out (0 to do)" in text and "v8 luna-flex: 1 timed out (1 to do)" in text
    assert "items: 2 (2 to do)" in text and "stored replies missing (items to do): none" in text
    assert "science hash: same as" in text
    pid = next(u["prompt"] for u in units(tmp_path) if u["failure_kind"] == "predict_timeout")
    assert f"    {pid}: predict limit " in text and "never units.jsonl, costs.csv or a ledger" in text
    assert made == [] and "recheck lock" in text and "machine: ok (n100)" in text
    nothing_written()
    # variants with no predict time-out: listed, then refused before anything is written (F2)
    assert recheck(tmp_path, source_all, "--dry-run", "--variants", "v4", made=made) == 0
    text = capsys.readouterr().out
    assert "items: 0 (0 to do)" in text and "nothing to recheck: no unit of v4 failed on predict_timeout" in text
    with pytest.raises(SystemExit, match="no unit of v4 in run diag-t1 failed on predict_timeout"):
        recheck(tmp_path, source_all, "--variants", "v4", made=made)
    for args, match in ((("--predict-factor", "1.0"), "--predict-factor is above 1"),
                        (("--predict-factor", "2.005"), "in hundredths"), (("--workers", "4"), "--workers is between"),
                        (("--variants", "v9"), "--variants must be distinct ids")):
        with pytest.raises(SystemExit, match=match):
            recheck(tmp_path, source_all, *args, made=made)
    with pytest.raises(SystemExit, match="no diagnostic run"):
        diag.main(["recheck", "--run-id", "diag-none"], roots=droots(tmp_path, source_all))
    real = config.science_hash
    monkeypatch.setattr(config, "science_hash", lambda kind, repo=None: "changed")
    with pytest.raises(SystemExit, match="science code changed"):
        recheck(tmp_path, source_all, made=made)
    monkeypatch.setattr(config, "science_hash", real)
    # N100 source loops on the 285H: the dry run shows the refusal, a recheck refuses
    assert recheck(tmp_path, source_all, "--dry-run", made=made, host="h285") == 0
    assert "machine: REFUSED: machine: the run is for machine 'n100'" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="machine: the run is for machine 'n100'"):
        recheck(tmp_path, source_all, made=made, host="h285")
    u = next(x for x in units(tmp_path) if x["variant"] == "v5" and x["failure_kind"] == "predict_timeout")
    diag.stored_reply(raw, u).unlink()
    with pytest.raises(SystemExit, match="stored replies missing"):
        recheck(tmp_path, source_all, made=made)
    assert made == []
    nothing_written()


def hw_recheck(v, i, predict, x=None, status="failed", stage=None, kind=None, V=None, T=None, as_recorded=True):
    """A recheck line of the hand-worked example (incumbent V 0.5, T 0.6); ``x``: predict seconds over the limit."""
    return {"unit": f"{v}/L/a{i:04d}", "variant": v, "prompt": f"L/a{i:04d}", "factor": 2.0, "predict": predict,
            "predict_seconds_x": x, "censored": predict == "timed_out",
            "time_needed_x": x if predict == "finished" else None, "limit_as_recorded": as_recorded,
            "status": status, "failure_stage": stage, "failure_kind": kind, "V_ll": V, "T_ll": T,
            "dV": None if V is None else 0.5 - V, "dT_ll": None if T is None else 0.6 - T,
            "would_accept": status == "valid"}


def test_the_recheck_summary_on_a_hand_worked_example(tmp_path):
    """v5 timed out on prompts 1-5: at 2x prompt 1 finishes in 1.2x (valid), prompt 2 in 0.9x (then impure), prompt 3
    times out again, prompt 4 finishes a fraction of a second past the scaled limit (valid; the last bin), prompt 5
    fails in predict (its limit recomputed differs from the recorded one); v7's prompt 1 failed in train before
    predict in the one session (no line: pending); v8 was asked for and had no time-out."""
    p, u = hw_prompt, hw_unit
    sample = [p(i) for i in range(1, 6)]
    units_ = [u("v5", i, True, "predict_timeout") for i in range(1, 6)] + \
             [u("v7", 1, True, "predict_timeout")] + [u("v7", i, False) for i in range(2, 6)] + \
             [u("v8", i, False) for i in range(1, 6)]
    recs = [hw_recheck("v5", 1, "finished", 1.2, "valid", V=0.45, T=0.58),
            hw_recheck("v5", 2, "finished", 0.9, stage="predict", kind="impure"),
            hw_recheck("v5", 3, "timed_out", 2.0, stage="predict", kind="predict_timeout"),
            hw_recheck("v5", 4, "finished", 2.0004, "valid", V=0.44, T=0.57),
            hw_recheck("v5", 5, "error", 0.1, stage="predict", kind="predict_error", as_recorded=False)]
    rmeta = {"variants": ["v5", "v7", "v8"],
             "sessions": [{"started_utc": "2026-10-08T10:00:00.1+00:00", "ended_utc": "2026-10-08T12:30:59.9+00:00",
                           "workers": 3, "exit_reason": "incomplete: 1 items pending (1 failed before predict in this "
                                                        "session; a later session tries them again)",
                           "not_reached": {"v7/L/a0001": "train/train_timeout"}}]}
    meta = {"run_id": "d", "source_run": "s", "args": {"per_loop": 4, "frontier_prompts": 2, "variants": ["v5", "v7"]},
            "variants": {}}
    text = diag.summarise(meta, sample, units_, {2.0: {"records": recs, "meta": rmeta}})
    i = text.index("## Timed-out replies at 2x the predict limit (offline recheck)")
    sec = text[i:text.index("## Returned models")]
    assert sec.split("\n")[2] == ("Evidence about the current limit, not a proposed change: loosening it would be a "
                                  "separate design proposal.")
    assert "every unit of v5, v7, v8 that failed on predict_timeout" in sec and "`recheck-2.jsonl`" in sec
    assert "censored at the scaled limit" in sec and "reads the clock every 0.2 s" in sec
    assert ("Recheck sessions (UTC): 2026-10-08 10:00-12:30, 3 at once. The run's own evaluations ran at other "
            "times") in sec
    assert "**Not complete**: the last session's exit was incomplete: 1 items pending" in sec
    assert ("| variant | timed-out units | rechecked | not rechecked yet | predict finished | timed out again | failed "
            "in predict (not a time-out) | up to 1x | 1-1.25x | 1.25-1.5x | 1.5-2x | median time needed (finished) | "
            "most |") in sec
    # finished at 0.9, 1.2 and 2.0004 (past the scaled limit: in the last bin, open at the top); median 1.2
    assert "| v5 | 5 | 5 | 0 | 3 | 1 | 1 (predict/predict_error 1) | 1 | 1 | 0 | 1 | 1.20 | 2.00 |" in sec
    assert "| v7 | 1 | 0 | 1 (1 failed before predict) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |" in sec
    assert "| v8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |" in sec
    assert ("| all | 6 | 5 | 1 (1 failed before predict) | 3 | 1 | 1 (predict/predict_error 1) | 1 | 1 | 0 | 1 | 1.20 "
            "| 2.00 |") in sec
    # of those that finished: prompts 1 and 4 valid (dV 0.05, 0.06; dT 0.02, 0.03), prompt 2 impure
    assert "| v5 | 3 | 2 | 1 (predict/impure 1) | 0.4450 | 0.5750 | 0.0550 | 0.0250 | 2 |" in sec
    assert "| v7 | 0 | 0 | 0 |  |  |  |  | 0 |" in sec and "| v8 | 0 | 0 | 0 |  |  |  |  | 0 |" in sec
    assert "(1 of 5)" in sec and "- The rechecks time each reply once, at another time than the run's own" in text
    assert "for 4 of 5 records: **1 differ, so their time needed is not against the limit they timed out at.**" in sec
    assert diag._binned([0.5, 1.0, 1.0001, 2.0, 2.0004], diag._bins(2.0)) == [2, 1, 0, 2]
    assert [b[0] for b in diag._bins(2.0)] == ["up to 1x", "1-1.25x", "1.25-1.5x", "1.5-2x"]
    assert [b[0] for b in diag._bins(1.25)] == ["up to 1x", "1-1.25x"]
    assert [b[0] for b in diag._bins(4.0)] == ["up to 1x", "1-1.25x", "1.25-1.5x", "1.5-2x", "2-3x", "3-4x"]
    assert diag.recheck_tag(2.0) == "2" and diag.recheck_tag(1.25) == "1.25"
    assert "Timed-out replies" not in diag.summarise(meta, sample, units_)
    # without its meta file: the variants with records only, no sessions line
    bare = "\n".join(diag._recheck_lines(2.0, {"records": recs, "meta": None}, units_))
    assert "every unit of v5 that failed" in bare and "Recheck sessions" not in bare and "| v8 |" not in bare
    # read_rechecks: records and meta by factor; a records file with no line and no meta file is skipped
    records.append_jsonl(tmp_path / "recheck-2.jsonl", recs[0])
    records.write_json(tmp_path / "recheck-2-meta.json", rmeta, tmp_path)
    (tmp_path / "recheck-3.jsonl").write_text("", encoding="utf-8")
    records.close_jsonl()
    assert diag.read_rechecks(tmp_path) == {2.0: {"records": [recs[0]], "meta": rmeta}}
    # the scaled job: the rule is linear in its three settings, so scaling them scales the limit by the factor
    pt = config.DEFAULTS["predict_time"]
    for n in (200, 6000, 1_043_000):
        assert rules.predict_timeout_s(n, **{k: 2.0 * x for k, x in pt.items()}) == pytest.approx(
            2.0 * rules.predict_timeout_s(n, **pt))


# the Haiku 5.5 test: v9s on another run's frozen sample, paired cross-run, and the switching rule ------------------
SRC_H = "diag-t1h"


def test_v9s_is_haiku_at_medium_with_the_speed_line_on_every_prompt():
    v = diag.VARIANTS["v9s"]
    q = {"id": "L/a0001", "params": {}, "prompt_bytes": 50_000, "b_refused": None, "rank": 30}
    prov, p = diag.call_for(diag.Unit(v, q))
    assert (prov.name, p) == ("anthropic", providers.CallParams(HAIKU, 16000, "medium", "default"))
    assert (v.name, v.speed_line, v.b_lines, v.frontier, v.default, v.base, v.max_tokens) == \
           ("haiku-medium-S", True, False, False, False, None, 16000)
    assert "v9s" not in diag.DEFAULT_VARIANTS and v.vs_frontier
    assert diag.variant_setting("v9s", [q])["setting"] == f"{HAIKU} default medium + speed line"
    assert diag.MODEL_NOTES["v9s"][0] == "closed weights" and '"medium" sent, the default' in diag.MODEL_NOTES["v9s"][1]
    assert [u.v.id for u in diag.units_of([q], ["v9s"], 20)] == ["v9s"]  # every prompt, not only v4's
    nbytes = diag.unit_bytes(diag.Unit(v, q))
    assert nbytes == 50_000 + len((diag.B_LINE_2 + "\n").encode("utf-8"))
    # the worst case: every input token at the dearest input rate (the 1-hour cache write), max tokens (the
    # convention is pinned since 2026-10-13: reasoning counts inside max_tokens) and the dearest geo multiplier
    # (1.1x, inference_geo "us")
    want = 1.1 * ((nbytes + budget.TEMPLATE_TOKENS) * 0.20 + 16000 * 0.50) / 1e6
    assert diag.unit_bound(diag.Unit(v, q), nbytes) == pytest.approx(want)
    # the per-try hold prices the dearest model the provider lists (llm.reply_bound_usd): Sonnet 5.5 since the
    # exploratory arm's registry row (2026-11-30), at max tokens of output (its convention pinned the same day)
    assert diag.try_bound(diag.Unit(v, q), nbytes) == pytest.approx(
        1.1 * ((nbytes + budget.TEMPLATE_TOKENS) * 4.00 + 16000 * 10.00) / 1e6)
    assert (diag.SWITCH_NEW, diag.SWITCH_REF, diag.CROSS_REFS) == ("v9s", "v8s", ("v8s", "v7s", "v4s", "v0"))


def delta_csv(tmp: Path, sample_json: Path) -> Path:
    """A delta_floor.csv for the test instance (its card hash from the frozen specs), headroom term 0.001."""
    specs = records.read_json(sample_json)["specs"]
    keys = {(s["instance_id"], s["card_hash"]) for s in specs.values()}
    f = tmp / "delta_floor.csv"
    f.write_text("instance_id,family,card_hash,headroom_nats,mc_se_headroom,ref_name,delta_headroom_term\n"
                 + "".join(f"{i},test,{h},0.1,0.001,ref,0.001\n" for i, h in sorted(keys)), encoding="utf-8")
    return f


def hroots(tmp: Path, kit) -> diag.Roots:
    return replace(droots(tmp, kit), delta_csv=tmp / "delta_floor.csv")


def run_from(tmp: Path, kit, *args, variants: str | None = "v9s", src: str = RUN, run_id: str = SRC_H, fault=None,
             git=CLEAN) -> int:
    """A session of a --sample-from run on the fakes (no --source-run, --per-loop or --frontier-prompts)."""
    return diag.main(["run", "--run-id", run_id, "--sample-from", src,
                      *(["--variants", variants] if variants is not None else []), "--calls-in-flight", "1", *args],
                     roots=hroots(tmp, kit), git_state=lambda: dict(git), data=kit.data,
                     evaluator_factory=FakeSandboxEvaluator, fault=fault, sleep=lambda s: None)


def copies(raw: Path) -> dict[str, bytes]:
    return {f.relative_to(raw).as_posix(): f.read_bytes() for f in sorted((raw / "prompts").rglob("*.json"))}


@pytest.fixture
def sourced(tmp_path, source, api):
    """A finished source run (v0 and v8s on 4 prompts) and its delta_floor.csv."""
    assert run(tmp_path, source, variants="v0,v8s") == 0
    delta_csv(tmp_path, tmp_path / "out" / RUN / "sample.json")
    return tmp_path


def test_a_sample_from_run_reuses_the_frozen_prompts_and_pairs_cross_run(sourced, source, api, capsys):
    tmp, out, new = sourced, sourced / "out" / RUN, sourced / "out" / SRC_H
    kept = {f: f.read_bytes() for f in out.iterdir()}
    src_bytes, n0, rows0 = (out / "sample.json").read_bytes(), len(api.requests), rows(sourced)
    capsys.readouterr()
    assert run_from(tmp, source, "--dry-run") == 0
    text = capsys.readouterr().out
    digest = hashlib.sha256(src_bytes).hexdigest()
    assert f"sample: {RUN}'s frozen sample (its sample.json sha256 {digest}); every stored prompt copy checked " \
           "against it: byte-identical" in text
    assert "v9s haiku-medium-S 4 (4 to do, $" in text and len(api.requests) == n0 and not new.exists()
    assert run_from(tmp, source) == 0
    # the sample: the source's prompts and specs as stored, its arguments, and where it came from
    frozen, src = records.read_json(new / "sample.json"), records.read_json(out / "sample.json")
    assert frozen["prompts"] == src["prompts"] and frozen["specs"] == src["specs"]
    assert frozen["source_root"] == src["source_root"]
    assert frozen["args"] == {"source_run": source.run_id, "per_loop": 4, "variants": ["v9s"],
                              "frontier_prompts": 20, "sample_from": RUN}
    sf = {"run_id": RUN, "sample_sha256": digest, "prompts": 4, "prompts_used": None}
    assert frozen["sample_from"] == sf
    assert copies(tmp / "raw" / SRC_H) == copies(tmp / "raw" / RUN) and len(copies(tmp / "raw" / RUN)) == 4
    meta = records.read_json(new / "meta.json")
    assert meta["sample_from"] == sf and meta["source_run"] == source.run_id and meta["run_id"] == SRC_H
    assert meta["exit_reason"] == "completed" and meta["units_done"] == meta["units_total"] == 4
    assert list(meta["variants"]) == ["v9s"] and meta["variants"]["v9s"]["setting"] == \
        f"{HAIKU} default medium + speed line"
    # the requests: Anthropic's format, the speed line in the system string, the same user messages
    sent = api.requests[n0:]
    assert len(sent) == 4 and all(q["url"] == "https://api.anthropic.com/v1/messages" for q in sent)
    msgs = [records.read_json(tmp / "raw" / RUN / "prompts" / p["loop_id"] / f"a{p['a']:04d}.json")["messages"]
            for p in src["prompts"]]
    want = {m[1]["content"]: diag.insert_speed(m[0]["content"]) for m in msgs}
    for q in sent:
        p = q["payload"]
        assert set(p) == {"model", "max_tokens", "system", "messages", "thinking", "output_config"}
        assert (p["model"], p["max_tokens"], p["thinking"], p["output_config"]) == \
               (HAIKU, 16000, {"type": "adaptive"}, {"effort": "medium"})
        assert p["system"] == want[p["messages"][-1]["content"]] and len(p["messages"]) == 1
        assert p["system"].count(diag.B_LINE_2) == 1 and diag.B_LINE_1 not in p["system"]
        assert q["unredirected"] == {"X-api-key": FAKE_KEY} and q["headers"]["Anthropic-version"] == "2023-06-01"
    # its own units, ledger and costs.csv rows; the same replies give the source's v0 outcomes
    got = units(tmp, SRC_H)
    v0 = {u["prompt"]: u for u in units(tmp) if u["variant"] == "v0"}
    assert sorted(u["unit"] for u in got) == sorted(f"v9s/{p['id']}" for p in src["prompts"])
    for u in got:
        assert (u["status"], u["failure_kind"]) == (v0[u["prompt"]]["status"], v0[u["prompt"]]["failure_kind"])
        assert u["call"]["provider"] == "anthropic" and u["call"]["reasoning_reported"] is True
        assert u["call"]["cost_usd_list"] == pytest.approx((5000 * 0.10 + 3000 * 0.50) / 1e6)
    new_rows = rows(tmp)[len(rows0):]
    assert rows(tmp)[:len(rows0)] == rows0 and len(new_rows) == 4
    assert {(r["run_id"], r["arm"], r["provider"], r["model_returned"], r["price_source_date"], r["experiment"])
            for r in new_rows} == {(SRC_H, "haiku-medium-S", "anthropic", HAIKU, "2026-10-08", "proposer-diagnostic")}
    led = budget.Ledger(diag.ledger_path(hroots(tmp, source), SRC_H), owner=False)
    assert led.header["experiment"] == "proposer-diagnostic" and not led.unbatched()
    # the summary: its own tables, then the cross-run pairs and the switching rule
    summary = (new / "summary.md").read_text(encoding="utf-8")
    assert "| v9s | " in summary and "closed weights" in summary
    assert f"## Cross-run: paired against {RUN}'s variants" in summary
    assert f"`{digest[:16]}` when this run copied it; now the same" in summary
    for ref in ("v8s", "v0"):
        assert f"| v9s vs {RUN}:{ref}: any failure | 4 | " in summary and f"| v9s vs {RUN}:{ref} | 4 | " in summary
    assert f"{RUN}'s variants: v8s {providers.GPT_LUNA} flex medium + speed line; v0 " in summary
    assert f"(v7s, v4s not in {RUN})" in summary and "When each ran (units committed, UTC): v9s 2026-" in summary
    assert f"| {RUN}:v8s | " in summary and "| v9s vs v0" not in summary
    sec = summary[summary.index("## Switching rule (results/decisions.md, 2026-10-08)"):]
    assert "Paired on the prompts both evaluated (valid or failed): 4 of the source sample's 4." in sec
    # the same replies: no discordant pair, so condition 1 fails; equal failure rates; Haiku at standard price costs
    # 0.002 per call against luna's 0.00103 at Flex (3,000 fresh, 1,000 cached, 2,000 written, 3,000 out)
    assert "b = 0 (only v9s a real improvement), c = 0" in sec and "p = 1. " in sec
    luna = (3000 * 0.05 + 1000 * 0.005 + 2000 * 0.0625 + 3000 * 0.25) / 1e6
    assert f"| billed estimate $/call (source) | 0.002000 (list) | {luna:.6f} (list) |" in sec
    assert "**Verdict: luna stays** (condition 1 does not hold)." in sec
    assert f"- The cross-run pairs set this run's units against {RUN}'s" in summary
    summary.encode("cp1252")  # `harness.diag summary` prints it: a redirected Windows console is cp1252
    # every writer of summary.md writes the same; the source run is untouched; the key is in no file
    capsys.readouterr()
    assert diag.main(["summary", "--run-id", SRC_H], roots=hroots(tmp, source)) == 0
    assert (new / "summary.md").read_text(encoding="utf-8") == summary
    assert all(f.read_bytes() == b for f, b in kept.items())
    assert [p for p in tmp.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []


def test_a_sample_from_run_is_refused_on_any_changed_or_missing_prompt_and_on_conflicting_arguments(sourced, source,
                                                                                                   api):
    tmp, n0, rows0 = sourced, len(api.requests), rows(sourced)
    raw = tmp / "raw" / RUN

    def refused(match: str, *args, run_id: str = SRC_H, **kw):
        with pytest.raises(SystemExit, match=match):
            run_from(tmp, source, *args, run_id=run_id, **kw)
        assert len(api.requests) == n0 and rows(tmp) == rows0
        assert not (tmp / "out" / run_id).exists() and not (tmp / "loops" / run_id).exists()

    first = sorted((raw / "prompts").rglob("*.json"))[0]
    good = first.read_bytes()
    obj = records.read_json(first)
    obj["messages"][1]["content"] += " "  # one byte more in a user message
    records.write_json(first, obj, raw / "tmp")
    refused("its stored copy differs from the frozen sample's prompt")
    refused("its stored copy differs", "--dry-run")
    obj = records.read_json(first)
    obj["messages"][1]["content"] = obj["messages"][1]["content"][:-1]
    obj["prompt_sha256"] = "0" * 64  # the messages restored, the recorded hash not
    records.write_json(first, obj, raw / "tmp")
    refused("its stored copy differs")
    first.unlink()
    refused("no stored prompt copy")
    for junk in (b"{not json", b"[1, 2]", b'"a string"', bytes([0xFF, 0xFE])):  # refused, never a traceback
        first.write_bytes(junk)
        refused("its stored copy is unreadable")
    first.write_bytes(good)
    refused("needs --variants", variants=None)
    refused("--per-loop 3 differs from diag-t1's frozen sample", "--per-loop", "3")
    refused("--frontier-prompts 2 differs", "--frontier-prompts", "2")
    refused("--prompts must be at least 1", "--prompts", "0")
    refused("names this run", src=SRC_H)
    refused("no frozen sample", src="diag-none")
    refused("must be a diagnostic run id", src="pilot-f1")
    with pytest.raises(SystemExit, match="applies to a --sample-from run only"):
        run(tmp, source, "--prompts", "1", run_id="diag-t3")
    assert run_from(tmp, source, "--per-loop", "4") == 0  # the source's own value is accepted


def test_a_sample_from_run_resumes_without_paying_twice_and_refuses_a_changed_source(sourced, source, api):
    tmp = sourced
    n0 = len(api.requests)
    with pytest.raises(Crash):
        run_from(tmp, source, fault=crash_at("after_reply", 2))
    assert len(units(tmp, SRC_H)) == 1 and len(api.requests) == n0 + 2
    sample_bytes = (tmp / "out" / SRC_H / "sample.json").read_bytes()
    with pytest.raises(SystemExit, match="was started with"):  # without --sample-from: not this run's arguments
        run(tmp, source, variants="v9s", run_id=SRC_H)
    with pytest.raises(SystemExit, match="was started with"):
        run_from(tmp, source, "--prompts", "2")
    src_sample = tmp / "out" / RUN / "sample.json"
    good = src_sample.read_bytes()
    src_sample.write_bytes(good.replace(b'"args"', b'"note": 1,\n "args"', 1))
    with pytest.raises(SystemExit, match="sample.json changed since run diag-t1h copied it"):
        run_from(tmp, source)
    src_sample.write_bytes(good)
    assert len(api.requests) == n0 + 2
    assert run_from(tmp, source, variants=None) == 0  # the first session's variants by default
    got = units(tmp, SRC_H)
    assert len(got) == 4 and len({u["unit"] for u in got}) == 4 and len(api.requests) == n0 + 4
    assert all(u["calls"] == 1 for u in got) and (tmp / "out" / SRC_H / "sample.json").read_bytes() == sample_bytes
    meta = records.read_json(tmp / "out" / SRC_H / "meta.json")
    assert [s["exit_reason"] for s in meta["sessions"]] == ["error", "completed"]
    assert meta["sample_from"]["sample_sha256"] == hashlib.sha256(good).hexdigest()
    assert run_from(tmp, source) == 0 and len(api.requests) == n0 + 4  # finished: no call at all


def test_a_sample_from_probe_uses_the_first_prompts_and_keeps_the_whole_sample(sourced, source, api):
    tmp, n0 = sourced, len(api.requests)
    assert run_from(tmp, source, "--prompts", "1", run_id="diag-t1h-probe") == 0
    out = tmp / "out" / "diag-t1h-probe"
    frozen = records.read_json(out / "sample.json")
    first = next(p for p in frozen["prompts"] if p["rank"] == 0)
    assert len(frozen["prompts"]) == 4 and frozen["args"]["prompts"] == 1
    assert frozen["sample_from"]["prompts_used"] == 1 and len(copies(tmp / "raw" / "diag-t1h-probe")) == 4
    assert [u["prompt"] for u in units(tmp, "diag-t1h-probe")] == [first["id"]] and len(api.requests) == n0 + 1
    meta = records.read_json(out / "meta.json")
    assert meta["units_done"] == meta["units_total"] == 1 and meta["exit_reason"] == "completed"
    # the prompts it used, and the source sample's size beside them
    assert meta["prompts"] == 1 and meta["sample_from"]["prompts"] == 4 and meta["sample_from"]["prompts_used"] == 1
    summary = (out / "summary.md").read_text(encoding="utf-8")
    head = f"Source run `{source.run_id}`: 1 prompts (the first 1 in sample order of {RUN}'s frozen sample of 4: a probe)"
    assert f"{head}, 1 of 1 units finished." in summary and "per loop, spread over" not in summary
    assert f"| v9s vs {RUN}:v8s: any failure | 1 | " in summary
    assert "of the source sample's 4." in summary and "provisional: 1 of the 4 pairs" in summary


def sw_sample(n: int) -> list[dict]:
    return [{**hw_prompt(i), "instance_id": "I", "prompt_sha256": f"h{i}", "rank": i - 1} for i in range(1, n + 1)]


def sw_unit(v: str, i: int, status: str = "valid", dT: float | None = 0.0005, cost: float = 0.001,
            finish: str = "stop", when: str = "2026-10-08T10:00:00") -> dict:
    """A units.jsonl line of the switching-rule examples: valid with ``dT`` (incumbent minus proposal), or failed
    (a predict time-out)."""
    failed = status == "failed"
    return {"unit": f"{v}/L/a{i:04d}", "variant": v, "prompt": f"L/a{i:04d}", "instance_id": "I", "status": status,
            "failure_stage": "predict" if failed else None, "failure_kind": "predict_timeout" if failed else None,
            "cause": "predict_timeout" if failed else None, "V_ll": None if failed else 0.45,
            "T_ll": None if failed else 0.6 - dT, "dV": None if failed else 0.05, "dT_ll": None if failed else dT,
            "would_accept": not failed, "calls": 1, "worst_case_rows": 0, "cost_usd": cost,
            "committed_utc": when + ".000000+00:00",
            "call": {"cost_usd_list": cost, "cost_usd_provider": None, "output_tokens": 100, "reasoning_tokens": 50,
                     "seconds": 2.0, "model_requested": "m", "model_returned": "m", "served_tier": "default",
                     "finish_reason": finish, "flags": []}}


def sw_cross(sample: list[dict], src_units: list[dict], delta: dict | None = None) -> dict:
    return {"run_id": "src", "units": src_units, "settings": {"v8s": {"setting": "luna flex medium + speed line"}},
            "science": {"llm": "old"}, "recorded_sha256": "abc", "sample_sha256": "abc",
            "prompts": {p["id"]: p["prompt_sha256"] for p in sample}, "source_prompts": len(sample),
            "delta": {"I": 0.001} if delta is None else delta, "delta_problems": []}


SW_META = {"run_id": "d", "source_run": "s", "args": {"per_loop": 5, "frontier_prompts": 20, "variants": ["v9s"]},
           "variants": {"v9s": {"setting": "haiku default medium + speed line"}},
           "science_hash_now": {"llm": "new"}, "sample_from": {"run_id": "src", "sample_sha256": "abc"}}


def switch(new: list[dict], ref: list[dict], n: int = 20, delta: dict | None = None) -> str:
    sample = sw_sample(n)
    text = diag.summarise(SW_META, sample, new, None, sw_cross(sample, ref, delta))
    return text[text.index("## Switching rule"):]


def sw_side(v, real, fail, cost, real_dT=0.002, other=0.0005):
    """20 units of ``v``: failed on ``fail``, dT ``real_dT`` on ``real``, else ``other``."""
    return [sw_unit(v, i, "failed", cost=cost) if i in fail else
            sw_unit(v, i, dT=real_dT if i in real else other, cost=cost) for i in range(1, 21)]


def test_the_switching_rule_on_hand_worked_examples():
    """20 prompts, δ headroom term 0.001. v9s: real improvements (dT 0.002) on prompts 1-7, valid but not real (dT
    0.0005) on 8-17, predict time-outs on 18-20. v8s: valid with dT exactly 0.001 (not above the term: not real) on
    1-7, 0.0005 on 8-17, time-outs on 18-20. b = 7, c = 0: exact two-sided McNemar p = 2 x (1/2)^7 = 2/128."""
    assert diag.mcnemar_exact(7, 0) == pytest.approx(2 / 128) and diag.mcnemar_exact(6, 1) == pytest.approx(0.125)
    fails = range(18, 21)
    haiku = sw_side("v9s", range(1, 8), fails, 0.002)
    luna = sw_side("v8s", range(1, 8), fails, 0.001, real_dT=0.001)  # dT exactly at the term: not real
    sec = switch(haiku, luna)
    assert "Paired on the prompts both evaluated (valid or failed): 20 of the source sample's 20." in sec
    assert "| real improvements | 7/20 = 0.35 [0.18, 0.57] | 0/20 = 0.00 [0.00, 0.16] |" in sec
    assert "| failures | 3/20 = 0.15 [0.05, 0.36] | 3/20 = 0.15 [0.05, 0.36] |" in sec
    assert f"b = 7 (only v9s a real improvement), c = 0 (only src:v8s); exact McNemar p = {2 / 128:.4g}. " \
           "Condition 1 **holds**." in sec and "p = 0.01562" in sec
    # cost: attempts 100 / 0.85 = 117.6 on both sides; $ per loop 0.2353 and 0.1176: ratio 2.00
    assert "| attempts per loop | 117.6 | 117.6 |" in sec and "| $ per loop | 0.2353 | 0.1176 |" in sec
    assert "v9s / src:v8s per loop: 2.00. Condition 2 **holds**." in sec and "(the same reading)" in sec
    assert "difference +0.0 points. Condition 3 **holds**." in sec
    assert "**Verdict: switch** (all three conditions hold)." in sec
    assert "Exploratory: not pre-registered and not a gate. The in-loop rates will differ" in sec
    # the cross-run rows of the same units: no difference in failures, so b = c = 0
    full = diag.summarise(SW_META, sw_sample(20), haiku, None, sw_cross(sw_sample(20), luna))
    assert "| v9s vs src:v8s: any failure | 20 | 0.15 | 0.15 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 |" in full
    assert "(v7s, v4s, v0 not in src)" in full and "now the same" in full
    # (1) fails: v8s also real on prompts 7 and 8 -> b = 6, c = 1, p = 2 x 8/128 = 0.125
    luna1 = sw_side("v8s", (7, 8), fails, 0.001)
    sec = switch(haiku, luna1)
    assert "b = 6 (only v9s a real improvement), c = 1 (only src:v8s); exact McNemar p = 0.125. Condition 1 " \
           "**does not hold** (p >= 0.05)." in sec
    assert "**Verdict: luna stays** (condition 1 does not hold)." in sec
    # ... and with luna ahead (b = 0, c = 2: p = 0.5)
    sec = switch(sw_side("v9s", (), fails, 0.002), sw_side("v8s", (1, 2), fails, 0.001))
    assert "exact McNemar p = 0.5. Condition 1 **does not hold** (p >= 0.05; v9s not ahead)." in sec
    # (2) fails: Haiku at 4x luna's $ per call (the same failure rate): ratio 4.00
    sec = switch(sw_side("v9s", range(1, 8), fails, 0.004), luna)
    assert "per loop: 4.00. Condition 2 **does not hold**." in sec and "**Verdict: luna stays** (condition 2 " in sec
    # (3) fails: 6 failures against 3 (15 points); exactly 10 points (5 against 3) holds
    sec = switch(sw_side("v9s", range(1, 8), range(15, 21), 0.002), luna)
    assert "difference +15.0 points. Condition 3 **does not hold**." in sec
    assert "**Verdict: luna stays** (condition 3 does not hold)." in sec
    assert "difference +10.0 points. Condition 3 **holds**." in switch(sw_side("v9s", range(1, 8), range(16, 21),
                                                                              0.002), luna)
    # the 150-attempt cap: luna fails 7 (raw 153.8 attempts), Haiku 9 (181.8): both capped at 150; at $0.0029 per
    # call Haiku's 0.435 is within 3 x luna's 0.15, but not without the cap (0.527 against 0.462)
    sec = switch(sw_side("v9s", range(1, 8), range(12, 21), 0.0029), sw_side("v8s", (), range(14, 21), 0.001))
    assert "| attempts per loop | 150.0 (capped) | 150.0 (capped) |" in sec
    assert "Condition 2 **holds**. Without the 150-attempt cap" in sec and "(**the readings differ**)" in sec
    # refusals are counted on each side
    refusing = [sw_unit("v9s", 1, "failed", finish="content_filter")] + haiku[1:]
    assert "(finish_reason content_filter; an empty reply, a reply failure): v9s 1, src:v8s 0." in switch(refusing,
                                                                                                        luna)
    # not evaluable: no δ term for the instance, or no v8s in the source
    assert "**Verdict: not evaluated** (no delta headroom term for I" in switch(haiku, luna, delta={})
    assert "**Verdict: not evaluated** (src has no v8s units; no prompt both evaluated)." in switch(haiku, [])
    # a run without v9s gets the cross-run pairs but no switching rule; a run without sample_from neither
    plain = diag.summarise(SW_META, sw_sample(20), [{**u, "variant": "v8s", "unit": "v8s/" + u["prompt"]}
                                                    for u in haiku], None, sw_cross(sw_sample(20), luna))
    assert "## Cross-run" in plain and "## Switching rule" not in plain
    assert "Cross-run" not in diag.summarise(SW_META, sw_sample(20), haiku)


def test_the_switching_rules_loop_formula_is_analysis_diag_proposers():
    """The switching rule's cost per loop is analysis/diag_proposers.py's formula: its K and attempt cap, kept in
    diag.py (so diag.py's recorded hash covers them), equal that file's, and the attempts per loop agree with its
    rows' below the cap, at it and above it (20 prompts: more than 6.67 failures pass the 150-attempt cap)."""
    from analysis import diag_proposers as dp

    assert (diag.LOOP_K, diag.LOOP_MAX_ATTEMPTS) == (dp.K, dp.MAX_ATTEMPTS) == (100, 150)
    assert diag.LOOP_FORMULA_SRC == "analysis/diag_proposers.py" and (REPO_ROOT / diag.LOOP_FORMULA_SRC).is_file()
    for k in (0, 3, 6, 7, 12, 19):
        side = diag._switch_side([sw_unit("v9s", i, "failed" if i <= k else "valid") for i in range(1, 21)],
                                 {"I": 0.001})
        row = dp.Row("v9s", "", 20, k, 20 - k, 0, 0, None, 20, 0.001, 0.001, None, 0)
        assert (side["raw_attempts"], side["attempts"]) == pytest.approx((row.raw_attempts, row.attempts)), k
        assert (side["attempts"] == diag.LOOP_MAX_ATTEMPTS) is row.capped, k


def test_an_unreported_reasoning_count_is_never_shown_as_a_plain_zero():
    """A call whose usage carried no reasoning count (recorded False: a Messages API reply without thinking_tokens)
    is shown as "not reported" in the cost table, and left out of the hidden-output and ceiling columns."""
    def unit(i: int, reported: bool | None, reply_fail: bool = False) -> dict:
        u = sw_unit("v9s", i)
        u["call"].update(output_tokens=4000, reasoning_tokens=0 if reported is False else 3990)
        if reported is not None:
            u["call"]["reasoning_reported"] = reported
        if reply_fail:
            u.update(status="failed", failure_stage="reply", failure_kind="empty_reply", cause="reply")
        return u

    def rows(units: list[dict]) -> tuple[str, str, str]:
        text = diag.summarise(SW_META, sw_sample(4), units)
        cost = next(x for x in text.splitlines() if x.startswith("| v9s | ") and "| 0.00100 |" in x)
        tok = text[text.index("## Token accounting"):text.index("## Timing")]
        return cost.split(" | ")[7], next(x for x in tok.splitlines() if x.startswith("| v9s | ")), tok

    mean, tok, note = rows([unit(i, False, reply_fail=i == 1) for i in range(1, 5)])
    assert mean == "not reported" and diag.UNREPORTED_NOTE in note
    assert tok.endswith("| 0/0 (1 without a count) |  |") and "| 0/4 |" in tok  # 0/4: the reasoning count column
    mean, tok, note = rows([unit(1, True, reply_fail=True), unit(2, False, reply_fail=True), unit(3, True),
                            unit(4, False)])
    assert mean == "3990 (2 not reported)" and diag.UNREPORTED_NOTE in note
    assert tok.endswith("| 1/1 (1 without a count) | 3990 (2/2) |") and "| 2/4 |" in tok
    # every count reported, or none recorded (units before round 2): as before, without the note
    for reported in (True, None):
        mean, tok, note = rows([unit(i, reported, reply_fail=i == 1) for i in range(1, 5)])
        assert mean == "3990" and diag.UNREPORTED_NOTE not in note
        assert tok.endswith("| 1/1 | 3990 (4/4) |")


def test_the_committed_round3_summary_regenerates_byte_identically_but_for_its_pin_and_licence_notes(tmp_path):
    """diag-20261007's summary.md, regenerated from its committed files in a temp copy with this code: no change but
    two caveat lines. Its pin note now states each entry's pin status as the registry holds it (GLM-5.3 and gpt-6-luna
    were pinned on 2026-10-08, after the run's calls), where the record says the round-2 entries are not pinned; its
    licence note now gives PLAN §6.5 as it stands since 2026-10-08 (a closed-weight primary), where the record says
    primary arms use open-weight models. The committed file is a record and is not rewritten."""
    src = REPO_ROOT / "results" / "diag" / "diag-20261007"
    shutil.copytree(src, tmp_path / "out" / "diag-20261007")
    assert diag.main(["summary", "--run-id", "diag-20261007"],
                     roots=diag.Roots(out=tmp_path / "out", raw=tmp_path / "raw")) == 0
    old = (src / "summary.md").read_bytes().decode("utf-8").split("\n")
    new = (tmp_path / "out" / "diag-20261007" / "summary.md").read_bytes().decode("utf-8").split("\n")
    differ = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
    assert len(new) == len(old) and len(differ) == 2
    j = differ[1]
    assert old[j] == ("- Licences differ (the round-2 models block): a custom licence or closed weights may rule a "
                      "model out as a primary arm (PLAN §6.5: primary arms use open-weight models); nothing here "
                      "chooses an arm.")
    assert new[j] == f"- {diag.LICENCE_NOTE}" and "closed-weight" in new[j] and "open-weight models)" not in new[j]
    i = differ[0]
    tail = "Each model ran at one effort setting, and the settings are not matched across models"
    assert old[i].startswith("- The round-2 entries are not pinned: their returned model strings") and tail in old[i]
    status, unpinned = diag.pin_status(["v5", "v6", "v7", "v8", "v5s", "v7s", "v8s"])
    assert unpinned and new[i] == (f"- Registry pin status when this summary was written (harness/providers.py; a pin "
                                   f"may postdate these calls): {status}. The diagnostic refuses no returned model "
                                   "either way (redirects are flagged above), and what is not pinned (returned model "
                                   "strings, token conventions) is only what these calls show. "
                                   + old[i][old[i].index(tail):])


# the second-proposer diagnostic (approved by the researcher on 2026-10-20, results/decisions.md D1-D9) --------------
SP_RUN = "diag-sp1"
SOURCE_LUNA = "pilot-luna-20261010"
EFFORT_REASONING = {"low": 100, "medium": 800, "high": 1500, "max": 3000}


def test_glm_flash_is_registered_at_its_list_price_unpinned_with_its_three_efforts():
    """D4/D8: GLM-5.3-Flash on DeepInfra at the undiscounted list $0.15 / $0.03 / $0.50 (its model API page, read
    2026-10-19), efforts low, high and max only (its model card: max when unset or anything else), not pinned."""
    prov, m = providers.get("deepinfra"), providers.GLM_FLASH
    assert m == "zai-org/GLM-5.3-Flash"
    pr = prov.price(m, "default")
    assert (pr.input, pr.cached, pr.output, pr.cache_write) == (0.15, 0.03, 0.50, None)
    assert pr.source_url == "https://api.deepinfra.com/models/zai-org/GLM-5.3-Flash" and pr.source_date == "2026-10-19"
    assert prov.tiers(m) == ["default"] and prov.price_date(m, "default") == "2026-10-19"
    assert prov.expected_returned_model[m] is None and prov.reasoning_in_completion[m] is None
    assert prov.efforts[m] == frozenset({"low", "high", "max"})
    for e in ("low", "high", "max"):
        prov.check_effort(m, e)
    for e in ("medium", None, "xhigh"):
        with pytest.raises(providers.ProviderError, match="would run at another effort"):
            prov.check_effort(m, e)
    spec = SimpleNamespace(label="flash", provider="deepinfra", model=m, reasoning_effort="high", tier="default",
                           expected_returned_model=None)
    with pytest.raises(providers.ProviderError, match="not pinned"):
        providers.check_paid(spec)
    # unpinned: the worst case is at twice max tokens; a reply bound stays GLM-5.3's, the dearest DeepInfra model
    assert llm.reply_bound_usd(m, 10_256, 16000, prov) == pytest.approx((10_256 * 0.90 + 16000 * 4.00) / 1e6)
    assert llm.worst_case_usd(m, 1, 10_256, 32000, prov) == pytest.approx((10_256 * 0.15 + 32000 * 0.50) / 1e6)
    for model in (providers.DEEPSEEK, providers.GPT_OSS, providers.DEEPSEEK41, providers.MIMO, providers.GLM):
        assert llm.reply_bound_usd(model, 10_256, 16000, prov) == pytest.approx(
            max(llm.worst_case_usd(x, 1, 10_256, 16000 * (1 if prov.reasoning_in_completion.get(x) else 2), prov)
                for x in (model, providers.GLM)))  # GLM-5.3 stays the dearest: the new entry moves no bound


def test_the_setup_is_d3_and_d4_and_the_new_variants_run_only_in_it():
    st = diag.SETUPS[diag.SP_SETUP]
    assert diag.SP_SETUP == "second-proposer"
    assert {k: st[k] for k in ("source_run", "per_loop", "frontier_prompts", "milestone", "max_usd",
                               "operational_only")} == {"source_run": SOURCE_LUNA, "per_loop": 2, "frontier_prompts": 8,
                                                        "milestone": "M1", "max_usd": 20.0, "operational_only": True}
    want = {"v8": ("openai", LUNA, "flex", "medium", "R0"), "v7": ("deepinfra", GLM, "default", "high", "R1"),
            "v10": ("deepinfra", GLM, "default", "low", "C1"),
            "v11": ("deepinfra", providers.GLM_FLASH, "default", "high", "C2"),
            "v5": ("deepinfra", DS41, "default", "high", "C3"),
            "v3": ("deepinfra", providers.GPT_OSS, "default", "medium", "C4"),
            "v12": ("anthropic", HAIKU, "default", "medium", "C5"),
            "v11l": ("deepinfra", providers.GLM_FLASH, "default", "low", "C2's probe twin")}
    assert sorted(st["variants"]) == sorted(want) and st["variants"] == [v for v in diag.VARIANTS if v in want]
    for v, (prov, model, tier, effort, role) in want.items():
        x = diag.VARIANTS[v]
        assert (x.provider, x.model, x.tier, x.effort, diag.ROLES[v], x.max_tokens) == (prov, model, tier, effort, role,
                                                                                       16000)
        assert not x.b_lines and not x.speed_line and x.frontier == (v == "v11l")  # no line inserted (D4)
        assert (v in diag.DEFAULT_VARIANTS) == (v in ("v3", "v5", "v7", "v8"))  # a new run's default set unchanged
    assert diag.CANDIDATES == ("v10", "v11", "v5", "v3", "v12") and diag.SP_REF == "v7"
    assert diag.PROBED == {"v10": ("v10", "v7"), "v11": ("v11l", "v11")}  # (lower, higher effort) of one model
    assert {v: diag.LICENCES[v][1] for v in want} == {"v8": False, "v7": True, "v10": True, "v11": True, "v5": True,
                                                      "v3": True, "v12": False, "v11l": True}
    # the former twin at max (diag-20261020, diag-20261021) keeps its meaning, outside the setup
    old = diag.VARIANTS["v11p"]
    assert (old.model, old.effort, old.name, old.frontier) == (providers.GLM_FLASH, "max", "glmflash-max", True)
    assert "v11p" not in st["variants"] and "v11p" in diag.SETUP_ONLY and diag.PROBE_TWINS == ("v11l", "v11p")
    c = diag.choice_rule_constants()
    assert (c["glm_loop_usd"], c["fit60_usd"], c["fit40_usd"], c["max_failure_rate"], c["max_cut_rate"],
            c["max_median_call_s"], c["max_client_timeouts"], c["loop_k"], c["loop_max_attempts"], c["haiku_p"]) == \
        (6.85, 2.89, 4.33, 0.25, 0.05, 300.0, 1, 100, 150, 0.05)


def setup_kit(tmp_path_factory, loop_data, name: str, run_id: str = SOURCE_LUNA):
    """A finished scripted loop like the luna pilot's: its prompts carry the speed line and the 80% headroom line
    (rendered by today's template), its requests luna's call parameters."""
    kit = LoopKit(tmp_path_factory.mktemp(name), loop_data,
                  {"K": 6, "max_attempts": 12, "accept_predict_headroom": 0.8}, run_id=run_id)
    kit.loop().run()
    kit.replies = {}
    luna = {"provider": "openai", "model": LUNA, "tier": "flex", "reasoning_effort": "medium", "max_tokens": 16000,
            "temperature": None, "expected_models": [LUNA]}
    for ad in sorted(kit.loop_dir().glob("attempts/a*")):
        if not (ad / "request.json").is_file():
            continue
        req = records.read_json(ad / "request.json")
        req["parameters"] = {"kind": "llm", "call": dict(luna)}
        records.write_json(ad / "request.json", req, kit.loop_dir() / "tmp")
        resp = records.read_json(ad / f"response-{req['try']}.json")
        kit.replies[req["messages"][1]["content"]] = (resp["content"], resp["finish_reason"])
    records.close_jsonl()
    return kit


@pytest.fixture(scope="module")
def luna_source(tmp_path_factory, loop_data):
    return setup_kit(tmp_path_factory, loop_data, "diag_luna_source")


def setup_api(monkeypatch, kit, same_effort: bool = False, flash_runs: dict | None = None) -> FakeAPI:
    """Every request answered with the source attempt's reply; a Chat Completions reply reasons by its effort (low 100,
    high 1,500, max 3,000 tokens), or 1,000 at every effort (``same_effort``: an effort that does not take effect), or
    GLM-5.3-Flash runs an effort as another (``flash_runs``, e.g. {"high": "max"}: the model card's fallback)."""
    fake = fake_api(monkeypatch, kit)

    def answer(req):
        payload = json.loads(req.data)
        if req.full_url.endswith("/v1/messages") or "input" in payload:
            return fake.answer(req)
        content, finish = kit.replies[payload["messages"][-1]["content"]]
        effort = payload.get("reasoning_effort") or "max"
        if flash_runs and payload["model"] == providers.GLM_FLASH:
            effort = flash_runs.get(effort, effort)
        r = 1000 if same_effort else EFFORT_REASONING[effort]
        return ("body", chat_body(content=content, finish=finish, model=payload["model"], reasoning=r,
                                  completion=r + 300))

    fake.default = answer
    return fake


@pytest.fixture
def sp8(monkeypatch):
    """The setup at 8 prompts per loop, the first 6 the probe's (the test source is one loop of 8 sampled attempts:
    the probe's sign test can reach p < 0.05, and two prompts are left after it)."""
    monkeypatch.setitem(diag.SETUPS, diag.SP_SETUP, {**diag.SETUPS[diag.SP_SETUP], "per_loop": 8,
                                                     "frontier_prompts": 6})


def srun(tmp: Path, kit, *args, run_id: str = SP_RUN, git=CLEAN, fault=None) -> int:
    """A session of the second-proposer setup on the fakes."""
    return diag.main(["run", "--run-id", run_id, "--setup", diag.SP_SETUP, "--calls-in-flight", "1", *args],
                     roots=droots(tmp, kit), git_state=lambda: dict(git), data=kit.data,
                     evaluator_factory=FakeSandboxEvaluator, fault=fault, sleep=lambda s: None)


def json_keys(obj) -> set[str]:
    """Every key of every object nested in ``obj``."""
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in json_keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in json_keys(v)}
    return set()


def committed_keys(out: Path) -> set[str]:
    """The keys of every JSON object in a run's committed files (json and jsonl)."""
    got: set[str] = set()
    for f in sorted(out.iterdir()):
        if f.suffix == ".json":
            got |= json_keys(records.read_json(f))
        elif f.suffix == ".jsonl":
            got |= json_keys(records.read_jsonl(f))
    return got


def test_a_setup_run_probes_first_then_commits_operational_fields_only(tmp_path, luna_source, monkeypatch, sp8,
                                                                       capsys):
    api = setup_api(monkeypatch, luna_source)
    out, raw = tmp_path / "out" / SP_RUN, tmp_path / "raw" / SP_RUN
    # before the probe a session with the probed candidates is refused, before anything is written
    with pytest.raises(SystemExit, match=r"has not shown that v10, v11's effort setting takes effect"):
        srun(tmp_path, luna_source)
    assert not api.requests and not out.exists()
    # the probe session: v7, v10, v11 and v11l on the 6 probe prompts (rank < 6) only
    assert srun(tmp_path, luna_source, "--probe") == 0
    us = units(tmp_path, SP_RUN)
    assert sorted({u["variant"] for u in us}) == ["v10", "v11", "v11l", "v7"] and len(us) == 24
    probe = diag.probe_check(records.read_json(out / "sample.json")["prompts"], us, 6)
    assert {c: (r["verdict"], r["pairs"], r["lower"], r["measure"]) for c, r in probe.items()} == \
        {"v10": ("takes effect", 6, 6, "reasoning_tokens"), "v11": ("takes effect", 6, 6, "reasoning_tokens")}
    # the full session: every other unit; nothing called twice
    n = len(api.requests)
    assert srun(tmp_path, luna_source) == 0
    us = units(tmp_path, SP_RUN)
    assert len(us) == 8 * 7 + 6 and len(api.requests) == n + 8 * 7 + 6 - 24
    meta = records.read_json(out / "meta.json")
    assert meta["exit_reason"] == "completed" and meta["units_total"] == 62 and meta["setup"] == diag.SP_SETUP
    assert (meta["milestone"], meta["run_cap_usd"], meta["operational_only"], meta["milestone_cap_usd"]) == \
        ("M1", 20.0, True, 110.0)
    assert meta["roles"]["v7"] == "R1" and meta["choice_rule"] == diag.choice_rule_constants()
    assert [s["probe"] for s in meta["sessions"]] == [True, False]
    # nothing committed holds an outcome field; the raw files hold them
    keys = committed_keys(out)
    assert not keys & diag.OUTCOME_KEYS, keys & diag.OUTCOME_KEYS
    for u in us:
        assert set(u) <= diag.OPERATIONAL_KEYS and u["try_log"] and u["try_log"][-1]["kind"] == "call"
    sample = records.read_json(out / "sample.json")
    assert all("parent" not in p and "orig" not in p for p in sample["prompts"]) and len(sample["prompts"]) == 8
    assert sample["args"]["setup"] == diag.SP_SETUP and sample["args"]["max_usd"] == 20.0
    held = records.read_json(raw / diag.SAMPLE_OUTCOMES)["prompts"]
    assert set(held) == {p["id"] for p in sample["prompts"]} and all("V_ll" in h["parent"] for h in held.values())
    hidden = records.read_jsonl(raw / diag.RAW_OUTCOMES)
    assert sorted(h["unit"] for h in hidden) == sorted(u["unit"] for u in us)
    valid = {u["unit"] for u in us if u["status"] == "valid"}
    assert valid and all("V_ll" in h and "would_accept" in h and "dT_ll" in h for h in hidden if h["unit"] in valid)
    assert meta["totals"]["cpu_core_hours"] == pytest.approx(sum(h.get("cpu_seconds") or 0.0 for h in hidden) / 3600)
    # the summary reads no outcome field: the same text with every outcome field merged back in, at any value
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert text == diag.summarise_operational(meta, sample["prompts"], us)
    by = {h["unit"]: h for h in hidden}
    merged = [{**u, **{k: v for k, v in by[u["unit"]].items() if k != "committed_utc"},
               "V_ll": 9.9, "T_ll": 9.9, "dT_ll": 9.9, "dV": 9.9, "would_accept": True} for u in us]
    full = [{**p, **held[p["id"]]} for p in sample["prompts"]]
    assert diag.summarise_operational(meta, full, merged) == text
    for k in sorted(diag.OUTCOME_KEYS - {"dV"}) + ["mean V", "mean T", "mean dT", "would be accepted",
                                                    "real improvement"]:
        assert k not in text, k  # "dV" is named once, in the line that says it is not printed
    assert "| v10 (C1) | v10 vs v7 | 6 of 6 | 6 | reasoning tokens | 0.01562 | takes effect |" in text
    assert "## The choice rule (D5-D7" in text and "The rule's reading" in text
    # costs.csv and the ledger carry the run's milestone and cap
    assert {r["milestone"] for r in rows(tmp_path)} == {"M1"} and {r["run_id"] for r in rows(tmp_path)} == {SP_RUN}
    header = budget.Ledger(tmp_path / "loops" / SP_RUN / budget.LEDGER, owner=False).header
    assert (header["milestone"], header["max_usd"], header["experiment"]) == ("M1", 20.0, diag.EXPERIMENT)
    # neither a recheck nor analysis/diag_proposers.py reads an operational-only run
    with pytest.raises(SystemExit, match="operational-only"):
        diag.main(["recheck", "--run-id", SP_RUN, "--variants", "v7"], roots=droots(tmp_path, luna_source),
                  git_state=lambda: dict(CLEAN), data=luna_source.data, evaluator_factory=FakeSandboxEvaluator)
    from analysis import diag_proposers as dp
    with pytest.raises(SystemExit, match="operational-only"):
        dp.main(["--run", SP_RUN, "--root", str(tmp_path / "out")])
    # the summary command rewrites the same text
    assert diag.main(["summary", "--run-id", SP_RUN], roots=droots(tmp_path, luna_source)) == 0
    assert (out / "summary.md").read_text(encoding="utf-8") == text


def test_a_probe_that_shows_no_effect_holds_its_candidate_and_the_others_run(tmp_path, luna_source, monkeypatch, sp8):
    api = setup_api(monkeypatch, luna_source, same_effort=True)
    assert srun(tmp_path, luna_source, "--probe") == 0
    n = len(api.requests)
    for args in ((), ("--variants", "v3,v10")):
        with pytest.raises(SystemExit, match="has not shown that v10"):
            srun(tmp_path, luna_source, *args)
    assert len(api.requests) == n
    assert srun(tmp_path, luna_source, "--variants", "v3") == 0  # a candidate without a probe runs
    assert {u["variant"] for u in units(tmp_path, SP_RUN)} == {"v7", "v10", "v11", "v11l", "v3"}
    text = (tmp_path / "out" / SP_RUN / "summary.md").read_text(encoding="utf-8")
    assert "| v10 (C1) | v10 vs v7 | 6 of 6 | 0 | reasoning tokens | 1 | not shown |" in text


def test_a_crash_between_the_raw_outcomes_and_the_units_line_is_evaluated_again_without_a_call(
        tmp_path, luna_source, monkeypatch, sp8):
    api = setup_api(monkeypatch, luna_source)
    with pytest.raises(Crash):
        srun(tmp_path, luna_source, "--probe", fault=crash_at("after_outcomes", 2))
    n, first = len(api.requests), units(tmp_path, SP_RUN)
    assert len(first) == 1
    assert srun(tmp_path, luna_source, "--probe") == 0
    us = units(tmp_path, SP_RUN)
    assert len(us) == 24 and len(api.requests) == n + 22  # the crashed unit's stored reply is not asked again
    hidden = records.read_jsonl(tmp_path / "raw" / SP_RUN / diag.RAW_OUTCOMES)
    assert len(hidden) == 25 and len({h["unit"] for h in hidden}) == 24


def test_the_setup_refuses_other_arguments_variants_and_prompts_without_its_lines(tmp_path, source, luna_source,
                                                                                    monkeypatch, sp8, capsys):
    setup_api(monkeypatch, luna_source)
    for args, match in ((("--per-loop", "3"), "--per-loop 3 differs from the second-proposer setup's 8"),
                        (("--max-usd", "25"), "differs from the second-proposer setup's 20.0"),
                        (("--milestone", "M3"), "differs from the second-proposer setup's 'M1'"),
                        (("--variants", "v0"), "not among the second-proposer setup's variants"),
                        (("--variants", "v4s"), "not among"),
                        (("--probe", "--variants", "v7"), "leave --variants out"),
                        (("--sample-from", "diag-x"), "takes no --sample-from")):
        with pytest.raises(SystemExit, match=match):
            srun(tmp_path, luna_source, *args)
    for v in diag.SETUP_ONLY:  # the setup's own variants run nowhere else
        with pytest.raises(SystemExit, match="run only in the second-proposer setup"):
            run(tmp_path, source, variants=v)
    with pytest.raises(SystemExit, match="--probe is the second-proposer setup's effort probe"):
        run(tmp_path, source, "--probe")
    with pytest.raises(SystemExit, match="takes no --sample-from"):
        run(tmp_path, source, "--operational-only", "--sample-from", "diag-x", variants="v0")
    assert not (tmp_path / "out").exists() and not (tmp_path / "costs.csv").exists()
    # prompts without the speed and headroom lines (the older template): the dry run counts them, a paid session
    # refuses before anything is written
    monkeypatch.setitem(diag.SETUPS, diag.SP_SETUP, {**diag.SETUPS[diag.SP_SETUP], "source_run": source.run_id,
                                                     "per_loop": 4})
    capsys.readouterr()
    assert srun(tmp_path, source, "--dry-run") == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("lines the prompts must carry"))
    assert "speed line missing or repeated in 4, 80% headroom line in 4, no stored copy 0, of 4 prompts" in line
    with pytest.raises(SystemExit, match="must each carry one speed line"):
        srun(tmp_path, source, "--probe")
    assert not (tmp_path / "out").exists() and not (tmp_path / "costs.csv").exists()


def test_the_dry_run_shows_the_setup_its_composition_cap_and_probe(tmp_path, luna_source, monkeypatch, sp8, capsys):
    setup_api(monkeypatch, luna_source)
    assert srun(tmp_path, luna_source, "--dry-run") == 0
    got = capsys.readouterr().out
    assert ("run settings: setup second-proposer; milestone M1 (cap $110.00); run cap $20.00; operational only: "
            "yes") in got
    assert "composition: 8 prompts from 1 loops; by n: 200 8; by instance: " in got
    assert "speed line missing or repeated in 0, 80% headroom line in 0, no stored copy 0, of 8 prompts" in got
    assert "effort probe: v10 (C1) not run" in got and "probe gate: v10, v11 cannot run" in got
    assert "run cap $20.00: this run's recorded spend $0.0000 + this session's worst case $" in got and "fits" in got
    assert "V_ll" not in got and "T_ll" not in got
    assert not (tmp_path / "out").exists() and not (tmp_path / "costs.csv").exists()


def test_the_per_run_cap_refuses_a_batch_or_a_try_that_could_pass_it(tmp_path, source, api, capsys):
    """--max-usd: the run's recorded spend (its costs.csv rows and unbatched ledger calls) plus the remaining worst
    case must fit it at start, and the per-try guard's room is at most what it leaves."""
    with pytest.raises(SystemExit, match=r"would pass its cap \$0\.01 \(--max-usd\)"):
        run(tmp_path, source, "--max-usd", "0.01")
    assert not api.requests and not (tmp_path / "out").exists()
    assert run(tmp_path, source, "--max-usd", "0.01", "--dry-run") == 0
    assert "run cap $0.01: this run's recorded spend $0.0000 + this session's worst case $0.0129 = $0.0129: DOES NOT " \
           "FIT" in capsys.readouterr().out
    # the batch fits at the requested model's worst case, but a try's guard holds GLM-5.3's bound: none is sent
    assert run(tmp_path, source, "--max-usd", "0.02") == 1
    assert not api.requests and records.read_json(tmp_path / "out" / RUN / "meta.json")["exit_reason"] == "budget"
    assert records.read_json(tmp_path / "out" / RUN / "meta.json")["run_cap_usd"] == 0.02
    with pytest.raises(SystemExit, match="was started with max_usd 0.02"):
        run(tmp_path, source, "--max-usd", "1")
    # this run's own costs.csv rows count against it; another run's do not
    row = {c: "" for c in llm.COLUMNS}
    row.update(run_id="diag-cap", milestone="M1", cost_usd_list="0.999")
    llm.append_row(row, tmp_path / "costs.csv")
    llm.append_row({**row, "run_id": "diag-other", "cost_usd_list": "5"}, tmp_path / "costs.csv")
    assert diag.run_spend(droots(tmp_path, source), "diag-cap") == pytest.approx(0.999)
    with pytest.raises(SystemExit, match=r"recorded spend \$0\.9990 \+ the remaining units' worst case"):
        run(tmp_path, source, "--max-usd", "1", run_id="diag-cap")
    assert run(tmp_path, source, "--max-usd", "1", run_id="diag-fine") == 0


def test_a_run_keeps_its_milestone_and_settles_older_ledgers_at_theirs(tmp_path, source, api):
    """A run booked under another milestone writes it in its ledger header, costs.csv rows and meta.json; its paid
    start settles an older M1 diagnostic's tries at M1 (a module-wide milestone would have refused that ledger)."""
    with pytest.raises(Crash):
        run(tmp_path, source, fault=crash_at("after_request", 1), run_id="diag-old")
    assert budget.Ledger(tmp_path / "loops" / "diag-old" / budget.LEDGER, owner=False).header["milestone"] == "M1"
    assert not rows(tmp_path)
    assert run(tmp_path, source, "--milestone", "M3", run_id="diag-m3") == 0
    got = rows(tmp_path)
    assert {r["run_id"]: r["milestone"] for r in got} == {"diag-old": "M1", "diag-m3": "M3"}
    assert budget.Ledger(tmp_path / "loops" / "diag-m3" / budget.LEDGER, owner=False).header["milestone"] == "M3"
    meta = records.read_json(tmp_path / "out" / "diag-m3" / "meta.json")
    assert meta["milestone"] == "M3" and meta["milestone_cap_usd"] == budget.MILESTONE_CAPS["M3"]
    assert records.read_json(tmp_path / "out" / "diag-m3" / "sample.json")["args"]["milestone"] == "M3"
    assert budget.spend_summary(tmp_path / "loops", "M3", tmp_path / "costs.csv").milestone == pytest.approx(
        sum(budget.row_spend(r) for r in got if r["milestone"] == "M3"))
    with pytest.raises(SystemExit, match="was started with milestone 'M3'"):
        run(tmp_path, source, "--milestone", "M1", run_id="diag-m3")
    with pytest.raises(SystemExit, match="is milestone M1 with run cap None, not M3"):
        diag.Accounts(tmp_path / "loops" / "diag-old" / budget.LEDGER, "diag-old", tmp_path / "costs.csv", "M3")
    records.close_jsonl()
    # an older run without the new arguments resumes as before (M1, no cap)
    assert run(tmp_path, source, run_id="diag-old") == 0
    assert records.read_json(tmp_path / "out" / "diag-old" / "meta.json")["milestone"] == "M1"


def test_each_try_records_how_it_ended_and_a_call_at_the_client_timeout(tmp_path, source, api):
    """A transport error after sending that names a time-out (or lasts the provider's HTTP time-out) is a call at the
    client's time-out (D5's bar 4); the try log keeps each try's kind and end in units.jsonl."""
    api.script = [("raise", TimeoutError("timed out")), ("raise", OSError("connection reset"))]
    assert run(tmp_path, source, variants="v0", per_loop=1) == 0
    log = units(tmp_path)[0]["try_log"]
    assert [(t["try"], t["kind"], t.get("error_kind"), t.get("client_timeout")) for t in log] == \
        [(0, "unknown", "transport", True), (1, "unknown", "transport", False), (2, "call", None, False)]
    assert log[0]["timeout_s"] == 600.0 and log[2]["finish_reason"] == "stop" and log[2]["seconds"] >= 0
    e = llm.LLMError("request to deepinfra failed: OSError: x", maybe_billed=True, kind="transport")
    assert diag.try_end(e, 596.0, 600.0)["client_timeout"] and not diag.try_end(e, 590.0, 600.0)["client_timeout"]
    assert not diag.try_end(llm.LLMError("HTTP 504", maybe_billed=True, kind="server", status=504), 600.0,
                            600.0)["client_timeout"]
    m = diag.op_metrics(units(tmp_path))
    assert (m["tries"], m["timeouts"], m["error_kinds"], m["tries_unrecorded"]) == (3, 1, {"transport": 2}, 0)


def test_the_sign_test_and_the_probe_verdicts_on_hand_worked_examples():
    assert diag.sign_p(7, 8) == 9 / 256 and diag.sign_p(6, 8) == 37 / 256 and diag.sign_p(8, 8) == 1 / 256
    assert diag.sign_p(5, 5) == 1 / 32 and diag.sign_p(6, 6) == 1 / 64 and diag.sign_p(4, 4) == 1 / 16
    assert diag.sign_p(0, 0) == 1.0 and diag.sign_p(0, 3) == 1.0
    sample = [{"id": f"p{i}", "rank": i} for i in range(10)]

    def u(v, i, tokens, reported=True, flags=()):
        return {"variant": v, "prompt": f"p{i}", "status": "valid",
                "call": {"reasoning_tokens": tokens, "output_tokens": tokens + 500, "reasoning_reported": reported,
                         "flags": list(flags)}}

    def check(lo, hi, frontier=8, **kw):
        us = [u("v10", i, x, **kw) for i, x in lo.items()] + [u("v7", i, x) for i, x in hi.items()]
        return diag.probe_check(sample, us, frontier)["v10"]

    eight = range(8)
    r = check({i: 100 for i in eight}, {i: 1500 if i else 100 for i in eight})  # a tie counts against: 7 of 8
    assert (r["verdict"], r["pairs"], r["lower"], r["p"]) == ("takes effect", 8, 7, 9 / 256)
    r = check({i: 100 for i in eight}, {i: 1500 if i > 1 else 50 for i in eight})  # 6 of 8: p = 0.145
    assert (r["verdict"], r["lower"]) == ("not shown", 6)
    assert check({}, {i: 1 for i in eight})["verdict"] == "not run"
    assert check({i: 1 for i in range(7)}, {i: 2 for i in eight})["verdict"] == "incomplete"
    r = check({i: 100 for i in eight}, {i: 900 for i in eight}, reported=False)  # no count: output tokens
    assert r["measure"] == "output_tokens" and r["lower"] == 8
    r = check({i: 100 for i in eight}, {i: 900 for i in eight}, flags=(llm.USAGE_MISSING,))  # no priced pair
    assert (r["pairs"], r["verdict"]) == (0, "not shown")
    assert diag.probe_check(sample, [], 8)["v11"]["pair"] == ("v11l", "v11")


def cr_units(v: str, n: int = 4, failed: int = 0, api: int = 0, cut: int = 0, usd: float = 0.01, secs: float = 60.0,
             timeouts: int = 0, fail_at: tuple = (), reasoning: int = 1) -> list[dict]:
    """``n`` units of variant ``v`` on prompts p0..: ``failed`` failures (the first ``cut`` of them cut at max tokens;
    at the prompts ``fail_at`` if given), then ``api`` API-error units; each call at ``usd`` list and ``secs``."""
    where = list(fail_at) or list(range(failed + api))
    out = []
    for i in range(n):
        k = where.index(i) if i in where else None
        status = "valid" if k is None else "failed" if k < failed else "api_error"
        u = {"unit": f"{v}/p{i}", "variant": v, "prompt": f"p{i}", "status": status, "instance_id": "pool-000",
             "cost_usd": usd, "worst_case_rows": 0,
             "try_log": [{"try": 0, "kind": "unknown", "error_kind": "transport", "client_timeout": True,
                          "seconds": 600.0}] * (i < timeouts) + [{"try": 1, "kind": "call", "seconds": secs}]}
        if status == "failed":
            u.update(failure_stage="reply" if k < cut else "train", failure_kind="truncated" if k < cut else "error")
        if status != "api_error":
            u["call"] = {"cost_usd_list": usd, "cost_usd_provider": None, "seconds": secs, "flags": [],
                         "finish_reason": "length" if status == "failed" and k < cut else "stop",
                         "reasoning_tokens": reasoning, "reasoning_reported": True, "output_tokens": 2,
                         "input_tokens": 3,
                         "cached_input_tokens": 0, "model_requested": v, "model_returned": v,
                         "tier_requested": "default", "served_tier": "default"}
        out.append(u)
    return out


OK_PROBE = {"v10": {"verdict": "takes effect"}, "v11": {"verdict": "takes effect"}}


def rule(us: list[dict], n: int = 4, probe: dict = OK_PROBE) -> dict:
    """The choice rule over prompts p0..p(n-1) with the probe's verdicts (both taking effect by default)."""
    return diag.choice_rule(us, [f"p{i}" for i in range(n)], probe)


def test_the_choice_rule_on_hand_worked_examples():
    """D5: s = 6.85 / R1's one-step cost per loop; projected = attempts x list $/call x s; four bars; ranking. D6 and
    D7 as decided on 2026-10-20."""
    ref = cr_units("v7", usd=0.05, secs=100.0)  # f = 0: 100 attempts x $0.05 = $5.00 one-step, so s = 1.37
    us = (ref + cr_units("v10", failed=1, usd=0.01, secs=50.0)  # f 0.25: 133.3 x 0.01 x 1.37 = $1.83, 60 loops
          + cr_units("v11", usd=0.015)  # 100 x 0.015 x 1.37 = $2.06, 60 loops
          + cr_units("v5", failed=2)  # f 0.5 > 0.25: bar 2
          + cr_units("v3", failed=1, cut=1)  # 1 of 4 replies cut > 5%: bar 3
          + cr_units("v12", usd=0.012)  # closed weights, 60 loops
          + cr_units("v8", usd=0.001))
    r = rule(us)
    rows = r["rows"]
    assert r["s"] == pytest.approx(6.85 / 5.0)
    assert rows["v10"]["attempts"] == pytest.approx(400 / 3) and rows["v10"]["projected"] == pytest.approx(
        400 / 3 * 0.01 * 1.37)
    assert rows["v7"]["projected"] == pytest.approx(6.85) and not rows["v7"]["eligible"]  # R1 itself: a reference
    assert rows["v5"]["bars"] == [True, False, True, True] and rows["v3"]["bars"] == [True, True, False, True]
    assert r["eligible"] == ["v10", "v11", "v12"] and r["ranked"] == ["v11", "v10", "v12"]  # fewer failures first
    assert r["best_open"] == "v11" and r["haiku"]["clear"] is False and r["pick"] == "v11" and not r["ties"]
    # bar 2 counts API errors; bar 4 counts calls at the client time-out (at most one) and the median call
    us2 = ref + cr_units("v10", failed=1, api=1) + cr_units("v11", timeouts=2) + cr_units("v5", secs=301.0)
    r2 = rule(us2)
    assert r2["rows"]["v10"]["f"] == 0.5 and r2["rows"]["v10"]["bars"][1] is False
    assert r2["rows"]["v11"]["timeouts"] == 2 and r2["rows"]["v11"]["bars"][3] is False
    assert r2["rows"]["v5"]["bars"][3] is False and r2["eligible"] == [] and r2["pick"] is None
    assert "stop and ask (D7)" in r2["why"]
    # D6: Haiku's 60-loop fit where the best open-weight candidate fits only 40
    us3 = ref + cr_units("v11", usd=0.025) + cr_units("v12", usd=0.012)  # v11 $3.43: 40 loops; v12 $1.64: 60
    r3 = rule(us3)
    assert r3["rows"]["v11"]["fit"] == "40" and r3["ranked"] == ["v12", "v11"] and r3["best_open"] == "v11"
    assert r3["haiku"]["fit"] and r3["pick"] == "v12" and "separate yes" in r3["why"]
    # D6: significantly fewer failures, paired (exact McNemar, two-sided p < 0.05 with Haiku ahead): 6 discordant
    # pairs all one way give p = 2 / 64 = 0.03125; both fit 60, so D5's order alone would keep the open candidate
    us4 = (cr_units("v7", n=24, usd=0.05) + cr_units("v11", n=24, failed=6, usd=0.01)
           + cr_units("v12", n=24, usd=0.012))
    r4 = rule(us4, 24)
    h = r4["haiku"]
    assert r4["ranked"] == ["v11", "v12"] and (h["b"], h["c"], h["p"]) == (0, 6, 2 / 64) and h["fewer_failures"]
    assert r4["pick"] == "v12"
    # 5 discordant pairs (p = 0.0625) is not significant: the open-weight candidate stays
    r5 = rule(cr_units("v7", n=24, usd=0.05) + cr_units("v11", n=24, failed=5, usd=0.01)
              + cr_units("v12", n=24, usd=0.012), 24)
    assert r5["haiku"]["p"] == 2 / 32 and not r5["haiku"]["clear"] and r5["pick"] == "v11"
    # Haiku the only eligible: picked, for the researcher's separate yes
    r6 = rule(ref + cr_units("v12", usd=0.012) + cr_units("v11", failed=3))
    assert r6["eligible"] == ["v12"] and r6["pick"] == "v12" and r6["haiku"] is None and "separate yes" in r6["why"]
    # R1 with no priced call: s is not computable, so nothing is eligible
    r7 = rule(cr_units("v7", api=4) + cr_units("v10"))
    assert r7["s"] is None and r7["rows"]["v10"]["projected"] is None and r7["pick"] is None
    # an exact tie on all seven criteria: flagged, the list order decides
    r8 = rule(ref + cr_units("v5", usd=0.01) + cr_units("v3", usd=0.01))
    assert r8["ranked"] == ["v5", "v3"] and r8["ties"] == [("v5", "v3")]
    # a candidate without a unit for every prompt, or whose probe does not show its effort, is left out; the reading
    # is final once R1 and each candidate have every prompt, or a candidate is left out by a finished probe
    assert r["final"] and r8["final"] is False  # r8: C1, C2 and C5 have no units
    r9 = rule(ref + cr_units("v10", n=2) + cr_units("v11") + cr_units("v5") + cr_units("v3") + cr_units("v12"))
    assert r9["rows"]["v10"]["left_out"] == ["incomplete: 2 of 4 prompts"] and "v10" not in r9["eligible"]
    assert r9["final"] is False
    held = {"v10": {"verdict": "takes effect"}, "v11": {"verdict": "not shown"}}
    r10 = rule(ref + cr_units("v10") + cr_units("v11", n=1) + cr_units("v5") + cr_units("v3") + cr_units("v12"),
               probe=held)
    assert r10["rows"]["v11"]["left_out"] == ["incomplete: 1 of 4 prompts", "effort probe not shown"]
    assert r10["final"] and r10["eligible"] == ["v10", "v5", "v3", "v12"]
    r11 = rule(us, probe={"v10": {"verdict": "incomplete"}})
    assert r11["rows"]["v10"]["left_out"] == ["effort probe incomplete"]
    assert r11["rows"]["v11"]["left_out"] == ["effort probe not run"]
    # the summary of a setup run: six probe prompts, the probe passing for C1 and C2, the rule's reading as computed
    tokens = {"v7": 1000, "v10": 100, "v11": 1500, "v11l": 100}
    six = (cr_units("v7", n=6, usd=0.05, reasoning=1000) + cr_units("v10", n=6, failed=1, reasoning=100)
           + cr_units("v11", n=6, usd=0.015, reasoning=tokens["v11"]) + cr_units("v11l", n=6, reasoning=100)
           + cr_units("v5", n=6, failed=3) + cr_units("v3", n=6, failed=1, cut=1) + cr_units("v12", n=6, usd=0.012)
           + cr_units("v8", n=6, usd=0.001))
    sample = [{"id": f"p{i}", "rank": i, "loop_id": "L", "n_val": 200, "instance_id": "pool-000"} for i in range(6)]
    meta = {"run_id": "diag-x", "source_run": SOURCE_LUNA, "setup": diag.SP_SETUP, "units_total": 48,
            "args": {"variants": diag.SETUPS[diag.SP_SETUP]["variants"], "frontier_prompts": 8, "setup": diag.SP_SETUP},
            "exit_reason": "completed", "milestone": "M1", "run_cap_usd": 20.0}
    text = diag.summarise_operational(meta, sample, six)
    got = diag.choice_rule(six, [p["id"] for p in sample], diag.probe_check(sample, six, 8))
    assert got["pick"] == "v11" and got["final"] and got["s"] == pytest.approx(6.85 / 5.0)
    assert "**The rule's reading**: v11 (C2" in text and "s = 1.3700." in text
    assert "| v5 | C3 | 0.500 | 150.0 (capped) |" in text and "| v11l | C2's probe twin |" in text
    assert "| v11 (C2) | v11l vs v11 | 6 of 6 | 6 | reasoning tokens | 0.01562 | takes effect |" in text
    assert "probe twin |" in text.split("| v11l | C2's probe twin | 0.000 |")[1].split("\n")[0]
    # an operational-only run outside the setup: the operational tables only
    plain = diag.summarise_operational({**meta, "setup": None, "args": {"variants": ["v7", "v5"]}}, sample,
                                       [u for u in six if u["variant"] in ("v7", "v5")])
    assert plain.startswith("# Proposer diagnostic diag-x") and "choice rule" not in plain and "probe" not in plain


def test_a_c2_whose_effort_is_ignored_is_held_by_the_probe_and_left_out_of_the_choice(tmp_path, luna_source,
                                                                                      monkeypatch, sp8):
    """The failure C2's probe looks for: DeepInfra ignores GLM-5.3-Flash's effort field (low and high both run at
    max). C1's probe passes and C2's does not; a session with C2 is refused, one without it runs, and the choice rule
    leaves C2 out."""
    api = setup_api(monkeypatch, luna_source, flash_runs={"low": "max", "high": "max"})
    assert srun(tmp_path, luna_source, "--probe") == 0
    out = tmp_path / "out" / SP_RUN
    probe = diag.probe_check(records.read_json(out / "sample.json")["prompts"], units(tmp_path, SP_RUN), 6)
    assert {c: r["verdict"] for c, r in probe.items()} == {"v10": "takes effect", "v11": "not shown"}
    n = len(api.requests)
    with pytest.raises(SystemExit, match=r"has not shown that v11's effort setting takes effect"):
        srun(tmp_path, luna_source)
    assert len(api.requests) == n
    assert srun(tmp_path, luna_source, "--variants", "v3,v5,v7,v8,v10,v12") == 0
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "| v11 (C2) | v11l vs v11 | 6 of 6 | 0 | reasoning tokens | 1 | not shown |" in text
    assert "no (left out: incomplete: 6 of 8 prompts; effort probe not shown)" in text
    assert "**The rule's reading**: " in text and "provisional" not in text.split("**The rule's reading")[1][:20]
    meta = records.read_json(out / "meta.json")
    assert meta["exit_reason"].startswith("incomplete: 2 units of the run's other variants pending")


def test_no_committed_operational_only_run_holds_an_outcome_field():
    """Every operational-only run committed under results/diag/ (none before this diagnostic's run): its units.jsonl
    lines hold operational fields only, and no committed file holds an outcome key or names one in its summary."""
    for meta_path in sorted((REPO_ROOT / "results" / "diag").glob("*/meta.json")):
        meta = records.read_json(meta_path)
        if not (meta.get("operational_only") or (meta.get("args") or {}).get("operational_only")):
            continue
        d = meta_path.parent
        assert not committed_keys(d) & diag.OUTCOME_KEYS, d.name
        assert all(set(u) <= diag.OPERATIONAL_KEYS for u in records.read_jsonl(d / "units.jsonl")), d.name
        text = (d / "summary.md").read_text(encoding="utf-8")
        assert not [k for k in diag.OUTCOME_KEYS - {"dV"} if k in text], d.name


def test_an_operational_run_without_its_raw_incumbents_refuses_to_evaluate(tmp_path, luna_source, monkeypatch, sp8,
                                                                           capsys):
    """A paid session of an operational-only run needs the raw sample-outcomes file (the incumbents, for the
    acceptance rule); without it the session is refused before anything is called or written. The dry run needs
    none."""
    api = setup_api(monkeypatch, luna_source)
    assert srun(tmp_path, luna_source, "--probe") == 0
    (tmp_path / "raw" / SP_RUN / diag.SAMPLE_OUTCOMES).unlink()
    n, before = len(api.requests), (tmp_path / "out" / SP_RUN / "units.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="lacks the incumbents of 8 prompts"):
        srun(tmp_path, luna_source)
    assert len(api.requests) == n and (tmp_path / "out" / SP_RUN / "units.jsonl").read_bytes() == before
    assert srun(tmp_path, luna_source, "--dry-run") == 0
    assert "effort probe: v10 (C1) takes effect" in capsys.readouterr().out


def test_a_ledger_of_another_milestone_or_cap_is_refused_before_anything_is_written(tmp_path, source, api):
    """A run id whose ledger exists (a first session stopped before its sample was frozen) under another milestone or
    per-run cap is refused before any other run is reconciled or any file written."""
    led = tmp_path / "loops" / "diag-hdr" / budget.LEDGER
    diag.Accounts(led, "diag-hdr", tmp_path / "costs.csv", "M3", 5.0)
    records.close_jsonl()
    with pytest.raises(Crash):  # another run's try left in flight, which a paid start would settle
        run(tmp_path, source, fault=crash_at("after_request", 1), run_id="diag-other")
    for args in ((), ("--milestone", "M3"), ("--max-usd", "5")):
        with pytest.raises(SystemExit, match="is milestone M3 with run cap 5.0, not"):
            run(tmp_path, source, *args, run_id="diag-hdr")
    assert not (tmp_path / "out" / "diag-hdr").exists() and not rows(tmp_path)  # diag-other not settled either
    assert run(tmp_path, source, "--milestone", "M3", "--max-usd", "5", run_id="diag-hdr") == 0
    assert {r["run_id"]: r["milestone"] for r in rows(tmp_path)} == {"diag-other": "M1", "diag-hdr": "M3"}


def test_the_low_twin_does_not_catch_high_run_as_max(tmp_path, luna_source, monkeypatch, sp8):
    """The limit of C2's probe since 2026-10-21 (the researcher's change from the twin at max to the twin at low): if
    DeepInfra ran GLM-5.3-Flash's "high" at max while honouring "low", the probe still says it takes effect."""
    setup_api(monkeypatch, luna_source, flash_runs={"high": "max"})
    assert srun(tmp_path, luna_source, "--probe") == 0
    probe = diag.probe_check(records.read_json(tmp_path / "out" / SP_RUN / "sample.json")["prompts"],
                             units(tmp_path, SP_RUN), 6)
    assert probe["v11"]["verdict"] == "takes effect" and probe["v11"]["high"] == [3000] * 6


def test_the_setup_counts_api_failures_per_unit_and_every_other_run_per_variant():
    """The researcher's change of 2026-10-21: in the second-proposer setup a unit's own tries bound it, and no variant
    or session count ends the run; every other diagnostic run keeps the loop's per-variant breaker."""
    per_unit, kind = diag.api_state({"setup": diag.SP_SETUP})
    assert kind == "per-unit" and diag.UNIT_BREAKER_TRIES == 6
    for _ in range(diag.UNIT_BREAKER_TRIES):  # one unit failing every try
        per_unit.failure("v7/p0")
    for k in range(40):  # and many others failing, beyond the per-variant (5) and per-session (30) limits
        per_unit.failure(f"v7/p{k + 1}")
    assert per_unit.stop_reason() is None
    per_unit.set_config_error("HTTP 401")  # a config error still stops at once
    assert per_unit.stop_reason() == "api config"
    old, kind = diag.api_state({"setup": None})
    assert kind == "per-variant"
    for _ in range(6):
        old.failure("v7")
    assert old.stop_reason() == "api errors"


def test_r1_time_outs_no_longer_end_the_setup_s_session_and_are_reported(tmp_path, luna_source, monkeypatch, sp8):
    """R1 (GLM-5.3 high) runs into the client time-out twice on every probe prompt, and on one prompt on all 6 tries:
    the per-variant breaker would end the session after 6 failed tries; the per-unit one lets it finish, the prompt's
    R1 unit becomes an API-error unit, and the summary says how R1's failure rate is made up."""
    api = setup_api(monkeypatch, luna_source)
    answer, seen, first = api.default, {}, {}

    def r1_slow(req):
        payload = json.loads(req.data)
        if payload.get("model") == GLM and payload.get("reasoning_effort") == "high":
            user = payload["messages"][-1]["content"]
            first.setdefault("always", user)
            seen[user] = seen.get(user, 0) + 1
            if user == first["always"] or seen[user] <= 2:
                return ("raise", TimeoutError("The read operation timed out"))
        return answer(req)

    api.default = r1_slow
    assert srun(tmp_path, luna_source, "--probe") == 0
    out = tmp_path / "out" / SP_RUN
    meta = records.read_json(out / "meta.json")
    assert meta["sessions"][0]["exit_reason"] == "completed" and meta["sessions"][0]["api_breaker"] == "per-unit"
    r1 = [u for u in units(tmp_path, SP_RUN) if u["variant"] == "v7"]
    assert len(r1) == 6 and sum(u["status"] == "api_error" for u in r1) == 1
    m = diag.op_metrics(r1)
    assert (m["api"], m["tries"], m["timeouts"]) == (1, 6 + 5 * 3, 6 + 5 * 2)  # 16 failed tries in all
    probe = diag.probe_check(records.read_json(out / "sample.json")["prompts"], units(tmp_path, SP_RUN), 6)
    assert probe["v10"]["verdict"] == "takes effect" and probe["v10"]["pairs"] == 5  # the API-error unit is unpriced
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "of its 6 units; 16 of R1's 21 tries ran into the client time-out." in text
    assert "In this setup the API breaker counts per unit" in text
