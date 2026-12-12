"""analysis/m3_ops.py, the M3 block reader: its blinding, its figures, its logging checks and its pass-bar check, on
synthetic loop folders under tmp_path only.

Every field outside the reader's lists carries a marker: every record field of ``records.record_fields(arm)`` (the
gate fields of a gated arm's records included) that it does not read, loop.json's and spec.json's other fields, the
ledger's reasons, details and flags, errors.jsonl's messages, events.jsonl, the gate units' contents, and the
arrays, predictions, incumbents, requests and responses. No marker may reach either command's output, and the reader
may open only the files it names.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import m3_ops as mo
from bottomless.seeds import REPO_ROOT
from harness import llm, records

MARK = "LEAKMARK"
MARK_NUM = 987654.321
RUN = "m3-test-block"
T0 = datetime(2026, 11, 12, 8, 0, tzinfo=timezone.utc)
LUNA = {"label": "luna-flex", "kind": "llm", "eval_mode": "sandbox", "provider": "openai", "model": "gpt-6-luna",
        "expected_returned_model": ["gpt-6-luna"], "reasoning_effort": "medium", "max_tokens": 16000, "tier": "flex",
        "temperature": None, "params": {"secret": MARK}}
GLM = {"label": "glm-low", "kind": "llm", "eval_mode": "sandbox", "provider": "deepinfra", "model": "zai-org/GLM-5.3",
       "expected_returned_model": ["zai-org/GLM-5.3"], "reasoning_effort": "low", "max_tokens": 16000,
       "tier": "default", "temperature": None, "params": {"secret": MARK}}
TB = ("Traceback (most recent call last):\n  File \"harness/loop.py\", line 1, in run\n"
      f"harness.loop.HarnessError: {MARK} {MARK_NUM}\n")


def iso(t: datetime) -> str:
    return t.isoformat()


def marked(names) -> dict:
    return {f: (MARK_NUM + j * 1e-6 if j % 2 else f"{MARK}-{f}") for j, f in enumerate(names)}  # all "987654..."


def write_jsonl(path: Path, rows: list[dict], torn: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(text + ('{"a": 9, "V_ll": ' + str(MARK_NUM) if torn else ""), encoding="utf-8")


def record(run: str, lid: str, arm: str, prop: dict, a: int, status: str = "valid", stage: str | None = None,
           kind: str | None = None, finish: str = "stop", model: str | None = None, tier: str | None = None,
           cost: float = 0.01, cpu: float = 90.0, tries: int = 1) -> dict:
    """A record with a marker in every field the reader must not read, and real values in the ones it reads."""
    rec = marked(records.record_fields(arm))
    if "gate_decision" in rec:  # a gated arm's record
        rec.update(gate_decision={"accept": MARK, "score": MARK_NUM},
                   gate_units=[{"unit": MARK, "status": MARK, "cpu_seconds": MARK_NUM}])
    rec.update(run_id=run, loop_id=lid, a=a, status=status, failure_stage=stage, failure_kind=kind,
               created_utc=iso(T0 + timedelta(minutes=10 * a)), committed_utc=iso(T0 + timedelta(minutes=10 * a + 6)))
    if a == 0:  # the starter: no call
        rec.update(status="valid", finish_reason=None, model_returned=None, service_tier=None, tries=None,
                   llm_cost_usd=0.0, cpu_seconds=0.0, **{k: None for k in mo.TOKEN_FIELDS})
    else:
        rec.update(finish_reason=finish, model_returned=model or prop["expected_returned_model"][0],
                   service_tier=tier or prop["tier"], tries=tries, llm_cost_usd=cost, cpu_seconds=cpu,
                   input_tokens=4000, cached_input_tokens=1000, output_tokens=2000, reasoning_tokens=500)
    return rec


def call_lines(run: str, lid: str, prop: dict, a: int, kinds=("call",), cost: float = 0.01,
               model: str | None = None, tier: str | None = None, flags: list | None = None) -> list[dict]:
    out = []
    for i, kind in enumerate(kinds):
        base = {"call_id": f"{lid}/a{a}/{i}", "run_id": run, "loop_id": lid, "a": a, "try": i, "milestone": "M3",
                "experiment": MARK, "arm": MARK, "instance_id": MARK, "n_val": MARK_NUM, "draw": MARK,
                "provider": prop["provider"], "model_requested": prop["model"], "tier_requested": prop["tier"],
                "reasoning_effort": prop["reasoning_effort"], "max_tokens": 16000, "price_source_date": MARK,
                "utc": iso(T0), "type": kind, "source": "live"}
        if kind == "call":
            base.update(model_returned=model or prop["expected_returned_model"][0], service_tier=tier or prop["tier"],
                        upstream_provider=MARK, input_tokens=4000, cached_input_tokens=1000, output_tokens=2000,
                        reasoning_tokens=500, cost_usd_list=cost, cost_usd_provider=None, cost_usd=cost,
                        finish_reason="stop", seconds=40.0, problem=None, detail=f"{MARK} {MARK_NUM}",
                        flags=flags if flags is not None else [f"{MARK} {MARK_NUM}"],
                        tier_mismatch=bool(tier and tier != prop["tier"]), served_tier=tier or prop["tier"])
        elif kind == "call_failed":
            base.update(model_returned="", service_tier=prop["tier"], cost_usd_list=0.0, cost_usd_provider=None,
                        cost_usd=0.0, error_kind="rate_limited", status=429, reason=f"HTTP 429 {MARK} {MARK_NUM}",
                        flags=[])
        else:  # call_unknown
            base.update(model_returned="", service_tier=prop["tier"], cost_usd_list=0.5, cost_usd_provider=None,
                        cost_usd=0.5, prompt_bytes=MARK_NUM, reason=f"server: HTTP 503 {MARK} {MARK_NUM}", flags=[])
        out.append(base)
    return out


def make_loop(raw: Path, run: str, prop: dict, recs: list[tuple], *, ns: str = "main", inst: str = "pool-004",
              draw: int = 0, n: int = 200, arm: str = "F1", K: int = 4, cap: int = 6, loop_json: bool | None = None,
              torn: bool = False, gate_units: int = 0) -> tuple[str, Path, list[dict]]:
    """A loop folder: ``recs`` are (status, stage, kind, finish, extra kwargs) for a = 1, 2, ...; index 0 is the
    starter. ``loop_json``: None writes none, else its ``done``. Returns the loop id, folder and ledger lines."""
    lid = f"{ns}-{inst}-d{draw}-n{n}-{arm}-D1-K{K}-{prop['label']}"
    d = raw / run / "loops" / lid
    d.mkdir(parents=True)
    spec = {**marked(("experiment", "truncated_K_rule", "timeout_policy", "card_hash", "key_fingerprint",
                      "science_hash", "prereg_version", "template_version")),
            "namespace": ns, "instance_id": inst, "draw": draw, "n_val": n, "arm": arm, "disclosure": "D1", "K": K,
            "proposer": prop, "failures_count_toward_K": False, "max_attempts": cap, "machine": "h285",
            "delta_headroom": MARK_NUM, "purity": {"x": MARK}, "history_window": {"x": MARK_NUM}}
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    rows, ledger = [record(run, lid, arm, prop, 0)], []
    for a, (status, stage, kind, finish, extra) in enumerate(recs, start=1):
        rows.append(record(run, lid, arm, prop, a, status, stage, kind, finish, **extra))
        ledger += call_lines(run, lid, prop, a, cost=extra.get("cost", 0.01), model=extra.get("model"),
                             tier=extra.get("tier"))
        ad = d / "attempts" / f"a{a:04d}"
        ad.mkdir(parents=True)
        for f in ("arrays.npz", "pred.npy", "train.py", "request.json", "response-0.json", "stderr.txt"):
            (ad / f).write_text(f"{MARK} {MARK_NUM}", encoding="utf-8")
    write_jsonl(d / "proposals.jsonl", rows, torn=torn)
    (d / "incumbent-a0001.npz").write_text(f"{MARK} {MARK_NUM}", encoding="utf-8")
    if loop_json is not None:
        info = {**marked(("exit_detail", "K_reached", "valid", "accepted", "failures", "cpu_seconds", "llm_cost_usd",
                          "tier_mismatches", "final_incumbent", "sigma0_ll", "sigma0_err", "T_0", "starter_cache",
                          "truncated", "updated_utc")),
                "loop_id": lid, "exit_reason": "done" if loop_json else "stopped by request", "done": loop_json,
                "attempts": len(recs), "online_gate": {"gate": MARK, "gate_accepted": MARK_NUM}}
        (d / "loop.json").write_text(json.dumps(info), encoding="utf-8")
    if gate_units:
        gu = d / mo.GATE_UNITS
        gu.mkdir()
        for j in range(gate_units):
            (gu / f"u{j}.json").write_text(json.dumps({**marked(("unit", "gate", "op", "status", "cpu_seconds",
                                                                  "failure_kind")), "rows": True}), encoding="utf-8")
            (gu / f"u{j}.npz").write_text(f"{MARK} {MARK_NUM}", encoding="utf-8")
    return lid, d, ledger


V, F = "valid", "failed"
NONE: dict = {}


def build(raw: Path, run: str = RUN, errors: bool = True) -> dict:
    """A block of four loops: a done luna loop, a running gated luna loop (torn last line, gate units), a running
    luna loop of the real namespace, and a running GLM-5.3 loop at n = 2,000."""
    l1 = make_loop(raw, run, LUNA, [(V, None, None, "stop", NONE), (F, "reply", "truncated", "length", NONE),
                                    (V, None, None, "length", NONE), (V, None, None, "stop", NONE),
                                    (V, None, None, "stop", NONE)], loop_json=True)
    l2 = make_loop(raw, run, LUNA, [(V, None, None, "stop", NONE), (F, "train", "train_error", "stop", NONE)],
                   inst="pool-002", arm="F1-fresh-seed", torn=True, gate_units=3)
    l3 = make_loop(raw, run, LUNA, [(V, None, None, "stop", NONE)], ns="real", inst="openml-1590")
    l4 = make_loop(raw, run, GLM, [(V, None, None, "stop", {"cost": 0.004}), (V, None, None, "stop", {"cost": 0.004})],
                   inst="pool-013", n=2000)
    ledger = [{"type": "run", "run_id": run, "milestone": "M3", "utc": iso(T0), "config_sha256": MARK}]
    for _, _, lines in (l1, l2, l3, l4):
        ledger += lines
    ledger += call_lines(run, l1[0], LUNA, 6, kinds=("call_failed", "call_unknown"))  # an attempt in flight
    ledger.append({"type": "batch_pending", "batch_id": MARK, "loop_id": l1[0], "rows": [{"notes": MARK}],
                   "call_ids": [MARK], "utc": iso(T0)})
    write_jsonl(raw / run / "ledger.jsonl", ledger)
    if errors:
        write_jsonl(raw / run / "errors.jsonl", [{"utc": iso(T0), "where": f"loop {MARK}", "traceback": TB}])
    write_jsonl(raw / run / "events.jsonl", [{"utc": iso(T0), "event": "infra", "loop_id": l1[0], "a": 3,
                                              "discarded_V_ll": MARK_NUM, "discarded_would_accept": MARK}])
    (raw / run / "status.json").write_text(json.dumps({"x": MARK}), encoding="utf-8")
    return {"luna": l1[0], "gated": l2[0], "real": l3[0], "glm": l4[0], "gated_dir": l2[1]}


def run_cli(capsys, *args) -> tuple[int, dict]:
    code = mo.main([str(a) for a in args])
    out = capsys.readouterr()
    assert out.err == ""
    return code, json.loads(out.out)


def bars_file(tmp: Path, bars: dict) -> Path:
    p = tmp / "bars.json"
    p.write_text(json.dumps(bars), encoding="utf-8")
    return p


def snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.is_dir(), p.stat().st_mtime_ns,
                                             None if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*"))}


# -------------------------------------------------------------------------------------------------- blinding
def test_no_marker_reaches_either_output_and_only_named_files_are_opened(tmp_path, capsys, monkeypatch):
    raw = tmp_path / "raw"
    build(raw)
    (raw / RUN / "loops" / build.__name__).mkdir()  # a folder without spec.json (a loop starting)
    opened = []
    real_read = mo.read_bytes
    monkeypatch.setattr(mo, "read_bytes", lambda p: (opened.append(Path(p)), real_read(p))[1])
    bars = bars_file(tmp_path, {"default": {b: 1e9 for b in mo.NUMERIC_BARS}, "logging": "all"})
    outs = [capsys.readouterr()]
    for args in (("read", "--run", RUN, "--raw", raw, "--loops"),
                 ("check", "--run", RUN, "--raw", raw, "--bars", bars, "--loops")):
        mo.main([str(a) for a in args])
        outs.append(capsys.readouterr())
    blob = "".join(o.out + o.err for o in outs)
    assert '"runs"' in blob and '"bars"' in blob
    assert MARK not in blob
    assert "987654" not in blob
    names = {p.name for p in opened}
    assert names <= {"spec.json", "proposals.jsonl", "loop.json", "ledger.jsonl", "errors.jsonl", "bars.json",
                     "u0.json", "u1.json", "u2.json"}
    assert not [p for p in opened if p.suffix in (".npz", ".npy") or p.name.startswith(("events", "status"))]


def test_reads_only_the_whitelists():
    g = records.FIELD_GROUPS
    assert set(mo.RECORD_FIELDS) <= set(g["identity"] + g["llm"] + g["outcome"] + g["costs"])
    never = {"k", "t", "incumbent_after", "failed_at", "failure_detail", "shown_text", "redactions", "flags",
             *g["scores"], *g["paired"], *g["decision"], *g["files"], *records.GATE_FIELDS}
    assert not set(mo.RECORD_FIELDS) & never
    assert not set(mo.LOOP_FIELDS) & {"K_reached", "valid", "accepted", "failures", "final_incumbent", "T_0",
                                      "sigma0_ll", "sigma0_err", "online_gate", "exit_detail"}
    assert not set(mo.LEDGER_FIELDS) & {"reason", "detail", "flags", "call_ids", "rows"}


def test_light_and_pinned_to_the_harness():
    from harness import gated, runner

    assert mo.DEFAULT_RAW == runner.Roots().raw
    assert mo.RUN_ID_RE.pattern == runner.RUN_ID_RE.pattern
    assert mo.LLM_ERROR_KINDS == llm.ERROR_KINDS
    assert llm.USAGE_MISSING.startswith(mo.USAGE_MISSING_PREFIX)
    assert mo.GATE_UNITS == gated.UNITS_DIR
    code = "import sys, analysis.m3_ops; print(sorted(m for m in sys.modules if m.split('.')[0] in " \
           "('numpy', 'harness', 'bottomless', 'gates', 'scipy')))"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------------- figures
def test_failure_share_cut_replies_and_groups(tmp_path, capsys):
    raw = tmp_path / "raw"
    ids = build(raw)
    code, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw, "--loops")
    assert code == 0
    r = out["runs"][RUN]
    luna = r["by_arm_n"]["F1 n=200"]["by_label"]["luna-flex"]  # the done main loop and the real one
    assert luna["attempts"] == 6 and luna["failed"] == 1
    assert luna["failure_share"] == pytest.approx(1 / 6)
    assert luna["failed_by_stage_kind"] == {"reply/truncated": 1}
    assert luna["cut_replies"] == 2 and luna["cut_replies_failed_at_reply"] == 1
    assert luna["cut_reply_share"] == pytest.approx(2 / 6)
    assert luna["loops"] == {"started": 2, "done": 1, "running": 1, "abandoned": 0, "last_exit_reasons_not_done": {}}
    gated = r["by_arm_n"]["F1-fresh-seed n=200"]["totals"]
    assert gated["failed_by_stage_kind"] == {"train/train_error": 1} and gated["attempts"] == 2
    t = r["totals"]
    assert t["attempts"] == 10 and t["failed"] == 2
    assert t["namespaces"] == ["main", "real"] and t["machines"] == ["h285"]
    assert t["cpu"]["core_hours"] == pytest.approx(10 * 90 / 3600)
    assert t["cpu"]["core_hours_per_attempt"] == pytest.approx(90 / 3600)
    assert t["tokens"]["input_tokens"] == 10 * 4000
    api = t["api"]
    assert api["tries"] == 10 and api["ledger_priced_calls"] == 10
    assert api["failed_tries_unbilled_by_kind"] == {"rate_limited": 1}
    assert api["unknown_cost_by_kind"] == {"server": 1} and api["unknown_cost_calls"] == 1
    assert t["cost"]["records_llm_cost_usd"] == pytest.approx(8 * 0.01 + 2 * 0.004)
    assert t["cost"]["ledger_cost_usd"] == pytest.approx(8 * 0.01 + 2 * 0.004 + 0.5)  # the attempt in flight too
    assert t["models_returned"] == ["gpt-6-luna", "zai-org/GLM-5.3"] and t["models_unexpected"] == []
    assert t["tiers_returned"] == ["default", "flex"] and t["tiers_unexpected"] == []
    glm = r["by_label"]["glm-low"]
    assert glm["attempts"] == 2 and glm["cost"]["per_attempt_usd"] == pytest.approx(0.004)
    assert t["proposers"]["glm-low"] == {"kind": "llm", "provider": "deepinfra", "model": "zai-org/GLM-5.3",
                                         "pinned_models": ["zai-org/GLM-5.3"], "tier": "default",
                                         "reasoning_effort": "low"}
    assert set(r["by_arm_n"]) == {"F1 n=200", "F1 n=2000", "F1-fresh-seed n=200"}
    loops = {x["loop_id"]: x for x in r["loops"]}
    assert loops[ids["real"]]["namespace"] == "real" and loops[ids["real"]]["state"] == "running"
    assert loops[ids["luna"]]["state"] == "done"
    # timing follows greedy's acceptances: CPU per run and label only, wall time as the run's median only
    assert t["wall_hours_per_loop"] == {"median": pytest.approx(26 / 60)}  # loops of 56, 26, 16 and 26 minutes
    assert set(r["by_label"]["luna-flex"]["cpu"]) == {"core_hours", "core_hours_per_attempt"}
    assert "wall_hours_per_loop" not in r["by_label"]["luna-flex"]
    for blob in (json.dumps(r["loops"]), json.dumps(r["by_arm_n"])):
        assert "cpu" not in blob and "wall" not in blob


def test_projection_formula():
    assert mo.projected_cost(0.02, 0.25, 100, 150) == pytest.approx(0.02 * 100 / 0.75)
    assert mo.projected_cost(0.02, 0.5, 100, 150) == pytest.approx(0.02 * 150)  # K / (1 - f) = 200 > the cap
    assert mo.projected_cost(0.02, 1.0, 100, 150) == pytest.approx(0.02 * 150)
    assert mo.projected_cost(0.02, 0.0, 100, 150) == pytest.approx(2.0)
    assert mo.projected_cost(None, 0.2, 100, 150) is None and mo.projected_cost(0.02, None, 100, 150) is None


def test_projection_on_a_hand_case(tmp_path, capsys):
    raw = tmp_path / "raw"
    steps = [(V, None, None, "stop", {"cost": 0.01}), (F, "predict", "predict_timeout", "stop", {"cost": 0.02}),
             (V, None, None, "stop", {"cost": 0.03}), (V, None, None, "stop", {"cost": 0.04})]
    make_loop(raw, RUN, GLM, steps, K=100, cap=150)
    make_loop(raw, RUN, GLM, [], inst="pool-029", K=100, cap=150)  # a loop with its starter only
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    c = out["runs"][RUN]["by_label"]["glm-low"]["cost"]
    assert c["per_attempt_usd"] == pytest.approx(0.025)
    assert c["projected_cost_per_loop_usd"] == pytest.approx(0.025 * 100 / 0.75)
    assert (c["projection_K"], c["projection_max_attempts"]) == (100, 150)
    make_loop(raw, RUN, GLM, [(V, None, None, "stop", NONE)], inst="pool-035", K=300, cap=450)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    assert out["runs"][RUN]["by_label"]["glm-low"]["cost"]["projected_cost_per_loop_usd"] is None  # mixed K


# ---------------------------------------------------------------------------------------------------- logging
def test_torn_last_line_expected_while_running_and_a_problem_when_done(tmp_path, capsys):
    raw = tmp_path / "raw"
    ids = build(raw, errors=False)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    lg = out["runs"][RUN]["logging"]
    assert lg["problems"] == [] and lg["problem_count"] == 0
    assert {(e["kind"], e["loop"]) for e in lg["expected_while_running"]} == {
        ("torn_last_line_running", ids["gated"]), ("no_loop_json_running", ids["gated"]),
        ("no_loop_json_running", ids["real"]), ("no_loop_json_running", ids["glm"])}
    lid, _, _ = make_loop(raw, RUN, GLM, [(V, None, None, "stop", NONE)], inst="pool-006", K=1, loop_json=True,
                          torn=True)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    lg = out["runs"][RUN]["logging"]
    assert lg["problem_counts"] == {"torn_line": 1}
    assert lg["problems"][0]["loop"] == lid


def test_model_and_tier_mismatches_are_flagged(tmp_path, capsys):
    raw = tmp_path / "raw"
    lid, _, ledger = make_loop(raw, RUN, LUNA, [(V, None, None, "stop", {"model": "gpt-6-luna-preview"}),
                                                (V, None, None, "stop", {"tier": "default"})])
    write_jsonl(raw / RUN / "ledger.jsonl", ledger)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    r = out["runs"][RUN]
    assert r["totals"]["models_unexpected"] == ["gpt-6-luna-preview"]
    assert r["totals"]["tiers_unexpected"] == ["default"]
    assert r["totals"]["api"]["tier_mismatch_calls"] == 1
    assert r["logging"]["problem_counts"] == {"model_mismatch": 1, "tier_mismatch": 1}


def test_indices_ids_loop_json_fields_errors_and_ledger(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mo, "LOOP_JSON_WAIT_S", 0.0)
    raw = tmp_path / "raw"
    lid, d, ledger = make_loop(raw, RUN, GLM, [(V, None, None, "stop", NONE)] * 4)  # K = 4 valid: done
    rows = [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[2]["a"] = 1  # a duplicate 1, and 2 missing
    rows[3]["run_id"] = "another-run"
    del rows[4]["cpu_seconds"]
    write_jsonl(d / "proposals.jsonl", rows)
    with open(d / "proposals.jsonl", "ab") as f:
        f.write(b"not json\n")
    other = dict(GLM, label="glm-high")
    (d / "spec.json").write_text(json.dumps({**json.loads((d / "spec.json").read_text(encoding="utf-8")),
                                             "proposer": other}), encoding="utf-8")
    ledger += call_lines(RUN, "main-ghost-loop", GLM, 1)
    write_jsonl(raw / RUN / "ledger.jsonl", ledger)
    write_jsonl(raw / RUN / "errors.jsonl", [{"utc": iso(T0), "where": MARK, "traceback": TB},
                                             {"utc": iso(T0), "where": MARK, "traceback": MARK}])
    gu = raw / RUN / "loops" / lid / mo.GATE_UNITS
    gu.mkdir()
    (gu / "u0.json").write_text('{"unit": "' + MARK, encoding="utf-8")
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    lg = out["runs"][RUN]["logging"]
    assert lg["problem_counts"] == {"damaged_line": 1, "attempt_index": 1, "id_mismatch": 2, "no_loop_json": 1,
                                    "missing_field": 1, "errors_jsonl": 1, "gate_unit_unparsed": 1,
                                    "ledger_unknown_loop": 1}
    assert lg["errors_jsonl"] == {"entries": 2, "kinds": {"HarnessError": 1, "unparsed": 1}}
    assert MARK not in json.dumps(out) and "987654" not in json.dumps(out)


def test_loop_json_disagreeing_and_abandoned(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mo, "LOOP_JSON_WAIT_S", 0.0)
    raw = tmp_path / "raw"
    lid, _, _ = make_loop(raw, RUN, GLM, [(V, None, None, "stop", NONE)], loop_json=True)  # done, 1 of K = 4 valid
    lid2, _, _ = make_loop(raw, RUN, GLM, [(V, None, None, "stop", NONE)], inst="pool-029", loop_json=False)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw, "--abandoned", f"{RUN}/{lid2}")
    r = out["runs"][RUN]
    assert r["logging"]["problem_counts"] == {"loop_json_disagrees": 1}
    assert r["totals"]["loops"] == {"started": 2, "done": 1, "running": 0, "abandoned": 1,
                                    "last_exit_reasons_not_done": {"stopped by request": 1}}
    code, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw, "--abandoned", f"{RUN}/no-such-loop")
    assert code == mo.EXIT_REFUSED and "no-such-loop" in out["refused"]


def test_a_loop_between_its_last_commit_and_its_loop_json_is_read_once_more(tmp_path, capsys, monkeypatch):
    """harness/loop.py commits the last record, cleans up, then writes loop.json: the reader waits once and reads
    again before it flags a done disagreement."""
    raw = tmp_path / "raw"
    one = [(V, None, None, "stop", NONE)]
    l1, d1, _ = make_loop(raw, RUN, GLM, one, K=1)  # the records are done, loop.json not written yet
    l2, d2, _ = make_loop(raw, RUN, GLM, one, inst="pool-029", K=1, loop_json=False)  # a stale loop.json (a pause)
    l3, d3, _ = make_loop(raw, RUN, GLM, one, inst="pool-035", K=2)  # loop.json done, the last record read too early
    (d3 / "loop.json").write_text(json.dumps({"loop_id": l3, "exit_reason": "done", "done": True, "attempts": 2}),
                                  encoding="utf-8")
    waits = []

    def sleep(s: float, settle: bool) -> None:
        waits.append(s)
        if settle and s == mo.LOOP_JSON_WAIT_S:
            for lid, d in ((l1, d1), (l2, d2)):
                (d / "loop.json").write_text(json.dumps({"loop_id": lid, "exit_reason": "done", "done": True,
                                                         "attempts": 1}), encoding="utf-8")
            with open(d3 / "proposals.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record(RUN, l3, "F1", GLM, 2)) + "\n")

    monkeypatch.setattr(mo.time, "sleep", lambda s: sleep(s, settle=False))
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    assert waits == [mo.LOOP_JSON_WAIT_S]  # one wait for the run
    assert out["runs"][RUN]["logging"]["problem_counts"] == {"no_loop_json": 1, "loop_json_disagrees": 3}
    waits.clear()
    monkeypatch.setattr(mo.time, "sleep", lambda s: sleep(s, settle=True))
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    r = out["runs"][RUN]
    assert waits == [mo.LOOP_JSON_WAIT_S]
    assert r["logging"]["problems"] == [] and r["totals"]["loops"]["done"] == 3 and r["totals"]["attempts"] == 4


def test_priced_unusable_tries_are_counted_by_problem(tmp_path, capsys):
    """budget.record_call writes a bad response that reported usage, and a model mismatch, as a priced call with a
    ``problem``; the harness counts both toward its stops, so the reader shows them (and never their detail)."""
    raw = tmp_path / "raw"
    lid, _, ledger = make_loop(raw, RUN, GLM, [(V, None, None, "stop", {"tries": 4})])
    extra = call_lines(RUN, lid, GLM, 1, kinds=("call", "call", "call"))
    for line, problem in zip(extra, ("bad_response", "model_mismatch", f"{MARK} {MARK_NUM}")):
        line.update(problem=problem, detail=f"{MARK} {MARK_NUM}")
    extra[1]["model_returned"] = "zai-org/GLM-5.3-preview"
    write_jsonl(raw / RUN / "ledger.jsonl", extra + ledger)
    _, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)
    r = out["runs"][RUN]
    api = r["totals"]["api"]
    assert api["failed_tries_priced_by_problem"] == {"bad_response": 1, "model_mismatch": 1, "other": 1}
    assert api["tries"] == 4 and api["ledger_priced_calls"] == 4 and api["unknown_cost_calls"] == 0
    assert r["by_label"]["glm-low"]["api"]["failed_tries_priced_by_problem"] == api["failed_tries_priced_by_problem"]
    assert r["logging"]["problem_counts"] == {"model_mismatch": 1}
    assert MARK not in json.dumps(out) and "987654" not in json.dumps(out)


# --------------------------------------------------------------------------------------------------- the check
def test_check_pass_miss_and_refusals(tmp_path, capsys):
    raw = tmp_path / "raw"
    build(raw)
    ok = {"default": {"max_projected_cost_per_loop_usd": 5.0, "max_failure_share": 0.5, "max_cut_reply_share": 0.5,
                      "max_cpu_core_hours_per_attempt": 1.0},
          "by_label": {"glm-low": {"max_projected_cost_per_loop_usd": 1.0}, "other-label": {"max_failure_share": 0}},
          "logging": [k for k in mo.PROBLEM_KINDS if k != "errors_jsonl"], "run": RUN}
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars_file(tmp_path, ok))
    assert code == mo.EXIT_PASS and out["all_pass"] is True
    assert out["bars_labels_not_in_run"] == ["other-label"]
    bar = {b["bar"]: b for b in out["bars"]}
    assert bar["glm-low max_projected_cost_per_loop_usd"]["limit"] == 1.0
    assert bar["luna-flex max_failure_share"] == {"bar": "luna-flex max_failure_share", "value": pytest.approx(0.25),
                                                  "limit": 0.5, "pass": True}
    assert bar["logging no torn_line"] == {"bar": "logging no torn_line", "value": 0, "limit": 0, "pass": True}
    assert "runs" in out and out["runs"][RUN]["totals"]["attempts"] == 10

    miss = {**ok, "by_label": {"luna-flex": {"max_failure_share": 0.2}}}
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars_file(tmp_path, miss))
    assert code == mo.EXIT_MISS and out["all_pass"] is False
    assert [b["bar"] for b in out["bars"] if not b["pass"]] == ["luna-flex max_failure_share"]
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars",
                        bars_file(tmp_path, {"default": {"max_failure_share": 1}, "logging": "all"}))
    assert code == mo.EXIT_MISS and [b["bar"] for b in out["bars"] if not b["pass"]] == ["logging no errors_jsonl"]

    for bad in ({"default": {"max_failure_rate": 0.2}}, {"defaults": {}}, {"default": {"max_failure_share": -1}},
                {"default": {"max_failure_share": True}}, {"run": "another-run", "default": {"max_failure_share": 1}},
                {"by_label": {"glm-low": {"max_failure_share": 1}}},  # luna-flex has no bars
                {"default": {"max_failure_share": 1}, "logging": ["torn"]}):
        code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars_file(tmp_path, bad))
        assert code == mo.EXIT_REFUSED and out["refused"], bad
    code, out = run_cli(capsys, "check", "--run", RUN, "--run", RUN, "--raw", raw, "--bars", bars_file(tmp_path, ok))
    assert code == mo.EXIT_REFUSED
    code, out = run_cli(capsys, "read", "--run", "no-such-run", "--raw", raw)
    assert code == mo.EXIT_REFUSED and "no loop folders" in out["refused"]
    code, out = run_cli(capsys, "read", "--run", "../x", "--raw", raw)
    assert code == mo.EXIT_REFUSED


def test_check_with_no_attempts_is_a_miss(tmp_path, capsys):
    raw = tmp_path / "raw"
    make_loop(raw, RUN, GLM, [])
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars",
                        bars_file(tmp_path, {"default": {"max_failure_share": 1}}))
    assert code == mo.EXIT_MISS and out["bars"] == [{"bar": "glm-low max_failure_share", "value": None, "limit": 1,
                                                     "pass": False}]


def test_check_never_passes_with_nothing_evaluated(tmp_path, capsys, monkeypatch):
    raw = tmp_path / "raw"
    (raw / RUN / "loops").mkdir(parents=True)  # an empty loops folder
    bars = bars_file(tmp_path, {"default": {"max_failure_share": 1}, "logging": "all"})
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars)
    assert code == mo.EXIT_REFUSED and "nothing to check" in out["refused"]
    (raw / RUN / "loops" / "main-pool-004-d0-n200-F1-D1-K4-glm-low").mkdir()  # a loop starting: no spec.json yet
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars)
    assert code == mo.EXIT_REFUSED and "nothing to check" in out["refused"]
    code, out = run_cli(capsys, "read", "--run", RUN, "--raw", raw)  # read still reports the run
    assert code == mo.EXIT_PASS and out["runs"][RUN]["by_label"] == {}
    monkeypatch.setattr(mo, "check", lambda run_out, bars: ([], []))  # no entries: all_pass is false, never vacuous
    code, out = run_cli(capsys, "check", "--run", RUN, "--raw", raw, "--bars", bars)
    assert code == mo.EXIT_MISS and out["all_pass"] is False


def test_example_bars_file_fits_the_schema():
    path = REPO_ROOT / "tests" / "fixtures" / "m3_ops_bars_example.json"
    bars = mo.load_bars(path, json.loads(path.read_text(encoding="utf-8"))["run"])
    assert bars["default"] and bars["logging"] == list(mo.PROBLEM_KINDS)


def test_cli_entry_point_writes_nothing(tmp_path):
    raw = tmp_path / "raw"
    build(raw)
    bars = bars_file(tmp_path, {"default": {"max_failure_share": 0.01}})
    before = snapshot(tmp_path)
    for args, want in ((("read", "--run", RUN, "--raw", raw, "--loops"), 0),
                       (("check", "--run", RUN, "--raw", raw, "--bars", bars), 3)):
        p = subprocess.run([sys.executable, "-B", "-m", "analysis.m3_ops", *map(str, args)], cwd=REPO_ROOT,
                           capture_output=True, text=True)
        assert p.returncode == want, p.stderr
        assert json.loads(p.stdout)["runs"][RUN]
    assert snapshot(tmp_path) == before


def test_the_committed_m3_bars_are_the_approved_ones():
    """harness/configs/m3-bars.json holds the M3 runbook's pass bars as the researcher approved them on 2026-11-11
    ("all as recommended"; docs/m3-runbook.md, section 6), loads under this reader's schema for every M3 block, and
    names a bar set for each block's proposer label (luna-flex for the luna blocks, glm-low for GLM-5.3)."""
    path = REPO_ROOT / "harness" / "configs" / "m3-bars.json"
    want = {"luna-flex": {"max_projected_cost_per_loop_usd": 0.22, "max_failure_share": 0.20,
                          "max_cut_reply_share": 0.05},
            "glm-low": {"max_projected_cost_per_loop_usd": 1.75, "max_failure_share": 0.25,
                        "max_cut_reply_share": 0.05}}
    for run in ("m3-real-greedy", "m3-online-confirmation", "m3-real-online", "m3-second-proposer"):
        b = mo.load_bars(path, run)
        assert b["default"] == {} and b["by_label"] == want and b["logging"] == list(mo.PROBLEM_KINDS)
    # the labels are the M3 configs' (tests/test_m3_configs.py pins luna-flex and glm-low, #200)
