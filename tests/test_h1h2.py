"""analysis/h1h2.py, the H1/H2 interim runner (section 13 of the approval page, approved 2026-11-02), on synthetic
fixtures only: loop records written here into tmp folders from small copies of the committed run configs (fewer
instances and draws), with values set by hand. No loop record of a real run is read, and the runner never runs on
one. The fixtures stand in for the frozen PREREG (``tests/test_gates_evaluate.py``'s ``frozen``), the git state and
the freeze record, so every check of the real run is reached.

- T1: the in-process route's lines and rows equal the loop-summary command's (``loop_summary.main``'s loops.jsonl);
- T2: the six results equal direct frozen calls on the sorted rows, B passed explicitly; h1h2.json's three interface
  fields;
- T3: hand values (an exact power law gives slope −0.5; the share contrast and luna − TPE by hand);
- T4: decoys (D2, K = 300, pilot, another model, the other controls);
- T5: each of item 3's stops; T6: each item D false; T7: each refusal;
- T8: determinism (outputs other than meta.json byte-identical across runs and shuffled input);
- T9: the truncation reading; T10: an undefined slope and failed mixed fits (both shapes);
- T11: a sentinel planted in V, T, loop ids and model fields never reaches stdout or stderr (success, refusals,
  stops, a failed errors.txt write, an exception, a warning, stray library output);
- T12: output fields, LF endings and no forbidden key; T13: the frozen files and names untouched;
- T14: the dry run end to end, its refusals, and that it reads only its own generated loops;
- one thread for the numeric libraries, in a fresh process;
- the review round's fixes (named by their number in that round): (1) dry-run and real-run ids kept apart; (2) nothing
  counted from the loops not selected, and the flags from the selected loops' specs only; (3) mixed science hashes and
  headroom rules recorded, never refused; (4) item D opens only its own files before the first console line; (5) the
  TPE-only unpaired cell, and reading 4's PREREG prefix; (6) the dry run refuses a record argument given empty; (7) the
  ``-m`` route's guards in a fresh process, text captured before main, and a failure in main's own clean-up; (8) the
  truncation readings said to coincide only when the check shows it;
- section 15 (approved 2026-11-03): item 1, ``states`` giving interim's code and exit code for each of interim's
  faults before a loop record is read and each of item D's, the same item D lines and loop list sha256 when all are
  true, its reads within item D's allow-list over the whole command, and nothing written but its errors.txt; item 2,
  the frozen files against PREREG.md line 1155's sha256 as well as the freeze record; item 4, the dry run's loops
  shaped as the harness writes them; item 5, the loop list's sha256 pinned; and the review's three test gaps (the
  headroom flag, equal truncation counts over different loops, the docstring's mean true gain);
- section 15's second review: a changed frozen file with the freeze record left at PREREG's values (interim and
  ``states``); a run id with a trailing newline; ``states``' output-folder check on its own folder, and its errors.txt
  held unopened; item 13's limit in #158's words;
- sections 16 and 17: section 16 item 4's route, the 285H's wording on when the root is searched, and section 17
  item 1's passage, in the docstring.
"""

from __future__ import annotations

import builtins
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import warnings
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from analysis import h1h2 as H
from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import mixed_model as mm
from controls import sandbox_check as scheck
from harness import config, records, rules

REPO = Path(__file__).resolve().parents[1]
B_TEST = 64
MARK = "sentinel-outcome"
MARK_NUM = 987654.321
COMMIT = "c" * 40
INST = (f"{MARK}-000", f"{MARK}-002", f"{MARK}-003")  # every fixture's loop ids carry the sentinel (T11)
MODEL_RETURNED = f"{MARK}-model"  # every fixture luna record's returned model string (T11)
DRAWS = (0, 1)
M = 1000  # T_rows of every fixture record
# the four frozen files' sha256 as PREREG section 8 states them (PREREG.md, "The analysis code freezes by hash")
PREREG_FROZEN_SHA = {"analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
                     "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
                     "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
                     "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0"}
FORBIDDEN_KEYS = {"p", "p_single", "met_unadjusted", "passed", "interval_check", "holm_stopped", "holm", "level",
                  "alpha_j", "reps", "_W", "W", "pairs", "weights"}
# section 15 item 5: the loop list's sha256 with every done flag true, rebuilt from the two committed configs
LOOP_LIST_SHA256 = "d966609f97e76312cd595f87c774f78b1eef8c4704aee4eb440986e6c645f5ac"


# fixtures: small configs, a fake frozen PREREG, git state and freeze record -------------------------------------------
@dataclasses.dataclass
class Env:
    tmp: Path
    raw: Path
    com: Path
    sha: str
    configs: dict
    instances: tuple
    draws: tuple
    ctl_draws: tuple


def small_configs(tmp: Path, instances=INST, draws=DRAWS, ctl_draws=None) -> dict:
    """Copies of the committed m2 configs with fewer instances and draws (everything else as committed)."""
    out = {}
    for run, name in ((H.LUNA_RUN, "m2-f1-grid.json"), (H.CONTROLS_RUN, "m2-controls.json")):
        obj = json.loads((REPO / "harness" / "configs" / name).read_text(encoding="utf-8"))
        for g in obj["groups"]:
            g["instances"] = list(instances)
            g["draws"] = list(draws if run == H.LUNA_RUN or ctl_draws is None else ctl_draws)
        p = tmp / "configs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        out[run] = p
    return out


def git_clean(**over) -> dict:
    return {"git_commit": COMMIT, "git_dirty_tracked": False, "git_untracked_code": False, "dirty_reasons": [],
            "untracked_code": [], **over}


def setup_env(tmp: Path, monkeypatch, instances=INST, draws=DRAWS, ctl_draws=None) -> Env:
    ctl = tuple(draws if ctl_draws is None else ctl_draws)
    configs = small_configs(tmp, instances, draws, ctl_draws)
    monkeypatch.setattr(H, "CONFIGS", configs)
    monkeypatch.setattr(H, "DESIGN_COUNTS", {"luna": len(instances) * len(draws) * 3, "tpe": len(instances) * len(ctl),
                                             "c2": len(instances) * len(ctl)})
    prereg = tmp / "PREREG.md"
    prereg.write_text("# PREREG: Bottomless\n\nFrozen text.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(prereg.read_bytes()).hexdigest()
    monkeypatch.setattr(H, "PREREG_PATH", prereg)
    monkeypatch.setattr(H, "FROZEN_PREREG", sha)
    monkeypatch.setattr(H, "PREREG_CHECK_GIT", False)
    record = tmp / "freeze" / "record.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"analysis": {"sha256": H.frozen_files()}}), encoding="utf-8")
    monkeypatch.setattr(H, "FREEZE_RECORD_FILE", record)
    monkeypatch.setattr(H, "_git_state", lambda: git_clean())
    monkeypatch.setattr(H, "OUT_ROOT", tmp / "out")
    monkeypatch.setattr(H, "SYNTHETIC_ROOT", tmp / "syn")
    monkeypatch.setattr(H, "STATES_ROOT", tmp / "states")
    monkeypatch.setattr(H, "PRIMARY_B", B_TEST)
    return Env(tmp, tmp / "raw", tmp / "committed", sha, configs, tuple(instances), tuple(draws), ctl)


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    return setup_env(tmp_path, monkeypatch)


# H1's log-link fit takes about 2 s; on the same rows (most fixtures share their values) it is computed once. The
# tests that compare the runner's mixed results with direct calls, or patch the failure rule, use the real function.
H1_MIXED = mm.h1_mixed
_FITS: dict = {}


def _h1_mixed_once(rs, **kw):
    key = json.dumps([[r["namespace"], r["instance_id"], r["draw"], r["n_val"], r["K"], inf.arm_of(r), repr(r["O"]),
                       repr(r["sigma0"]), r.get("loop_id")] for r in rs] + [sorted(kw.items())])
    if key not in _FITS:
        _FITS[key] = H1_MIXED(rs, **kw)
    return _FITS[key]


@pytest.fixture(autouse=True)
def _one_fit_per_rows(monkeypatch):
    monkeypatch.setattr(mm, "h1_mixed", _h1_mixed_once)


def real_fits(monkeypatch) -> None:
    monkeypatch.setattr(mm, "h1_mixed", H1_MIXED)


# fixtures: loop records with values set by hand -----------------------------------------------------------------------
def pin(spec: config.LoopSpec, prereg: str) -> dict:
    rule = spec.accept_predict_headroom is not None
    return config.pin(spec, card_hash="c" * 64, delta_headroom=0.002, key_fingerprint="test",
                      limits={"train_seconds": 87.6}, template_version="tv-h" if rule else "tv",
                      base_template_version="tv" if rule else None, science_hash=f"sci-{spec.proposer.kind}",
                      host_packages={"python": "3.12"}, prereg_version=prereg).to_json()


def rec(spec: dict, a: int, *, k: int, parent, inc: int, V, T, accepted: bool, kind: str, model=None,
        T_rows: int = M) -> dict:
    lid = config.LoopSpec.from_json(spec).loop_id
    ident = dict(run_id="test", loop_id=lid, namespace=spec["namespace"], instance_id=spec["instance_id"],
                 card_hash=spec["card_hash"], draw=spec["draw"], n_val=spec["n_val"], arm=spec["arm"],
                 disclosure=spec["disclosure"], K=spec["K"], proposer_label=spec["proposer"]["label"],
                 eval_mode=spec["proposer"]["eval_mode"])
    r = records.new_record(**ident, a=a, t=k, k=k, parent_attempt=parent, incumbent_after=inc, proposer_kind=kind,
                           status="valid", accepted=accepted, would_accept=accepted if a else None,
                           proposal_sha256=f"s{a}", cpu_seconds=1.0, llm_cost_usd=0.0,
                           created_utc=f"2026-11-02T00:00:0{a}+00:00", committed_utc=f"2026-11-02T00:01:0{a}+00:00",
                           V_ll=V, V_err=0.3, T_ll=T, T_err=0.3, T_rows=T_rows, model_returned=model,
                           label_status="resolved" if a else None)
    return records.check_record(r)


def default_value(spec: config.LoopSpec) -> dict:
    """A loop's V_0, T_0, V_K, T_K and σ0: optimism of order σ0 / √n, varying by loop; every V and T carries the
    sentinel number (T11: only differences enter the estimates)."""
    i = INST.index(spec.instance_id) if spec.instance_id in INST else 0
    s0 = 0.4 + 0.05 * i + 0.01 * spec.draw
    su = s0 / math.sqrt(spec.n_val)
    h = (zlib.crc32(spec.loop_id.encode()) % 1000) / 1000.0
    O = su * ({"llm": 1.4, "c3-tpe": 1.0, "c2": 0.9}.get(spec.proposer.kind, 0.7) + 0.5 * (h - 0.5))
    tg = su * (0.4 + 0.2 * h)
    V0, T0 = MARK_NUM + 0.6 + 0.01 * spec.draw, MARK_NUM + 0.55 + 0.01 * spec.draw
    return {"s0": s0, "V0": V0, "T0": T0, "VK": V0 - (O + tg), "TK": T0 - tg}


def loop_files(spec: config.LoopSpec, v: dict, prereg: str, *, k_last: int = 100) -> dict:
    """One loop's files: index 0 and one accepted attempt at k = k_last (below K: truncated, carried forward)."""
    sj = pin(spec, prereg)
    kind = spec.proposer.kind
    k0 = "c2-base" if kind == "c2" else "starter"
    model = MODEL_RETURNED if kind == "llm" else None
    recs = [rec(sj, 0, k=0, parent=None, inc=0, V=v["V0"], T=v["T0"], accepted=True, kind=k0),
            rec(sj, 1, k=k_last, parent=0, inc=1, V=v["VK"], T=v["TK"], accepted=True, kind=kind, model=model)]
    truncated = k_last < spec.K
    info = {"loop_id": spec.loop_id, "exit_reason": "truncated" if truncated else "done", "done": True,
            "truncated": truncated, "K_reached": k_last, "attempts": 1, "valid": 1, "accepted": 1,
            "final_incumbent": 1, "sigma0_ll": v["s0"], "sigma0_err": v["s0"] / 2, "T_0": v["T0"],
            "tier_mismatches": 0}
    check = {"status": "complete", "agree": True, "n_checked": 1} if kind in config.CONTROL_KINDS else None
    return {"spec": sj, "recs": recs, "info": info, "check": check}


def write_loop(raw_run: Path, f: dict) -> Path:
    lid = config.LoopSpec.from_json(f["spec"]).loop_id
    d = raw_run / "loops" / lid
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(f["spec"], indent=1), encoding="utf-8")
    (d / "proposals.jsonl").write_text("".join(records.dumps(r, separators=(",", ":")) + "\n" for r in f["recs"]),
                                       encoding="utf-8")
    if f["info"] is not None:
        (d / "loop.json").write_text(json.dumps(f["info"], indent=1), encoding="utf-8")
    if f["check"] is not None:
        (d / scheck.CHECK).write_text(json.dumps(f["check"]), encoding="utf-8")
    return d


def make_runs(e: Env, *, value=default_value, mutate=None, others: bool = False, partition_order=None) -> None:
    """Both runs under e.raw / e.com from the small configs: every loop of the sides (luna; C3-TPE and C2 at
    n = 200), and with ``others`` one loop of each other control (proposer, n). ``mutate(side, spec, files)`` may
    change a loop's files, or return None to leave the loop unstarted."""
    for run in H.INPUT_RUNS:
        cfg = config.load_config(e.configs[run])
        seen = set()
        for spec in cfg.loops:
            side = H.side_of(spec.to_json())
            if side is None:
                key = (spec.proposer.label, spec.n_val)
                if not others or key in seen:
                    continue
                seen.add(key)
            f = loop_files(spec, value(spec), H.FROZEN_PREREG)
            if mutate is not None:
                f = mutate(side, spec, f)
                if f is None:
                    continue
            write_loop(e.raw / run, f)
        c = e.com / run
        c.mkdir(parents=True)
        ids = [s.loop_id for s in cfg.loops]
        if partition_order is not None:
            ids = partition_order(ids)
        (c / "partition.json").write_text(json.dumps({"loops": ids, "config_sha256": cfg.sha256}), encoding="utf-8")
        sessions = [{"science_hash": {"llm": "sci-llm"} if run == H.LUNA_RUN else
                     {k: f"sci-{k}" for k in ("c2", "c3-tpe", "c3-random", "c5")}, "infra_hash": "i"}]
        (c / "meta.json").write_text(json.dumps({"start": {"run_id": run, "evaluator": "test"},
                                                 "final": {"sessions": sessions}}), encoding="utf-8")
        (c / "sessions.jsonl").write_text(json.dumps({"type": "start"}) + "\n", encoding="utf-8")


def argv_real(e: Env, rid: str = "t-run", *extra) -> list[str]:
    return ["interim", "--input-run", H.LUNA_RUN, "--input-run", H.CONTROLS_RUN, "--prereg-version", e.sha,
            "--run-id", rid, "--commit", COMMIT, "--raw-root", str(e.raw), "--committed-root", str(e.com), *extra]


def argv_states(e: Env, rid: str = "t-run", *extra) -> list[str]:
    """``states``' command line: the real run's without --committed-root (section 15 item 1)."""
    return ["states", "--input-run", H.LUNA_RUN, "--input-run", H.CONTROLS_RUN, "--prereg-version", e.sha,
            "--run-id", rid, "--commit", COMMIT, "--raw-root", str(e.raw), *extra]


def call(capsys, argv) -> tuple[int, str, str]:
    code = H.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def fixed_patterns() -> list[re.Pattern]:
    states = [re.escape(t.format(**H.DESIGN_COUNTS)) + ": (true|false)" for t in H.STATE_LINES]
    return [re.compile(p) for p in (*states, r"loop list sha256: [0-9a-f]{64}",
                                    r"(h1h2|sensitivity)\.json sha256: [0-9a-f]{64}", "done",
                                    "refused: (" + "|".join(map(re.escape, H.REFUSALS)) + ")",
                                    "stop and ask: (" + "|".join(map(re.escape, H.STOPS)) + ")",
                                    re.escape(H.ERRORS_NOT_WRITTEN))]


def assert_fixed(out: str, err: str) -> None:
    """Only fixed lines on stdout, nothing on stderr, and no planted sentinel anywhere on the console."""
    assert err == ""
    pats = fixed_patterns()
    for line in out.splitlines():
        assert any(p.fullmatch(line) for p in pats), line
    low = out.lower()
    assert MARK not in low and "987654" not in low and "-model" not in low


def outputs(e: Env, rid: str = "t-run") -> Path:
    return e.tmp / "out" / rid  # H.OUT_ROOT as setup_env sets it (never the checkout's results/)


def rows_direct(e: Env) -> tuple[list[dict], list[dict]]:
    """The rows by the frozen chain, written out here: load_run, the selection by line fields, loop_row,
    committed, loop_line, reads, sorted."""
    runs = [ls.load_run(r, e.raw, e.com) for r in H.INPUT_RUNS]
    lines = {"luna": [], "tpe": []}
    for run in runs:
        for lg in run.loops:
            ln = ls.loop_line(ls.committed(ls.loop_row(lg, run, {})))
            side = line_side(ln)
            if side in lines:
                lines[side].append(ln)
    key = lambda r: (r["namespace"], r["instance_id"], r["draw"], r["n_val"])  # noqa: E731
    return (sorted(inf.reads(lines["luna"], K=100), key=key), sorted(inf.reads(lines["tpe"], K=100), key=key))


def line_side(ln: dict) -> str | None:
    """The selection written from the line's fields (as the interface states it), not from h1h2's predicate."""
    if (ln["namespace"], ln["arm"], ln["disclosure"], ln["K"]) != ("main", "F1", "D1", 100):
        return None
    if ln["proposer_kind"] == "llm" and ln["proposer_label"] == "luna-flex" and ln["model_requested"] == \
            "gpt-6-luna" and ln["n_val"] in (200, 2000, 20000):
        return "luna"
    if ln["proposer_kind"] == "c3-tpe" and ln["n_val"] == 200:
        return "tpe"
    return None


def direct_results(luna, tpe, B=B_TEST) -> dict:
    l200 = [r for r in luna if r["n_val"] == 200]
    return {"h1_slope": {"bootstrap": inf.h1_slope(luna, B=B), "mixed": mm.h1_mixed(luna)},
            "h2_share": {"bootstrap": inf.h2_share(l200, B=B), "mixed": mm.h2_share(l200)},
            "tpe_contrast": {"bootstrap": inf.tpe_contrast(l200, tpe, B=B), "mixed": mm.tpe_contrast(l200, tpe)}}


def as_json(obj):
    return json.loads(H._json_text(obj))


# T1, T2: the route and the six calls ----------------------------------------------------------------------------------
def test_t1_the_in_process_route_equals_the_loop_summary_command(env, capsys):
    make_runs(env, others=True)
    out = env.tmp / "cli"
    assert ls.main(["--run-id", H.LUNA_RUN, "--run-id", H.CONTROLS_RUN, "--raw-root", str(env.raw),
                    "--committed-root", str(env.com), "--ref-root", str(env.tmp / "no-ref"), "--out", str(out)]) == 0
    capsys.readouterr()
    cli = [json.loads(x) for x in (out / "loops.jsonl").read_text(encoding="utf-8").splitlines()]
    dz = H.design()
    runs = [ls.load_run(r, env.raw, env.com) for r in H.INPUT_RUNS]
    kept, _ = H.select(runs, dz)
    mine = H.lines_of(kept)
    by_id = {(c["run_id"], c["loop_id"]): c for c in cli}
    for side in H.COMPUTED:
        assert len(mine[side]) == H.DESIGN_COUNTS[side]
        for ln in mine[side]:
            assert json.loads(json.dumps(ln)) == by_id[(ln["run_id"], ln["loop_id"])]
    rows = H.primary_rows(mine)
    for side in H.COMPUTED:
        cli_rows = H.order(inf.reads([c for c in cli if line_side(c) == side], K=100))
        assert rows[side] == cli_rows
    assert (rows["luna"], rows["tpe"]) == rows_direct(env)


def test_t2_the_six_results_equal_direct_frozen_calls(env, capsys, monkeypatch):
    real_fits(monkeypatch)
    make_runs(env, others=True)
    seen = []
    for name in ("h1_slope", "h2_share", "tpe_contrast"):
        fn = getattr(inf, name)

        def wrap(*a, _fn=fn, _name=name, **kw):
            seen.append((_name, kw.get("B")))
            return _fn(*a, **kw)
        monkeypatch.setattr(inf, name, wrap)
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", 7)  # the frozen defaults are bound at definition; B is passed
    code, out, err = call(capsys, argv_real(env))
    assert code == 0, out
    assert_fixed(out, err)
    assert sorted(seen) == sorted([(n, B_TEST) for n in ("h1_slope", "h2_share", "tpe_contrast")] * 2)
    luna, tpe = rows_direct(env)
    direct = direct_results(luna, tpe)
    mine = H.six_calls(luna, tpe, B_TEST)
    for t in H.TESTS:
        ev = H.BOOT_FIELDS[t][0]
        assert np.array_equal(mine[t]["bootstrap"][ev].reps, direct[t]["bootstrap"][ev].reps, equal_nan=True)
        assert mine[t]["bootstrap"][ev].point == direct[t]["bootstrap"][ev].point
    body = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    assert body["tests"] == as_json(H.tests_block(direct))
    # the three fields item 9's independent check reads (docs/h1h2-interface.md)
    assert body["tests"]["h1_slope"]["bootstrap"]["point"] == direct["h1_slope"]["bootstrap"]["slope"].point
    assert body["tests"]["h2_share"]["bootstrap"]["point"] == direct["h2_share"]["bootstrap"]["contrast"].point
    assert body["tests"]["tpe_contrast"]["bootstrap"]["point"] == \
        direct["tpe_contrast"]["bootstrap"]["contrast"].point
    for t in H.TESTS:
        assert isinstance(body["tests"][t]["bootstrap"]["point"], float)


def test_selection_is_on_spec_fields_before_loop_row(env, capsys, monkeypatch):
    make_runs(env, others=True)
    called = []
    real = ls.loop_row

    def spy(lg, run, pairs):
        called.append(lg.loop_id)
        return real(lg, run, pairs)
    monkeypatch.setattr(ls, "loop_row", spy)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0
    dz = H.design()
    assert sorted(called) == sorted(dz.loops["luna"] + dz.loops["tpe"])  # never C2, C5, C3-random or other n


def test_the_frozen_defaults_and_constants():
    assert H.PRIMARY_B == inf.PRIMARY_BOOTSTRAP == 20_000
    assert H.FROZEN_PREREG == "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
    assert H.PREREG_CHECK_GIT is True and H.PREREG_PATH == REPO / "PREREG.md"
    assert H.OUT_ROOT == REPO / "results" / "raw" / "h1h2"
    assert H.SYNTHETIC_ROOT == REPO / "results" / "raw" / "h1h2-synthetic"
    assert H.CONFIGS == {"m2-f1-grid": REPO / "harness" / "configs" / "m2-f1-grid.json",
                         "m2-controls": REPO / "harness" / "configs" / "m2-controls.json"}
    assert (H.MACHINE, H.FACTOR, H.READ_K, H.NS, H.N200) == ("h285", 0.292, 100, (200, 2000, 20000), 200)


def test_the_committed_configs_give_the_design_and_the_loop_list_rebuilds_from_them():
    """The committed configs (read only) give 360 luna, 120 C3-TPE and 120 C2 loops; the printed loop list's sha256
    is rebuilt here from the configs alone, in the form the docstring states."""
    dz = H.design()
    assert {s: len(v) for s, v in dz.loops.items()} == {"luna": 360, "tpe": 120, "c2": 120}
    for run in H.INPUT_RUNS:
        assert dz.configs[run]["sha256"] == hashlib.sha256(H.CONFIGS[run].read_bytes()).hexdigest()
    grid = config.load_config(H.CONFIGS[H.LUNA_RUN])
    ctl = config.load_config(H.CONFIGS[H.CONTROLS_RUN])
    want = sorted([("m2-f1-grid", s.loop_id) for s in grid.loops] +
                  [("m2-controls", s.loop_id) for s in ctl.loops
                   if s.n_val == 200 and s.proposer.kind in ("c3-tpe", "c2")])
    assert len(want) == 600
    text = "".join(f"{r}\t{lid}\ttrue\n" for r, lid in want)
    states = [{"run_id": H.SIDE_RUN[s], "loop_id": lid, "done": True} for s in H.SIDES for lid in dz.loops[s]]
    assert H.loop_list_sha256(states) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert all(s.proposer.model == "gpt-6-luna" and s.proposer.label == "luna-flex" for s in grid.loops)
    # section 15 item 5: with item D's four lines true, the loop list's sha256 can only be this one
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == LOOP_LIST_SHA256
    assert H.loop_list_sha256(states) == LOOP_LIST_SHA256


def test_the_printed_loop_list_sha256_is_the_configs(env, capsys):
    make_runs(env)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0
    grid = config.load_config(env.configs[H.LUNA_RUN])
    ctl = config.load_config(env.configs[H.CONTROLS_RUN])
    want = sorted([(H.LUNA_RUN, s.loop_id) for s in grid.loops] + [(H.CONTROLS_RUN, s.loop_id) for s in ctl.loops
                                                                   if s.n_val == 200 and s.proposer.kind in
                                                                   ("c3-tpe", "c2")])
    sha = hashlib.sha256("".join(f"{r}\t{lid}\ttrue\n" for r, lid in want).encode("utf-8")).hexdigest()
    assert f"loop list sha256: {sha}" in out.splitlines()


# T3: hand values ------------------------------------------------------------------------------------------------------
def test_t3_hand_values(env, capsys):
    """Luna: every loop's optimism exactly c / √n, so H1's per-n means follow n^(−1/2) and the slope is −0.5; H2's
    share contrast and luna − TPE from the fixture's values by hand."""
    c, tg_luna, tg_tpe = 0.04, 0.3, 0.2
    vals = {}

    def value(spec):
        i = INST.index(spec.instance_id)
        s0 = 0.5 + 0.1 * i
        n = spec.n_val
        V0, T0 = 0.7, 0.6
        if spec.proposer.kind == "llm":
            O, tg = c / math.sqrt(n), tg_luna * s0 / math.sqrt(n)
        else:
            O, tg = (0.5 + 0.1 * spec.draw) * s0 / math.sqrt(n), tg_tpe * s0 / math.sqrt(n)
        vals[spec.loop_id] = (s0, O, tg, n, spec.proposer.kind, spec.instance_id, spec.draw)
        return {"s0": s0, "V0": V0, "T0": T0, "VK": V0 - (O + tg), "TK": T0 - tg}
    make_runs(env, value=value)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0
    body = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))["tests"]
    assert body["h1_slope"]["bootstrap"]["point"] == pytest.approx(-0.5, abs=1e-12)
    luna200 = [v for v in vals.values() if v[4] == "llm" and v[3] == 200]
    share = np.mean([0.5 * (O + tg) / (s0 / math.sqrt(n)) - tg / (s0 / math.sqrt(n))
                     for s0, O, tg, n, *_ in luna200])
    assert body["h2_share"]["bootstrap"]["point"] == pytest.approx(share, abs=1e-12)
    tpe = {(v[5], v[6]): v for v in vals.values() if v[4] == "c3-tpe"}
    diff = np.mean([O / (s0 / math.sqrt(n)) - tpe[(i, d)][1] / (tpe[(i, d)][0] / math.sqrt(200))
                    for s0, O, tg, n, _k, i, d in luna200])
    assert body["tpe_contrast"]["bootstrap"]["point"] == pytest.approx(diff, abs=1e-12)
    assert body["h1_slope"]["bootstrap"]["fields"]["n_loops"] == H.DESIGN_COUNTS["luna"]
    assert body["tpe_contrast"]["bootstrap"]["fields"]["n_pairs"] == H.DESIGN_COUNTS["tpe"]
    assert body["tpe_contrast"]["bootstrap"]["fields"]["only_a"] == 0


# T4: decoys -----------------------------------------------------------------------------------------------------------
def _extra_loop(e: Env, run: str, **change) -> None:
    cfg = config.load_config(e.configs[H.LUNA_RUN])
    spec = dataclasses.replace(cfg.loops[0], **change)
    write_loop(e.raw / run, loop_files(spec, default_value(spec), H.FROZEN_PREREG))


@pytest.mark.parametrize("change", [{"disclosure": "D2"}, {"K": 300, "max_attempts": 450},
                                    {"namespace": "pilot", "draw": 0}, {"n_val": 500}])
def test_t4_a_started_loop_outside_the_grid_config_stops(env, capsys, change):
    make_runs(env)
    _extra_loop(env, H.LUNA_RUN, **change)
    code, out, err = call(capsys, argv_real(env))
    assert code == 3 and "stop and ask: loop-not-in-config" in out.splitlines()
    assert_fixed(out, err)
    assert sorted(p.name for p in outputs(env).iterdir()) == [H.ERRORS_FILE]


@pytest.mark.parametrize("model", ["glm-5.3", "gpt-6-luna-x", "gpt-6-luna-2026-10-01"])
def test_t4_a_designed_loop_of_another_model_is_not_done(env, capsys, model):
    first = []

    def mutate(side, spec, f):
        if side == "luna" and not first:
            first.append(spec.loop_id)
            f["spec"]["proposer"]["model"] = model
        return f
    make_runs(env, mutate=mutate)
    code, out, err = call(capsys, argv_real(env))
    assert code == 3 and out.splitlines()[0].endswith(": false") and "stop and ask: loop-states" in out
    assert_fixed(out, err)


def test_t4_the_other_controls_are_simply_not_selected(tmp_path, monkeypatch, capsys):
    a = setup_env(tmp_path / "a", monkeypatch)
    make_runs(a)
    assert call(capsys, argv_real(a, "plain"))[0] == 0
    b = setup_env(tmp_path / "b", monkeypatch)
    make_runs(b, others=True)
    assert call(capsys, argv_real(b, "decoys"))[0] == 0
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.STATES_FILE):
        assert (tmp_path / "a" / "out" / "plain" / name).read_bytes() == \
            (tmp_path / "b" / "out" / "decoys" / name).read_bytes()
    # item 2: nothing is computed, counted or recorded from the loops not selected, so meta.json is the same with and
    # without them, apart from the fields that name the run, its paths and its times; it says only that they were loaded
    ma = json.loads((tmp_path / "a" / "out" / "plain" / H.META_FILE).read_text(encoding="utf-8"))
    mb = json.loads((tmp_path / "b" / "out" / "decoys" / H.META_FILE).read_text(encoding="utf-8"))
    varying = {"run_id", "command", "raw_root", "committed_root", "raw_logs", "freeze_record", "configs",
               "started_utc", "finished_utc", "cpu_seconds"}
    assert {k: v for k, v in ma.items() if k not in varying} == {k: v for k, v in mb.items() if k not in varying}
    assert ma["not_selected"] == mb["not_selected"] == H.NOT_SELECTED


def test_item2_the_flags_read_the_selected_loops_own_specs_only(env, capsys):
    """Item 3's recorded flags come from the selected loops' specs: another science hash in a session record (of a
    selected kind or not) or in a loop not selected changes nothing."""
    def mutate(side, spec, f):
        if side is None or side == "c2":
            f["spec"]["science_hash"] = "sci-not-selected"
            f["spec"]["machine_time_factor"] = 0.303
        return f
    make_runs(env, others=True, mutate=mutate)
    for run, extra in ((H.CONTROLS_RUN, {"c3-tpe": "sci-c3-tpe-other", "c5": "sci-c5-other", "c2": "sci-c2-other"}),
                       (H.LUNA_RUN, {"llm": "sci-llm-other"})):
        p = env.com / run / "meta.json"
        meta = json.loads(p.read_text(encoding="utf-8"))
        meta["final"]["sessions"].append({"science_hash": extra, "infra_hash": "i2"})
        p.write_text(json.dumps(meta), encoding="utf-8")
    code, out, err = call(capsys, argv_real(env))
    assert code == 0, out
    flags = json.loads((outputs(env) / H.META_FILE).read_text(encoding="utf-8"))["flags"]
    assert flags["science_hashes"] == {"science_hashes": {"c3-tpe": ["sci-c3-tpe"], "llm": ["sci-llm"]},
                                       "mixed_science_hash": []}
    assert flags["machine_mix"]["machines"] == ["h285"] and flags["machine_mix"]["variants"] == []
    assert flags["machine_mix"]["factors"] == [{"machine": "h285", "machine_time_factor": 0.292,
                                                "loops": H.DESIGN_COUNTS["luna"] + H.DESIGN_COUNTS["tpe"]}]
    assert flags["headroom_mix"] == {"cells": [], "variants": []}


# T5: item 3's stops ---------------------------------------------------------------------------------------------------
def _one(side_want, change):
    done = []

    def mutate(side, spec, f):
        if side == side_want and not done:
            done.append(spec.loop_id)
            return change(f)
        return f
    return mutate


def _spec_set(**kv):
    def change(f):
        f["spec"].update(kv)
        return f
    return change


def _on_the_n100(f):
    """A loop of the N100: its spec has no machine fields (``harness.config.experiment_key`` refuses "n100")."""
    f["spec"].pop("machine")
    f["spec"].pop("machine_time_factor")
    return f


def _rec0_kind(kind):
    def change(f):
        f["recs"][0]["proposer_kind"] = kind
        return f
    return change


def _model(m):
    def change(f):
        f["recs"][1]["model_returned"] = m
        return f
    return change


def _no_records(f):
    f["recs"] = []
    return f


def _T_unknown(f):
    f["recs"][1]["T_rows"] = M // 2  # not the full set, no dT_full: T_K unknown
    return f


def _no_sigma(f):
    f["info"]["sigma0_ll"] = None
    return f


def _nan_V0(f):
    f["recs"][0]["V_ll"] = float("nan")
    return f


@pytest.mark.parametrize("side,change,code", [
    ("luna", _spec_set(prereg_version="0" * 64), "prereg-version"),
    ("tpe", _spec_set(prereg_version=None), "prereg-version"),
    ("luna", _on_the_n100, "machine"),
    ("tpe", _spec_set(machine_time_factor=0.303), "machine"),
    ("tpe", _rec0_kind("c2-base"), "index0"),
    ("luna", _model("gpt-6-luna-2026-10-01"), "models-returned"),
    ("luna", _no_records, "done-flags"),
    ("luna", _T_unknown, "no-row"),
    ("tpe", _no_sigma, "no-row"),
    ("luna", _nan_V0, "no-row"),
])
def test_t5_each_stop(env, capsys, side, change, code):
    make_runs(env, mutate=_one(side, change))
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 3 and f"stop and ask: {code}" in out.splitlines(), out
    assert all(line.endswith(": true") for line in out.splitlines()[:4])  # item D passed: these are item 3's
    assert_fixed(out, err)
    assert sorted(p.name for p in outputs(env).iterdir()) == [H.ERRORS_FILE]


def test_t5_a_designed_loop_missing_from_the_loaded_run_stops(env, capsys):
    make_runs(env, partition_order=lambda ids: [i for i in ids if not i.endswith("-luna-flex") or "-d1-n200-" not in i])
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 3 and "stop and ask: designed-loop-missing" in out.splitlines()
    assert_fixed(out, err)


def test_t5_an_unpaired_cell_stops(tmp_path, monkeypatch, capsys):
    e = setup_env(tmp_path, monkeypatch, ctl_draws=(0,))
    make_runs(e)
    rc, out, err = call(capsys, argv_real(e))
    assert rc == 3 and "stop and ask: unpaired-cell" in out.splitlines()
    assert_fixed(out, err)
    assert f"{len(INST)} luna-only and 0 TPE-only cells" in (outputs(e) / H.ERRORS_FILE).read_text(encoding="utf-8")


def test_t5_an_unpaired_cell_stops_in_the_tpe_only_direction(tmp_path, monkeypatch, capsys):
    """C3-TPE loops at a draw the luna grid does not have: n = 200 cells with no luna partner."""
    e = setup_env(tmp_path, monkeypatch, ctl_draws=(0, 1, 2))
    make_runs(e)
    rc, out, err = call(capsys, argv_real(e))
    assert rc == 3 and "stop and ask: unpaired-cell" in out.splitlines()
    assert all(line.endswith(": true") for line in out.splitlines()[:4])  # item D passed: this is item 3's stop
    assert_fixed(out, err)
    assert sorted(p.name for p in outputs(e).iterdir()) == [H.ERRORS_FILE]
    assert f"0 luna-only and {len(INST)} TPE-only cells" in (outputs(e) / H.ERRORS_FILE).read_text(encoding="utf-8")


@pytest.mark.parametrize("side", ["luna", "tpe"])
@pytest.mark.parametrize("digits,ok", [(12, True), (11, False)])
def test_t5_reading_4_a_recorded_prereg_version_of_12_or_more_hex_digits(env, capsys, side, digits, ok):
    """Claude's reading 4: a loop's recorded PREREG version may be a prefix of 12 or more hex digits of the frozen
    sha256 (as ``gates.prereg`` and ``m2_progress`` accept); 11 digits is not the frozen PREREG."""
    make_runs(env, mutate=_one(side, _spec_set(prereg_version=env.sha[:digits])))
    rc, out, err = call(capsys, argv_real(env))
    assert_fixed(out, err)
    if ok:
        assert rc == 0 and out.splitlines()[-1] == "done"
    else:
        assert rc == 3 and out.splitlines()[-1] == "stop and ask: prereg-version"


def test_reading_4_frozen_version():
    sha = H.FROZEN_PREREG
    assert all(H._frozen_version(sha[:k]) for k in (12, 13, 40, 64))
    assert not any(H._frozen_version(v) for v in (sha[:11], sha[:12].upper(), "", None, sha + "0",
                                                  ("0" if sha[0] != "0" else "1") + sha[1:12]))


# item 3: "recorded, never refused" ------------------------------------------------------------------------------------
def _sci_other(f):
    f["spec"]["science_hash"] = "sci-other"
    return f


def _no_headroom_rule(f):
    """A luna loop with no predict headroom rule (the pinned spec's no-rule form: no rule, no base template, the
    fixture's plain template version)."""
    f["spec"].update(accept_predict_headroom=None, base_template_version=None, template_version="tv")
    return f


@pytest.mark.parametrize("plant", ["science-hash", "headroom", "both"])
def test_item3_mixed_science_hashes_and_headroom_rules_are_recorded_never_refused(tmp_path, monkeypatch, capsys,
                                                                                   plant):
    """One luna loop under another science hash, one with no headroom rule, or both (two loops): the run is done,
    each flag is set, and the loops enter with the estimates a clean run gives (nothing pooled or dropped silently)."""
    clean = setup_env(tmp_path / "clean", monkeypatch)
    make_runs(clean)
    assert call(capsys, argv_real(clean, "clean"))[0] == 0
    e = setup_env(tmp_path / "mixed", monkeypatch)
    todo = {"science-hash": [_sci_other], "headroom": [_no_headroom_rule],
            "both": [_sci_other, _no_headroom_rule]}[plant]

    def mutate(side, spec, f):
        return todo.pop(0)(f) if side == "luna" and todo else f
    make_runs(e, mutate=mutate)
    assert todo == []
    code, out, err = call(capsys, argv_real(e, "mixed"))
    assert code == 0 and out.splitlines()[-1] == "done", out
    assert_fixed(out, err)
    meta = json.loads((outputs(e, "mixed") / H.META_FILE).read_text(encoding="utf-8"))
    hashes, head = meta["flags"]["science_hashes"], meta["flags"]["headroom_mix"]
    if plant in ("science-hash", "both"):
        assert hashes["mixed_science_hash"] == ["llm"] and hashes["science_hashes"]["llm"] == ["sci-llm", "sci-other"]
    else:
        assert hashes["mixed_science_hash"] == []
    if plant in ("headroom", "both"):
        assert head["cells"] == [] and len(head["variants"]) == 1  # one luna loop per cell: the variant is flagged
        assert [v["accept_predict_headroom"] for v in head["variants"][0]["values"]][0] is None
    else:
        assert head == {"cells": [], "variants": []}
    cm = json.loads((tmp_path / "clean" / "out" / "clean" / H.META_FILE).read_text(encoding="utf-8"))
    assert meta["sides"] == cm["sides"]
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE):
        mine = json.loads((outputs(e, "mixed") / name).read_text(encoding="utf-8"))
        theirs = json.loads((tmp_path / "clean" / "out" / "clean" / name).read_text(encoding="utf-8"))
        assert mine["tests"] == theirs["tests"], name


def test_t5_a_frozen_refusal_in_the_primary_reading_stops(env, capsys, monkeypatch):
    make_runs(env)

    def refuse(*a, **k):
        raise ValueError(f"{MARK} {MARK_NUM}")
    monkeypatch.setattr(mm, "h2_share", refuse)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 3 and "stop and ask: frozen-refused" in out.splitlines()
    assert_fixed(out, err)
    assert MARK in (outputs(env) / H.ERRORS_FILE).read_text(encoding="utf-8")


# T6: item D's lines ---------------------------------------------------------------------------------------------------
def _not_done(f):
    f["info"]["done"] = False
    f["info"]["exit_reason"] = "paused"
    return f


def _check(**kv):
    def change(f):
        f["check"] = None if kv.get("missing") else {**f["check"], **kv}
        return f
    return change


@pytest.mark.parametrize("side,change,pattern", [
    ("luna", _not_done, (False, True, True, True)),
    ("luna", lambda f: None, (False, True, True, True)),  # not started
    ("tpe", _not_done, (True, False, True, False)),
    ("c2", _not_done, (True, True, False, True)),
    ("tpe", _check(missing=True), (True, True, True, False)),
    ("tpe", _check(status="pending"), (True, True, True, False)),
    ("tpe", _check(agree=False), (True, True, True, False)),
    ("tpe", _check(status="skipped", agree=None), (True, True, True, False)),
])
def test_t6_each_item_d_false_stops_with_nothing_computed(env, capsys, monkeypatch, side, change, pattern):
    make_runs(env, mutate=_one(side, change))

    def no_load(*a, **k):
        raise AssertionError("no record is loaded after a false line")
    monkeypatch.setattr(ls, "load_run", no_load)
    rc, out, err = call(capsys, argv_real(env))
    lines = out.splitlines()
    assert rc == 3
    assert [ln.endswith(": true") for ln in lines[:4]] == list(pattern)
    assert lines[4:] == ["stop and ask: loop-states"]  # no loop list sha256
    assert_fixed(out, err)
    assert sorted(p.name for p in outputs(env).iterdir()) == [H.ERRORS_FILE]


def watch_files(monkeypatch, console: io.StringIO, *, until_first_line: bool) -> tuple[list, list]:
    """``io.open``, ``builtins.open`` (so ``Path.open``, ``read_text`` and ``read_bytes`` too), ``os.open``,
    ``Path.iterdir``, ``os.scandir`` and ``os.listdir`` wrapped, and ``sys.stdout`` set to ``console`` (main binds its
    console when it starts): each open, with its mode, and each listing is noted while ``live[0]`` is true and, with
    ``until_first_line``, until the first line is written to ``console``. Returns (the events, live)."""
    events: list = []
    live = [True]

    def note(kind, target, mode=None):
        if live[0] and not (until_first_line and console.getvalue()):
            events.append((kind, target, mode))

    real_open, real_os_open = builtins.open, os.open
    real_iterdir, real_scandir, real_listdir = Path.iterdir, os.scandir, os.listdir

    def w_open(file, *a, **k):
        note("open", file, a[0] if a else k.get("mode", "r"))
        return real_open(file, *a, **k)

    def w_os_open(path, *a, **k):
        note("open", path)
        return real_os_open(path, *a, **k)

    def w_iterdir(self):
        note("list", self)
        return real_iterdir(self)

    def w_scandir(*a, **k):
        note("list", a[0] if a else k.get("path", "."))
        return real_scandir(*a, **k)

    def w_listdir(*a, **k):
        note("list", a[0] if a else k.get("path", "."))
        return real_listdir(*a, **k)
    for obj, name, fn in ((builtins, "open", w_open), (io, "open", w_open), (os, "open", w_os_open),
                          (Path, "iterdir", w_iterdir), (os, "scandir", w_scandir), (os, "listdir", w_listdir),
                          (sys, "stdout", console)):
        monkeypatch.setattr(obj, name, fn)
    return events, live


def assert_item_d_allow_list(env: Env, events: list, *, appended: frozenset = frozenset()) -> None:
    """Item D's blinding allow-list: the only files opened are the configs, PREREG.md, the freeze record, the four
    frozen .py files, each run's run.lock and, of the designed loops only, spec.json, loop.json and
    sandbox_check.json; nothing under the committed root, no proposal record, no other loop, and no folder listed
    (every one of those files is seen opened, so the wrappers saw the opens). A path in ``appended`` (a run's own
    errors.txt) may also be opened, for appending only."""
    dz = H.design()
    designed = {(H.SIDE_RUN[s], lid) for s in H.SIDES for lid in dz.loops[s]}
    raw, com = env.raw.resolve(), env.com.resolve()
    exact = {Path(p).resolve() for p in (*env.configs.values(), H.PREREG_PATH, H.FREEZE_RECORD_FILE,
                                         *(H.REPO / f for f in H.FROZEN_FILES))}
    writes = {Path(p).resolve() for p in appended}
    seen: Counter = Counter()
    fixed: set = set()
    for kind, target, mode in events:
        assert kind == "open" and not isinstance(target, int), (kind, target)  # no listing, no descriptor
        p = Path(os.fsdecode(target)).resolve()
        if p in writes:
            assert isinstance(mode, str) and mode.startswith("a"), (p, mode)
            continue
        if p in exact:
            fixed.add(p)
            continue
        assert p != com and com not in p.parents, p
        assert raw in p.parents, p
        rel = p.relative_to(raw).parts
        lock = len(rel) == 2 and rel[0] in H.INPUT_RUNS and rel[1] == "run.lock"
        item_d = (len(rel) == 4 and rel[1] == "loops" and (rel[0], rel[2]) in designed
                  and rel[3] in ("spec.json", "loop.json", scheck.CHECK))
        assert lock or item_d, p
        seen[rel[-1]] += 1
    assert seen["spec.json"] == len(designed) and seen["run.lock"] == len(H.INPUT_RUNS)
    assert seen["loop.json"] > 0 and seen[scheck.CHECK] > 0 and fixed == exact  # the wrappers saw every open


@pytest.mark.parametrize("change", [None, _not_done], ids=["success", "false-line"])
def test_item_d_opens_only_its_own_files_before_the_first_console_line(env, monkeypatch, change):
    """Item D's blinding: until the first console line, the only files opened are item D's allow-list
    (``assert_item_d_allow_list``)."""
    make_runs(env, others=True, mutate=None if change is None else _one("c2", change))
    console = io.StringIO()  # main binds its console when it starts: the first line written ends the watch
    events, live = watch_files(monkeypatch, console, until_first_line=True)
    try:
        code = H.main(argv_real(env))
    finally:
        live[0] = False
    assert console.getvalue() and code == (0 if change is None else 3)
    if change is not None:
        assert console.getvalue().splitlines()[-1] == "stop and ask: loop-states"
    assert_item_d_allow_list(env, events)


# T7: refusals ---------------------------------------------------------------------------------------------------------
def _argv_without(e, flag):
    a = argv_real(e)
    i = a.index(flag)
    return a[:i] + a[i + 2:]


def _runs(e, *runs):
    a = [x for x in argv_real(e) if x not in ("--input-run", H.LUNA_RUN, H.CONTROLS_RUN)]
    return a + [y for r in runs for y in ("--input-run", r)]


@pytest.mark.parametrize("argv,code", [
    (lambda e: _runs(e, H.LUNA_RUN), "run-ids"),
    (lambda e: _runs(e), "run-ids"),
    (lambda e: _runs(e, H.LUNA_RUN, H.LUNA_RUN), "run-ids"),
    (lambda e: _runs(e, H.LUNA_RUN, H.CONTROLS_RUN, H.LUNA_RUN), "run-ids"),
    (lambda e: _runs(e, H.LUNA_RUN, H.CONTROLS_RUN, "m2-k300"), "run-ids"),
    (lambda e: _runs(e, "m2-k300", H.CONTROLS_RUN), "run-ids"),
    (lambda e: _runs(e, H.LUNA_RUN, "m2-controls-c3r-2k-20k"), "run-ids"),
    (lambda e: argv_real(e) + ["--bootstrap", str(B_TEST + 1)], "bootstrap"),
    (lambda e: [(x[:12] if x == e.sha else x) for x in argv_real(e)], "prereg"),
    (lambda e: [("0" * 64 if x == e.sha else x) for x in argv_real(e)], "prereg"),
    (lambda e: _argv_without(e, "--prereg-version"), "prereg"),
    (lambda e: _argv_without(e, "--commit"), "commit"),
    (lambda e: [("abc123" if x == COMMIT else x) for x in argv_real(e)], "commit"),
    (lambda e: [("../x" if x == "t-run" else x) for x in argv_real(e)], "run-id"),
    (lambda e: _argv_without(e, "--run-id"), "arguments"),
    (lambda e: argv_real(e) + ["--bogus"], "arguments"),
    (lambda e: ["status"] + argv_real(e)[1:], "arguments"),
])
def test_t7_argument_refusals_make_nothing(env, capsys, argv, code):
    make_runs(env)
    rc, out, err = call(capsys, argv(env))
    assert rc == 2 and out.splitlines() == [f"refused: {code}"]
    assert_fixed(out, err)
    assert not (env.tmp / "out").exists() and not (env.tmp / "states").exists()


@pytest.mark.parametrize("argv", [
    lambda e: ["interim", "--synthetic", "--run-id", "x"],
    lambda e: ["interim", "--synthetic", "--run-id", "m2-h1h2-interim"],  # item 7's real folder
    lambda e: ["interim", "--synthetic", "--run-id", "Dry-x"],
    lambda e: ["interim", "--synthetic", "--run-id", "dryx"],
    lambda e: argv_real(e, "dry-x"),
    lambda e: argv_real(e, "dry-m2-h1h2-interim"),
])
def test_item1_dry_and_real_run_ids_are_kept_apart(env, capsys, argv):
    """Items 7 and 8: a dry run's id starts with "dry-" and a real run's does not; either refused before any folder
    is made."""
    make_runs(env)
    rc, out, err = call(capsys, argv(env))
    assert rc == 2 and out.splitlines() == ["refused: run-id"] and err == ""
    assert not (env.tmp / "out").exists() and not (env.tmp / "syn").exists()


def test_item1_the_real_run_takes_item_7s_id_and_the_dry_run_its_own(env, capsys):
    """The real run under item 7's id, and a dry run beside it under a "dry-" id: neither touches the other's folder
    (the runner does not pin the real id: the launcher holds it as a constant, section 15 item 5)."""
    make_runs(env)
    code, out, err = call(capsys, argv_real(env, "m2-h1h2-interim"))
    assert code == 0 and out.splitlines()[-1] == "done"
    code, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-m2-h1h2-interim", "--bootstrap", "4"])
    assert code == 0 and out.splitlines()[-1] == "done"
    real = json.loads((outputs(env, "m2-h1h2-interim") / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    dry = json.loads((outputs(env, "dry-m2-h1h2-interim") / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    assert (real["synthetic"], dry["synthetic"]) == (False, True)  # every other test's real run uses "t-run"


def test_t7_b_must_be_20000_without_synthetic(env, capsys, monkeypatch):
    monkeypatch.setattr(H, "PRIMARY_B", 20_000)
    for b in ("400", "20001", "0"):
        rc, out, err = call(capsys, argv_real(env) + ["--bootstrap", b])
        assert rc == 2 and out.splitlines() == ["refused: bootstrap"]
    assert not (env.tmp / "out").exists()


def test_t7_an_existing_output_folder_is_never_touched(env, capsys):
    make_runs(env)
    out = outputs(env)
    out.mkdir(parents=True)
    (out / "keep.txt").write_text("x", encoding="utf-8")
    rc, o, err = call(capsys, argv_real(env))
    assert rc == 2 and o.splitlines() == ["refused: output-exists"]
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("git,codes", [
    (git_clean(git_commit="d" * 40), ["commit"]),
    (git_clean(git_dirty_tracked=True, dirty_reasons=["changed: analysis/h1h2.py"]), ["dirty-tree"]),
    (git_clean(git_untracked_code=True, untracked_code=["analysis/x.py"]), ["untracked-code"]),
    (git_clean(git_commit="d" * 40, git_dirty_tracked=True, git_untracked_code=True),
     ["commit", "dirty-tree", "untracked-code"]),
])
def test_t7_the_tree_must_be_clean_at_the_commit(env, capsys, monkeypatch, git, codes):
    make_runs(env)
    monkeypatch.setattr(H, "_git_state", lambda: git)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == [f"refused: {c}" for c in codes]
    assert_fixed(out, err)
    assert sorted(p.name for p in outputs(env).iterdir()) == [H.ERRORS_FILE]


def test_t7_git_failing_refuses(env, capsys, monkeypatch):
    from harness.gitstate import GitStateError

    def boom():
        raise GitStateError("git status exited 128")
    monkeypatch.setattr(H, "_git_state", boom)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: git"]


@pytest.mark.parametrize("text", ["# PREREG: Bottomless\n\nFrozen text, edited.\n",
                                  "# PREREG (draft): Bottomless\n\nFrozen text.\n"])
def test_t7_a_prereg_file_that_is_not_the_frozen_one_refuses(env, capsys, text):
    make_runs(env)
    Path(H.PREREG_PATH).write_text(text, encoding="utf-8", newline="\n")
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: prereg"]
    assert_fixed(out, err)


def test_t7_the_prereg_check_uses_git(env, capsys, monkeypatch):
    """With the real git check, a PREREG.md outside the repository's index refuses (gates.prereg)."""
    make_runs(env)
    monkeypatch.setattr(H, "PREREG_CHECK_GIT", True)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: prereg"]


def test_t7_the_frozen_files_must_match_the_freeze_record(env, capsys):
    make_runs(env)
    want = H.frozen_files()
    want["analysis/inference.py"] = "0" * 64
    Path(H.FREEZE_RECORD_FILE).write_text(json.dumps({"analysis": {"sha256": want}}), encoding="utf-8")
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: frozen-files"]


def test_t7_a_design_that_is_not_the_counts_refuses(env, capsys, monkeypatch):
    make_runs(env)
    monkeypatch.setattr(H, "DESIGN_COUNTS", {**H.DESIGN_COUNTS, "tpe": 999})
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: design"]


@pytest.mark.parametrize("lock,refused", [("live", True), ("garbage", True), ("dead", False)])
def test_t7_a_live_lock_refuses(env, capsys, lock, refused):
    make_runs(env)
    path = env.raw / H.CONTROLS_RUN / "run.lock"
    if lock == "live":
        assert records.take_lock(path, purpose="test")
    elif lock == "garbage":
        path.write_text("{not json", encoding="utf-8")
    else:
        path.write_text(json.dumps({"pid": 2 ** 30 + 7, "created": 1}), encoding="utf-8")
    try:
        rc, out, err = call(capsys, argv_real(env))
    finally:
        if lock == "live":
            records.release_lock(path)
    if refused:
        assert rc == 2 and out.splitlines() == ["refused: lock"]
    else:
        assert rc == 0
        meta = json.loads((outputs(env) / H.META_FILE).read_text(encoding="utf-8"))
        assert meta["locks"] == {H.LUNA_RUN: "free", H.CONTROLS_RUN: "stale (dead holder)"}


# T8: determinism ------------------------------------------------------------------------------------------------------
def test_t8_outputs_are_byte_identical_across_runs_and_shuffled_input(tmp_path, monkeypatch, capsys):
    a = setup_env(tmp_path / "a", monkeypatch)
    make_runs(a, others=True)
    assert call(capsys, argv_real(a, "first"))[0] == 0
    assert call(capsys, argv_real(a, "second"))[0] == 0
    b = setup_env(tmp_path / "b", monkeypatch)
    make_runs(b, others=True, partition_order=lambda ids: random.Random(5).sample(ids, len(ids)))
    code, out, err = call(capsys, argv_real(b, "shuffled"))
    assert code == 0
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.STATES_FILE):
        x = (tmp_path / "a" / "out" / "first" / name).read_bytes()
        assert x == (tmp_path / "a" / "out" / "second" / name).read_bytes() == \
            (tmp_path / "b" / "out" / "shuffled" / name).read_bytes(), name
    ma = json.loads((tmp_path / "a" / "out" / "first" / H.META_FILE).read_text(encoding="utf-8"))
    mb = json.loads((tmp_path / "b" / "out" / "shuffled" / H.META_FILE).read_text(encoding="utf-8"))
    assert ma["bootstrap"]["replicates_sha256"] == mb["bootstrap"]["replicates_sha256"]


# T9: the truncation reading -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [200, 2000])
def test_t9_a_truncated_loop_is_in_the_primary_reading_and_out_of_the_sensitivity_reading(env, capsys, n):
    target = f"main-{INST[1]}-d1-n{n}-F1-D1-K100-luna-flex"

    def mutate(side, spec, f):
        if spec.loop_id == target:
            return loop_files(spec, default_value(spec), H.FROZEN_PREREG, k_last=60)
        return f
    make_runs(env, mutate=mutate)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0
    sens = json.loads((outputs(env) / H.SENSITIVITY_FILE).read_text(encoding="utf-8"))
    assert sens["coincides_with_primary"] is False
    cell = sens["truncation_per_cell"]["luna"][str(n)]
    assert cell == {"loops": len(INST) * len(DRAWS), "truncated_loops": 1, "truncated_reads": 1, "left_out": 1}
    assert all(c["left_out"] == 0 for k, c in sens["truncation_per_cell"]["luna"].items() if k != str(n))
    luna, tpe = rows_direct(env)
    assert any(r["loop_id"] == target and r["truncated"] for r in luna)  # carried forward in the primary reading
    lo = [r for r in luna if r["loop_id"] != target]
    assert sens["tests"] == as_json(H.tests_block(direct_results(lo, tpe)))
    if n == 200:
        assert sens["tests"]["tpe_contrast"]["bootstrap"]["fields"]["only_b"] == 1  # an unpaired cell, reported
    assert sens["unpaired_cells_n200"] == {"luna_only": 0, "tpe_only": int(n == 200)}
    meta = json.loads((outputs(env) / H.META_FILE).read_text(encoding="utf-8"))
    assert meta["sides"]["luna"]["left_out"] == {"primary": [], "sensitivity": [
        {"run_id": H.LUNA_RUN, "loop_id": target, "why": "truncated"}]}
    states = json.loads((outputs(env) / H.STATES_FILE).read_text(encoding="utf-8"))["loops"]
    row = next(s for s in states if s["loop_id"] == target)
    assert (row["in_primary"], row["in_sensitivity"], row["truncated"], row["read_truncated"]) == \
        (True, False, True, True)


def test_t9_without_truncation_the_readings_coincide(env, capsys):
    make_runs(env)
    assert call(capsys, argv_real(env))[0] == 0
    p = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    s = json.loads((outputs(env) / H.SENSITIVITY_FILE).read_text(encoding="utf-8"))
    assert s["coincides_with_primary"] is True and s["tests"] == p["tests"]
    assert s["unpaired_cells_n200"] == {"luna_only": 0, "tpe_only": 0}
    assert all(c["truncated_loops"] == c["truncated_reads"] == c["left_out"] == 0
               for side in s["truncation_per_cell"].values() for c in side.values())


def _flag_only(spec):
    """loop.json marks the loop truncated, but it reached K = 100: its read at K is not truncated."""
    f = loop_files(spec, default_value(spec), H.FROZEN_PREREG)
    f["info"]["truncated"] = True
    return f


def _read_only(spec):
    """The loop stopped at k = 60 and ended "truncated", so its read at K is carried forward (truncated), but
    loop.json does not mark it truncated."""
    f = loop_files(spec, default_value(spec), H.FROZEN_PREREG, k_last=60)
    f["info"]["truncated"] = False
    return f


@pytest.mark.parametrize("make,same,left_out", [
    (None, True, 0),
    (lambda spec: loop_files(spec, default_value(spec), H.FROZEN_PREREG, k_last=60), True, 1),
    (_flag_only, False, 0),
    (_read_only, False, 1),
], ids=["no-truncation", "truncated-loop-and-read", "loop-flag-only", "read-only"])
def test_t9_the_two_truncation_readings_are_said_to_coincide_only_when_the_check_shows_it(env, capsys, make, same,
                                                                                           left_out):
    """Item 5: sensitivity.json says the reading without truncated reads is also the reading without truncated loops
    only when the loops loop.json marks truncated are exactly the loops with a truncated read at K = 100."""
    target = f"main-{INST[1]}-d1-n2000-F1-D1-K100-luna-flex"

    def mutate(side, spec, f):
        return make(spec) if make is not None and spec.loop_id == target else f
    make_runs(env, mutate=mutate)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0 and out.splitlines()[-1] == "done"
    assert_fixed(out, err)
    sens = json.loads((outputs(env) / H.SENSITIVITY_FILE).read_text(encoding="utf-8"))
    assert sens["truncated_loops_equal_truncated_reads"] is same
    assert sens["reading"] == H.SENS_READING[same]
    assert ("also the reading without truncated loops" in sens["reading"]) is same
    assert ("is not the reading without truncated loops" in sens["reading"]) is (not same)
    assert sens["truncation_per_cell"]["luna"]["2000"]["left_out"] == left_out
    assert sens["coincides_with_primary"] is (left_out == 0)


def test_t9_a_sensitivity_reading_the_frozen_functions_refuse_is_reported_not_stopped(tmp_path, monkeypatch, capsys):
    """Every C3-TPE loop truncated: the sensitivity reading has no shared cell, so the bootstrap's TPE contrast has
    no point and the mixed model's refuses its input (recorded, its text in errors.txt), and nothing stops."""
    e = setup_env(tmp_path, monkeypatch, instances=INST[:2])

    def mutate(side, spec, f):
        if side == "tpe":
            return loop_files(spec, default_value(spec), H.FROZEN_PREREG, k_last=50)
        return f
    make_runs(e, mutate=mutate)
    code, out, err = call(capsys, argv_real(e))
    assert code == 0
    s = json.loads((outputs(e) / H.SENSITIVITY_FILE).read_text(encoding="utf-8"))
    blk = s["tests"]["tpe_contrast"]
    assert blk["bootstrap"]["point"] is None and blk["bootstrap"]["fields"]["n_pairs"] == 0
    assert s["unpaired_cells_n200"] == {"luna_only": 2 * len(DRAWS), "tpe_only": 0}
    assert s["truncation_per_cell"]["tpe"]["200"]["left_out"] == 2 * len(DRAWS)
    assert blk["mixed"] == {"function": "analysis.mixed_model.tpe_contrast", "computed": False,
                            "refused": "ValueError"}
    assert "the frozen function refused its input" in (outputs(e) / H.ERRORS_FILE).read_text(encoding="utf-8")


# T10: undefined and failed --------------------------------------------------------------------------------------------
def test_t10_a_per_n_mean_at_or_below_zero_gives_no_slope(env, capsys):
    def value(spec):
        v = default_value(spec)
        if spec.proposer.kind == "llm" and spec.n_val == 20000:
            v["VK"] = v["V0"] - (v["T0"] - v["TK"]) + 1e-4  # O < 0
        return v
    make_runs(env, value=value)
    assert call(capsys, argv_real(env))[0] == 0
    b = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))["tests"]["h1_slope"]["bootstrap"]
    assert b["point"] is None
    assert b["undefined_share"] == pytest.approx(1.0) and b["fields"]["undefined_share"] == pytest.approx(1.0)
    assert b["fields"]["per_n"][2]["mean_O"] < 0


def test_t10_failed_mixed_fits_are_reported_with_their_reason(env, capsys, monkeypatch):
    real_fits(monkeypatch)
    make_runs(env)
    monkeypatch.setattr(mm, "apply_failure_rule", lambda thunk: (None, "forced failure for the test"))
    assert call(capsys, argv_real(env))[0] == 0
    body = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))["tests"]
    for t in H.TESTS:  # h1_mixed's shape (evidence) and _ruled's (contrast) alike
        m = body[t]["mixed"]
        assert (m["failed"], m["status"], m["why"]) == (True, "mixed fit failed", "forced failure for the test")
        assert "point" not in m and "diagnostics" not in m and m["fields"]["claim"]
        assert body[t]["bootstrap"]["computed"] is True


def test_t10_the_mixed_blocks_hold_the_fits_diagnostics(env, capsys, monkeypatch):
    real_fits(monkeypatch)
    make_runs(env)
    assert call(capsys, argv_real(env))[0] == 0
    body = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))["tests"]
    luna, tpe = rows_direct(env)
    direct = direct_results(luna, tpe)
    for t, ev in (("h1_slope", "evidence"), ("h2_share", "contrast"), ("tpe_contrast", "contrast")):
        m, d = body[t]["mixed"], direct[t]["mixed"]
        assert m["failed"] is d["failed"]
        if not d["failed"]:
            assert m["point"] == d[ev].point and m["se"] == d[ev].se and m["df"] == d["df"]
            assert m["diagnostics"] == as_json(d["fit"].summary())


# T11: nothing but fixed lines reaches the console ---------------------------------------------------------------------
# Every fixture carries the sentinel in its loop ids (instance ids), V and T (MARK_NUM added) and returned model
# strings, so every test's ``assert_fixed`` (each refusal of T7, each stop of T5 and T6, each success) checks it; the
# tests below add the card hash and the cases the others do not reach.
def sentinel_env(tmp_path, monkeypatch) -> Env:
    return setup_env(tmp_path, monkeypatch)


sentinel_value = default_value


def sentinel_mutate(side, spec, f):
    f["spec"]["card_hash"] = MARK
    return f


def test_t11_a_sentinel_never_reaches_the_console_on_success(tmp_path, monkeypatch, capsys):
    e = sentinel_env(tmp_path, monkeypatch)
    make_runs(e, value=sentinel_value, mutate=sentinel_mutate)
    code, out, err = call(capsys, argv_real(e))
    assert code == 0 and out.splitlines()[-1] == "done"
    assert_fixed(out, err)
    meta = (outputs(e) / H.META_FILE).read_text(encoding="utf-8")
    assert MODEL_RETURNED in meta and INST[0] in meta  # read and recorded in the gitignored meta.json, not printed
    rows = rows_direct(e)[0]
    assert all(r["V_0"] > MARK_NUM for r in rows)  # the planted values are the ones read


@pytest.mark.parametrize("break_it,expect", [
    (lambda e: Path(H.PREREG_PATH).write_text("changed", encoding="utf-8"), "refused: prereg"),
    (lambda e: (e.raw / H.LUNA_RUN / "run.lock").write_text("{", encoding="utf-8"), "refused: lock"),
    (lambda e: next((e.raw / H.LUNA_RUN / "loops").iterdir()).joinpath("loop.json").unlink(),
     "stop and ask: loop-states"),
    (lambda e: [p.joinpath("spec.json").write_text(p.joinpath("spec.json").read_text(encoding="utf-8").replace(
        '"machine_time_factor": 0.292', '"machine_time_factor": 0.303'), encoding="utf-8")
        for p in (e.raw / H.LUNA_RUN / "loops").iterdir()], "stop and ask: machine"),
])
def test_t11_a_sentinel_never_reaches_the_console_on_refusals_and_stops(tmp_path, monkeypatch, capsys, break_it,
                                                                        expect):
    e = sentinel_env(tmp_path, monkeypatch)
    make_runs(e, value=sentinel_value, mutate=sentinel_mutate)
    break_it(e)
    code, out, err = call(capsys, argv_real(e))
    assert code in (2, 3) and expect in out.splitlines()
    assert_fixed(out, err)


def test_t11_models_returned_stop_and_a_failed_errors_write(tmp_path, monkeypatch, capsys):
    e = sentinel_env(tmp_path, monkeypatch)
    n = []

    def mutate(side, spec, f):
        f = sentinel_mutate(side, spec, f)
        if side == "luna" and not n:
            n.append(1)
            f["recs"][1]["model_returned"] = f"{MARK}-other-model"
        return f
    make_runs(e, value=sentinel_value, mutate=mutate)
    monkeypatch.setattr(H, "ERRORS_FILE", "no-such-folder/errors.txt")
    code, out, err = call(capsys, argv_real(e))
    assert code == 3 and out.splitlines()[-2:] == ["stop and ask: models-returned", H.ERRORS_NOT_WRITTEN]
    assert_fixed(out, err)


@pytest.mark.parametrize("exc,expect,code", [(RuntimeError, "stop and ask: error", 3),
                                             (KeyboardInterrupt, "stop and ask: interrupted", 3),
                                             (SystemExit, "stop and ask: error", 3)])
def test_t11_any_exception_goes_to_errors_txt(tmp_path, monkeypatch, capsys, exc, expect, code):
    e = sentinel_env(tmp_path, monkeypatch)
    make_runs(e, value=sentinel_value, mutate=sentinel_mutate)

    def boom(*a, **k):
        raise exc(f"{MARK} {MARK_NUM}")
    monkeypatch.setattr(H, "six_calls", boom)
    rc, out, err = call(capsys, argv_real(e))
    assert rc == code and out.splitlines()[-1] == expect
    assert_fixed(out, err)
    text = (outputs(e) / H.ERRORS_FILE).read_text(encoding="utf-8")
    assert MARK in text and "Traceback" in text
    assert sorted(p.name for p in outputs(e).iterdir()) == [H.ERRORS_FILE]


def test_t11_an_exception_whose_errors_write_fails_prints_a_fixed_line(tmp_path, monkeypatch, capsys):
    e = sentinel_env(tmp_path, monkeypatch)
    make_runs(e, value=sentinel_value, mutate=sentinel_mutate)
    monkeypatch.setattr(H, "lines_of", lambda kept: (_ for _ in ()).throw(RuntimeError(f"{MARK} {MARK_NUM}")))
    monkeypatch.setattr(H, "ERRORS_FILE", "no-such-folder/errors.txt")
    rc, out, err = call(capsys, argv_real(e))
    assert rc == 3 and out.splitlines()[-2:] == ["stop and ask: error", H.ERRORS_NOT_WRITTEN]
    assert_fixed(out, err)


def test_t11_warnings_and_stray_output_go_to_errors_txt(tmp_path, monkeypatch, capsys):
    e = sentinel_env(tmp_path, monkeypatch)
    make_runs(e, value=sentinel_value, mutate=sentinel_mutate)
    real = H.lines_of

    def noisy(kept):
        warnings.warn(f"{MARK} warning {MARK_NUM}", RuntimeWarning)
        print(f"{MARK} on stdout")
        print(f"{MARK} on stderr", file=sys.stderr)
        return real(kept)
    monkeypatch.setattr(H, "lines_of", noisy)
    rc, out, err = call(capsys, argv_real(e))
    assert rc == 0
    assert_fixed(out, err)
    text = (outputs(e) / H.ERRORS_FILE).read_text(encoding="utf-8")
    assert f"{MARK} warning" in text and f"{MARK} on stdout" in text and f"{MARK} on stderr" in text


def test_t11_an_output_folder_that_cannot_be_made_prints_a_fixed_line(env, capsys, monkeypatch, tmp_path):
    make_runs(env)
    blocker = tmp_path / "a-file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(H, "OUT_ROOT", blocker / "out")
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: output-folder"]
    assert err == ""


def test_t11_the_command_line_as_a_process_keeps_stderr_empty():
    """``python -m analysis.h1h2`` in a fresh process: argparse's errors and the dry run's and ``states``' refusals
    print one fixed line and nothing on stderr (each refused before any folder is made or read)."""
    def run(*args):
        return subprocess.run([sys.executable, "-m", "analysis.h1h2", *args], cwd=REPO, capture_output=True,
                              text=True, timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})
    for args, line in ((("interim", "--bogus"), "refused: arguments"), (("nothing",), "refused: arguments"),
                       (("interim", "--synthetic", "--run-id", "dry-x", "--input-run", "m2-f1-grid"),
                        "refused: synthetic-arguments"),
                       (("interim", "--synthetic", "--run-id", "dry-x", "--bootstrap", "0"), "refused: bootstrap"),
                       (("interim", "--synthetic", "--run-id", "x"), "refused: run-id"),
                       (("interim", "--input-run", "m2-f1-grid", "--run-id", "x"), "refused: run-ids"),
                       (("states", "--bogus"), "refused: arguments"),
                       (("states", "--synthetic", "--run-id", "dry-x"), "refused: arguments"),
                       (("states", "--run-id", "dry-x"), "refused: run-id"),
                       (("states", "--input-run", "m2-f1-grid", "--run-id", "x"), "refused: run-ids")):
        p = run(*args)
        assert (p.returncode, p.stdout, p.stderr) == (2, line + "\n", ""), args
    for args in (("interim", "--help"), ("--help",), ()):  # no argparse text at all, help included
        p = run(*args)
        assert (p.returncode, p.stdout, p.stderr) == (2, "refused: arguments\n", ""), args


# The ``-m`` route's guards, in a fresh process: the module run as ``__main__`` exactly as ``python -m`` runs it
# (``runpy._run_module_as_main``), with an import hook that, when numpy is first imported (after the guards, before
# main), records the thread variables, writes a sentinel to stdout and stderr, warns, and in "raise" mode fails the
# import. Nothing is written under results/: the command line is refused before any folder is made.
EARLY = r"""
import json, os, runpy, sys, warnings
rec, mode = sys.argv[1], sys.argv[2]
sys.argv[:] = [sys.argv[0], *sys.argv[3:]]
NAMES = THREAD_ENV_NAMES


class Hook:
    done = False

    def find_spec(self, name, path=None, target=None):
        if name == "numpy" and not Hook.done:
            Hook.done = True
            with open(rec, "w", encoding="utf-8") as f:
                json.dump({v: os.environ.get(v) for v in NAMES}, f)
            print("sentinel-outcome on stdout at import")
            print("sentinel-outcome on stderr at import", file=sys.stderr)
            warnings.warn("sentinel-outcome warning at import")
            if mode == "raise":
                raise RuntimeError("sentinel-outcome: an import fails")
        return None


assert "numpy" not in sys.modules
sys.meta_path.insert(0, Hook())
runpy._run_module_as_main("analysis.h1h2")
"""


@pytest.mark.parametrize("mode,line", [("print", "refused: arguments"), ("raise", "refused: error")])
def test_item7_the_m_route_guards_in_a_fresh_process(tmp_path, mode, line):
    """The thread variables are 1 when numpy first loads (the parent's are 3); import-time text on stdout and stderr
    and an import-time warning reach neither stream; an import that fails prints one fixed line, exit 2, no
    traceback (the early excepthook)."""
    rec = tmp_path / "at-numpy-import.json"
    env = {k: v for k, v in os.environ.items() if k not in H.THREAD_ENV}
    env.update({v: "3" for v in H.THREAD_ENV}, BLL_MACHINE="n100")
    code = EARLY.replace("THREAD_ENV_NAMES", repr(H.THREAD_ENV))
    p = subprocess.run([sys.executable, "-c", code, str(rec), mode, "interim", "--bogus"], cwd=REPO,
                       capture_output=True, text=True, timeout=300, env=env)
    assert (p.returncode, p.stdout, p.stderr) == (2, line + "\n", ""), (p.stdout[-2000:], p.stderr[-2000:])
    assert json.loads(rec.read_text(encoding="utf-8")) == {v: "1" for v in H.THREAD_ENV}


def test_item7_text_written_before_main_goes_to_errors_txt(env, capsys, monkeypatch):
    """The ``-m`` route's early buffers, as main finds them: the console is the one saved before the redirect, and
    what was captured before main (stdout and stderr) is written to errors.txt."""
    make_runs(env)
    console = io.StringIO()
    monkeypatch.setattr(H, "_EARLY_CONSOLE", console, raising=False)
    monkeypatch.setattr(H, "_EARLY_STDOUT", io.StringIO(f"{MARK} on stdout at import\n"), raising=False)
    monkeypatch.setattr(H, "_EARLY_STDERR", io.StringIO(f"{MARK} on stderr at import\n"), raising=False)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 0 and out == "" and err == ""
    assert_fixed(console.getvalue(), "")
    assert console.getvalue().splitlines()[-1] == "done"
    text = (outputs(env) / H.ERRORS_FILE).read_text(encoding="utf-8")
    assert f"{MARK} on stdout at import" in text and f"{MARK} on stderr at import" in text


@pytest.mark.parametrize("exc", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("case", ["done", "refused", "stopped"])
def test_item7_a_failure_in_mains_own_clean_up_ends_in_a_fixed_line(env, capsys, monkeypatch, exc, case):
    """An exception or interruption while main collects the warnings (``warnings.formatwarning`` raising) after a
    done run, a refusal or a stop: one more fixed line (interrupted, or error by phase) and its exit code, no
    traceback, and errors.txt still written with what was collected."""
    make_runs(env, mutate=_one("luna", _spec_set(machine_time_factor=0.303)) if case == "stopped" else None)
    real_lines_of, real_git = H.lines_of, H._git_state

    def noisy_lines(kept):
        warnings.warn(f"{MARK} warning {MARK_NUM}", RuntimeWarning)
        print(f"{MARK} on stdout")
        return real_lines_of(kept)

    def noisy_git():
        warnings.warn(f"{MARK} warning {MARK_NUM}", RuntimeWarning)
        print(f"{MARK} on stdout")
        return git_clean(git_dirty_tracked=True) if case == "refused" else real_git()
    monkeypatch.setattr(H, "lines_of", noisy_lines)
    monkeypatch.setattr(H, "_git_state", noisy_git)

    def boom(*a, **k):
        raise exc(f"{MARK} {MARK_NUM}")
    monkeypatch.setattr(warnings, "formatwarning", boom)
    rc, out, err = call(capsys, argv_real(env))
    lines = out.splitlines()
    before = {"done": "done", "refused": "refused: dirty-tree", "stopped": "stop and ask: machine"}[case]
    if exc is KeyboardInterrupt:
        want = (3, "stop and ask: interrupted")
    else:
        want = (2, "refused: error") if case == "refused" else (3, "stop and ask: error")
    assert (rc, lines[-1]) == want and lines[-2] == before, out
    assert_fixed(out, err)
    text = (outputs(env) / H.ERRORS_FILE).read_text(encoding="utf-8")
    assert "in main's clean-up" in text and f"{MARK} on stdout" in text and exc.__name__ in text


# section 19's item 8: meta.json holds no absolute path of the checkout ----------------------------------------------
def _strings(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _strings(k, out)
            _strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _strings(v, out)
    return out


def test_meta_holds_no_absolute_path_of_the_checkout(env, capsys, monkeypatch):
    """G2's entry commits meta.json byte for byte, so its path fields go through _rel, as `configs` does: for the
    real run's roots, under the checkout, they are relative. The test's own roots sit in tmp, outside the checkout,
    so every absolute string meta.json holds must be one of the test's own tmp paths. meta.json is scrubbed as every
    committed file is (home -> ~), and on Windows tmp_path lives under home (tests/conftest.py)."""
    rel, seen = H._rel, []

    def spy(p):
        seen.append(Path(p))
        return rel(p)

    def want(p):
        return ls.committed(rel(p))

    monkeypatch.setattr(H, "_rel", spy)
    make_runs(env, others=True)
    code, _, _ = call(capsys, argv_real(env))
    assert code == 0
    meta = json.loads((outputs(env) / H.META_FILE).read_text(encoding="utf-8"))
    assert meta["raw_root"] == want(env.raw) and meta["committed_root"] == want(env.com)
    assert meta["raw_logs"] == [want(env.raw / r) for r in H.INPUT_RUNS]
    assert {env.raw, env.com, *(env.raw / r for r in H.INPUT_RUNS)} <= set(seen)
    absolute = [s for s in _strings(meta) if re.match(r"^([A-Za-z]:[\\/]|/|~)", s)]
    assert all(Path(s).expanduser().resolve().is_relative_to(env.tmp.resolve()) for s in absolute), absolute
    assert rel(H.ls.RAW_ROOT) == "results/raw/loops" and rel(H.ls.COMMITTED_ROOT) == "results/loops"


# T12: outputs ---------------------------------------------------------------------------------------------------------
def _keys(obj, out=None):
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, out)
    return out


def test_t12_output_fields_and_no_forbidden_key(env, capsys):
    make_runs(env, others=True)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0
    d = outputs(env)
    assert sorted(p.name for p in d.iterdir()) == sorted([H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.STATES_FILE,
                                                          H.META_FILE])
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.STATES_FILE, H.META_FILE):
        raw = (d / name).read_bytes()
        assert b"\r\n" not in raw and raw.endswith(b"}\n")
        obj = json.loads(raw)
        assert raw.decode("utf-8") == json.dumps(obj, indent=1, sort_keys=True) + "\n"
        assert not (_keys(obj) & FORBIDDEN_KEYS), (name, _keys(obj) & FORBIDDEN_KEYS)
    p = json.loads((d / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    assert (p["interim"], p["decides"], p["synthetic"], p["prereg_version"]) == (True, "no claim", False, env.sha)
    assert set(p["tests"]) == set(H.TESTS) and all(set(v) == {"bootstrap", "mixed"} for v in p["tests"].values())
    for t in H.TESTS:
        b = p["tests"][t]["bootstrap"]
        assert {"point", "ci95", "ci90", "B", "undefined", "undefined_share", "undefined_rule", "fields"} <= set(b)
        assert b["B"] == B_TEST
    meta = json.loads((d / H.META_FILE).read_text(encoding="utf-8"))
    need = {"experiment", "run_id", "script", "command", "script_sha256", "synthetic", "prereg_version",
            "prereg_sha256", "commit", "git_commit", "git_dirty", "git_untracked_code", "frozen_files_sha256",
            "freeze_record", "configs", "input_runs", "raw_root", "committed_root", "raw_logs", "locks",
            "loop_list_sha256", "design", "sides", "c2", "not_selected", "instances", "n_val", "draws", "arms",
            "models_requested", "models_returned", "reasoning_effort", "image_ids", "K", "read_K",
            "truncated_K_rule", "history_window", "accept_precision", "flags", "bootstrap", "mixed", "threads",
            "packages", "started_utc", "finished_utc", "exit_reason", "cpu_seconds", "tokens", "cost_usd",
            "outputs_sha256"}
    assert need <= set(meta)
    assert (meta["exit_reason"], meta["tokens"], meta["cost_usd"], meta["git_commit"], meta["commit"]) == \
        ("done", 0, 0.0, COMMIT, COMMIT)
    assert meta["script_sha256"] == hashlib.sha256((REPO / H.SCRIPT).read_bytes()).hexdigest()
    assert meta["frozen_files_sha256"] == H.frozen_files()
    assert meta["models_returned"] == {"luna": [MODEL_RETURNED], "tpe": []}
    assert meta["models_requested"] == {"luna": ["gpt-6-luna"], "tpe": [None]}
    assert meta["reasoning_effort"] == {"luna": ["medium"], "tpe": [None]}
    assert meta["bootstrap"]["B"] == B_TEST and meta["bootstrap"]["tests"] == H.BOOT
    assert set(meta["bootstrap"]["replicates_sha256"]["primary"]) == {
        "h1_slope.slope", "h2_share.contrast", "h2_share.ratio", "tpe_contrast.contrast", "tpe_contrast._W"}
    assert meta["outputs_sha256"] == {n: hashlib.sha256((d / n).read_bytes()).hexdigest()
                                      for n in (H.PRIMARY_FILE, H.SENSITIVITY_FILE)}
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE):
        assert f"{name} sha256: {meta['outputs_sha256'][name]}" in out.splitlines()
    states_sha = hashlib.sha256((d / H.STATES_FILE).read_bytes()).hexdigest()
    assert states_sha not in out and all(states_sha not in (d / n).read_text(encoding="utf-8")
                                         for n in (H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.META_FILE))
    assert meta["flags"]["science_hashes"]["mixed_science_hash"] == []
    # item 2: the flags read the selected loops' own specs only (the fixture's sessions name c2, c3-random and c5 too)
    assert meta["flags"]["science_hashes"]["science_hashes"] == {"c3-tpe": ["sci-c3-tpe"], "llm": ["sci-llm"]}
    assert meta["not_selected"] == H.NOT_SELECTED
    assert meta["flags"]["machine_mix"]["machines"] == ["h285"]
    s = json.loads((d / H.STATES_FILE).read_text(encoding="utf-8"))["loops"]
    assert len(s) == sum(H.DESIGN_COUNTS.values())
    assert all(x["sandbox_check"] == {"status": "complete", "agree": True} for x in s if x["side"] == "tpe")


def test_t12_every_frozen_result_key_is_shown_or_withheld(env):
    """The fields shown (``BOOT_FIELDS``, ``MIXED_FIELDS``) and withheld cover every key the frozen functions
    return, so nothing is dropped silently, and an unknown key refuses."""
    make_runs(env)
    luna, tpe = rows_direct(env)
    d = direct_results(luna, tpe)
    for t in H.TESTS:
        ev, shown, withheld = H.BOOT_FIELDS[t]
        assert set(d[t]["bootstrap"]) == {ev, *shown, *withheld}
        mev, mshown = H.MIXED_FIELDS[t]
        assert set(d[t]["mixed"]) == {mev, *mshown, "fit", "failed", "why"}
    with pytest.raises(ValueError):
        H.boot_block("h1_slope", {**d["h1_slope"]["bootstrap"], "new": 1})


# T13: the frozen files and names --------------------------------------------------------------------------------------
def test_t13_the_frozen_files_are_byte_identical():
    prereg = (REPO / "PREREG.md").read_text(encoding="utf-8")
    for path, sha in PREREG_FROZEN_SHA.items():
        assert sha in prereg
        assert hashlib.sha256((REPO / path).read_bytes()).hexdigest() == sha, path
    assert H.frozen_files() == PREREG_FROZEN_SHA


SNAPSHOT = r"""
import hashlib, importlib, inspect, json
mods = ["analysis.inference", "analysis.mixed_model", "analysis.loop_summary", "analysis.loop_replay",
        "analysis.post_freeze", "controls.sandbox_check", "harness.config", "harness.records"]
def snap():
    out = {}
    for name in mods:
        m = importlib.import_module(name)
        for k, v in sorted(vars(m).items()):
            if k.startswith("__") or inspect.ismodule(v):
                continue
            if callable(v):
                code = getattr(v, "__code__", None)
                out[f"{name}.{k}"] = ["callable", id(v), None if code is None else
                                      hashlib.sha256(code.co_code).hexdigest()]
            else:
                try:
                    out[f"{name}.{k}"] = ["value", repr(v)]
                except Exception:
                    out[f"{name}.{k}"] = ["unrepr", type(v).__name__]
    return out
before = snap()
import analysis.h1h2
after = snap()
print(json.dumps(sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))))
"""


def test_t13_importing_the_runner_changes_no_frozen_name():
    p = subprocess.run([sys.executable, "-c", SNAPSHOT], cwd=REPO, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == []


@pytest.mark.slow
def test_t13_the_frozen_modules_own_tests_pass_with_the_runner_loaded_first():
    """The frozen analysis modules' own test files, in a fresh process that imports ``analysis.h1h2`` first (slow:
    run with ``-m slow``)."""
    code = ("import analysis.h1h2, sys, pytest; sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', "
            "'tests/test_inference.py', 'tests/test_mixed_model.py', 'tests/test_loop_summary.py', "
            "'tests/test_loop_replay.py', 'tests/test_post_freeze.py']))")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=3600,
                       env={**os.environ, "BLL_MACHINE": "n100"})
    assert p.returncode == 0, p.stdout[-3000:]


# T14: the dry run -----------------------------------------------------------------------------------------------------
def test_t14_the_dry_run_end_to_end_reads_only_its_own_loops(env, capsys, monkeypatch):
    read = []
    real_load, real_read = ls.load_run, H._read_json

    def load(run_id, raw_root, committed_root):
        read.extend([Path(raw_root), Path(committed_root)])
        return real_load(run_id, raw_root, committed_root)

    def rj(path):
        read.append(Path(path))
        return real_read(path)
    monkeypatch.setattr(ls, "load_run", load)
    monkeypatch.setattr(H, "_read_json", rj)
    monkeypatch.setattr(ls, "RAW_ROOT", env.tmp / "decoy-raw")  # the real run's defaults: never read
    monkeypatch.setattr(ls, "COMMITTED_ROOT", env.tmp / "decoy-committed")
    code, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-1"])
    assert code == 0, out
    lines = out.splitlines()
    assert len(lines) == 8 and lines[-1] == "done" and all(x.endswith(": true") for x in lines[:4])
    assert_fixed(out, err)
    base = (Path(H.SYNTHETIC_ROOT) / "dry-1").resolve()
    assert read and all(base in p.resolve().parents for p in read)
    d = outputs(env, "dry-1")
    p = json.loads((d / H.PRIMARY_FILE).read_text(encoding="utf-8"))
    assert (p["synthetic"], p["prereg_version"], p["interim"]) == (True, None, True)
    meta = json.loads((d / H.META_FILE).read_text(encoding="utf-8"))
    assert (meta["synthetic"], meta["git_checked"], meta["prereg_version"], meta["commit"], meta["freeze_record"]) \
        == (True, False, None, None, None)
    assert meta["bootstrap"]["B"] == B_TEST  # the dry run's default B is the real run's
    assert not (env.tmp / "decoy-raw").exists()


def test_t14_the_dry_run_is_deterministic(env, capsys):
    assert call(capsys, ["interim", "--synthetic", "--run-id", "dry-a", "--bootstrap", "16"])[0] == 0
    assert call(capsys, ["interim", "--synthetic", "--run-id", "dry-b", "--bootstrap", "16"])[0] == 0
    for name in (H.PRIMARY_FILE, H.SENSITIVITY_FILE, H.STATES_FILE):
        assert (outputs(env, "dry-a") / name).read_bytes() == (outputs(env, "dry-b") / name).read_bytes()


@pytest.mark.parametrize("extra", [["--input-run", "m2-f1-grid"], ["--input-run", "m2-controls"],
                                   ["--raw-root", "x"], ["--committed-root", "x"],
                                   ["--prereg-version", H.FROZEN_PREREG],
                                   ["--commit", "c" * 40],
                                   # given at all is refused, an empty value included (presence, not truthiness)
                                   ["--commit", ""], ["--prereg-version", ""], ["--raw-root", ""],
                                   ["--committed-root", ""], ["--input-run", ""]])
def test_t14_the_dry_run_refuses_every_record_argument(env, capsys, extra):
    rc, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-x", *extra])
    assert rc == 2 and out.splitlines() == ["refused: synthetic-arguments"] and err == ""
    assert not (env.tmp / "out").exists() and not (env.tmp / "syn").exists()


def test_t14_the_dry_run_refuses_an_existing_folder_and_b_below_one(env, capsys):
    (env.tmp / "syn" / "dry-y").mkdir(parents=True)
    rc, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-y"])
    assert rc == 2 and out.splitlines() == ["refused: output-exists"]
    rc, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-z", "--bootstrap", "0"])
    assert rc == 2 and out.splitlines() == ["refused: bootstrap"]
    assert not (env.tmp / "out").exists()


def test_t14_the_dry_run_stops_on_a_loop_it_did_not_generate(env, capsys, monkeypatch):
    real = H.synthetic_runs

    def plant(base, **kw):
        raw, com = real(base, **kw)
        p = next((raw / H.LUNA_RUN / "loops").iterdir()) / "spec.json"
        spec = json.loads(p.read_text(encoding="utf-8"))
        spec["key_fingerprint"] = "a-real-key"
        p.write_text(json.dumps(spec), encoding="utf-8")
        return raw, com
    monkeypatch.setattr(H, "synthetic_runs", plant)
    rc, out, err = call(capsys, ["interim", "--synthetic", "--run-id", "dry-g", "--bootstrap", "8"])
    assert rc == 3 and out.splitlines()[-1] == "stop and ask: synthetic-guard"


def assert_harness_shaped(spec: config.LoopSpec, recs: list[dict], info: dict) -> None:
    """A generated loop in the shape ``harness/loop.py`` writes (section 15 item 4): one record per attempt, a = 0,
    1, 2, ...; t counting the valid proposals; each record's k ``rules.counting_index``'s; the loop stopping exactly
    where ``rules.stop_reason`` first says so; ``dT_full`` on exactly the valid proposals of a prefix-scored loop that
    are near δ or that the rule would accept (``loop.Loop._score``), and nowhere in a fully scored one; a full-set
    label (T_rows the full set's) where ``rules.label_on_full_set`` says so; loop.json's fields the records' own."""
    prefix = spec.full_scoring != "all"
    t = 0
    for i, r in enumerate(recs):
        records.check_record(r)
        assert r["a"] == i
        if i == 0:
            assert (r["k"], r["t"], r["accepted"], r["T_rows"], r.get("dT_full")) == (0, 0, True, H.SYNTHETIC_ROWS,
                                                                                     None)
            continue
        assert rules.stop_reason(recs[i - 1]["k"], i - 1, spec.K, spec.max_attempts) is None  # it went on
        if r["status"] == "valid":
            t += 1
            assert r["t"] == t
            assert (r.get("dT_full") is not None) == (prefix and bool(r["near_delta"] or r["would_accept"]))
            full = rules.label_on_full_set(bool(r["near_delta"]), bool(r["would_accept"]), spec.full_scoring)
            assert r["T_rows"] == (H.SYNTHETIC_ROWS if full or not prefix else H.SYNTHETIC_PREFIX_ROWS)
        else:
            assert r["t"] is None and r.get("dT_full") is None
        assert r["k"] == rules.counting_index(i, t, spec.failures_count_toward_K)
    reason = rules.stop_reason(recs[-1]["k"], recs[-1]["a"], spec.K, spec.max_attempts)
    assert reason == info["exit_reason"] and info["truncated"] is (reason == "truncated") and info["done"] is True
    assert (info["K_reached"], info["final_incumbent"], info["attempts"], info["valid"]) == \
        (recs[-1]["k"], recs[-1]["incumbent_after"], recs[-1]["a"], t)


def test_t14_the_generated_loops_are_shaped_as_the_harness_writes_them():
    """Section 15 item 4: one generated loop of each (proposer, n) of the committed configs is harness-shaped, passes
    the record check and reads at K = 100 by carry-forward to its final incumbent; so is a loop of each under the other
    counting rule (failures counting toward K) and under full scoring (no ``dT_full``)."""
    make = H.dense_loop_factory()
    for run in H.INPUT_RUNS:
        seen = set()
        for spec in config.load_config(H.CONFIGS[run]).loops:
            if (spec.proposer.label, spec.n_val) in seen:
                continue
            seen.add((spec.proposer.label, spec.n_val))
            for s in (H._pin(spec), H._pin(dataclasses.replace(spec, failures_count_toward_K=True)),
                      H._pin(dataclasses.replace(spec, full_scoring="all"))):
                recs, info, check = make(s, H.SYNTHETIC_SEED)
                assert_harness_shaped(s, recs, info)
                assert (check is not None) == (s.proposer.kind in config.CONTROL_KINDS)
                got = rules.read_at_K(recs, 100, "carry_forward", exit_reason=info["exit_reason"])
                assert got["incumbent"] == info["final_incumbent"]
                if s.full_scoring == "all":
                    assert all(r.get("dT_full") is None for r in recs)
                if s.failures_count_toward_K:
                    assert all(r["k"] == r["a"] for r in recs)


def test_t14_the_dry_runs_loops_are_dense_deterministic_and_truncated_at_its_share(tmp_path):
    """The dry run's own loops (``synthetic_runs`` on the committed configs, no options): every designed loop
    harness-shaped and marked, a sample regenerated byte for byte from the same seed, prefix-scored proposals with
    ``dT_full`` and the headroom rule's blocked proposals among them, and the truncated share near
    ``SYNTHETIC_TRUNCATED``."""
    raw, _ = H.synthetic_runs(tmp_path / "a")
    dz = H.design()
    by_id = {s.loop_id: s for run in H.INPUT_RUNS for s in config.load_config(H.CONFIGS[run]).loops}
    make = H.dense_loop_factory()
    truncated, n, kinds = 0, 0, Counter()
    for side in H.SIDES:
        for i, lid in enumerate(dz.loops[side]):
            d = raw / H.SIDE_RUN[side] / "loops" / lid
            spec = config.LoopSpec.from_json(json.loads((d / "spec.json").read_text(encoding="utf-8")))
            assert spec.key_fingerprint == H.SYNTHETIC_FINGERPRINT and spec == H._pin(by_id[lid])
            text = (d / "proposals.jsonl").read_text(encoding="utf-8")
            recs = [json.loads(x) for x in text.splitlines()]
            info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
            assert_harness_shaped(spec, recs, info)
            if i % 10 == 0:  # the same seed gives the same records
                again, info2, _ = make(H._pin(by_id[lid]), H.SYNTHETIC_SEED)
                assert text == "".join(records.dumps(x, separators=(",", ":")) + "\n" for x in again)
                assert info2 == info
            truncated += info["truncated"]
            n += 1
            kinds.update(f"{side}:{'dT_full' if r.get('dT_full') is not None else 'none'}" for r in recs[1:])
            kinds.update(f"{side}:blocked" for r in recs if r.get("accept_blocked"))
    assert n == 600 and abs(truncated / n - H.SYNTHETIC_TRUNCATED) < 0.02 and truncated > 0
    assert kinds["luna:dT_full"] and kinds["tpe:dT_full"] and kinds["luna:blocked"] and not kinds["tpe:blocked"]


# one thread -----------------------------------------------------------------------------------------------------------
THREADS = r"""
import json, os, sys
from pathlib import Path
from threadpoolctl import threadpool_info
import analysis.h1h2 as H
args = json.loads(sys.argv[1])
H.CONFIGS = {k: Path(v) for k, v in args["configs"].items()}
H.DESIGN_COUNTS = args["counts"]
H.OUT_ROOT, H.SYNTHETIC_ROOT = Path(args["out"]), Path(args["syn"])
before = [p.get("num_threads") for p in threadpool_info()]
code = H.main(["interim", "--synthetic", "--run-id", "dry-threads", "--bootstrap", "8"])
print(json.dumps({"code": code, "before": before}))
"""


def test_one_thread_takes_effect_in_a_fresh_process(tmp_path):
    configs = small_configs(tmp_path, instances=INST[:2], draws=(0,))
    args = {"configs": {k: str(v) for k, v in configs.items()}, "counts": {"luna": 6, "tpe": 2, "c2": 2},
            "out": str(tmp_path / "out"), "syn": str(tmp_path / "syn")}
    env = {k: v for k, v in os.environ.items() if k not in H.THREAD_ENV}
    p = subprocess.run([sys.executable, "-c", THREADS, json.dumps(args)], cwd=REPO, capture_output=True, text=True,
                       timeout=600, env={**env, "BLL_MACHINE": "n100"})
    assert p.returncode == 0 and p.stderr == "", p.stderr[-2000:]
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert res["code"] == 0
    meta = json.loads((tmp_path / "out" / "dry-threads" / H.META_FILE).read_text(encoding="utf-8"))
    pools = meta["threads"]["threadpoolctl"]
    assert pools and all(x["num_threads"] == 1 for x in pools)
    if (os.cpu_count() or 1) > 1:
        assert max(res["before"]) > 1  # without the limit the pools use more than one thread here


# section 15 item 1: states, the first step in the foreground ----------------------------------------------------------
def _drop(a: list[str], flag: str) -> list[str]:
    i = a.index(flag)
    return a[:i] + a[i + 2:]


def _with_runs(a: list[str], *runs: str) -> list[str]:
    b = [x for x in a if x not in ("--input-run", H.LUNA_RUN, H.CONTROLS_RUN)]
    return b + [y for r in runs for y in ("--input-run", r)]


def _swap(old, new):
    """One argument value replaced; ``old`` and ``new`` take the env."""
    return lambda e, a: [new(e) if x == old(e) else x for x in a]


def _plant_outputs_exist(e: Env, mp) -> None:
    for root in (e.tmp / "out", e.tmp / "states"):  # each command's own folder
        (root / "t-run").mkdir(parents=True)


def _plant_unmakeable_roots(e: Env, mp) -> None:
    blocker = e.tmp / "a-file"
    blocker.write_text("x", encoding="utf-8")
    mp.setattr(H, "OUT_ROOT", blocker / "out")
    mp.setattr(H, "STATES_ROOT", blocker / "states")


def _plant_git(**over):
    return lambda e, mp: mp.setattr(H, "_git_state", lambda: git_clean(**over))


def _plant_git_fails(e: Env, mp) -> None:
    from harness.gitstate import GitStateError

    def boom():
        raise GitStateError("git status exited 128")
    mp.setattr(H, "_git_state", boom)


def _plant_prereg(text: str):
    return lambda e, mp: Path(H.PREREG_PATH).write_text(text, encoding="utf-8", newline="\n")


def _plant_record(path: str = "analysis/inference.py"):
    """The freeze record differs from the files (and the constants) in one value."""
    def plant(e: Env, mp) -> None:
        want = {**H.frozen_files(), path: "0" * 64}
        Path(H.FREEZE_RECORD_FILE).write_text(json.dumps({"analysis": {"sha256": want}}), encoding="utf-8")
    return plant


def frozen_copies(e: Env, mp, *, change: str | None = None, record: bool = True) -> dict:
    """The four frozen files (and this module, for meta.json) copied under tmp, ``H.REPO`` pointed there, the file
    ``change`` given one more byte, and the freeze record rewritten to match the copies: only PREREG's sha256
    constants can then tell a changed file. With ``record`` false the freeze record is left as ``setup_env`` wrote it
    (the checkout's own files' sha256, which equal the constants): the record and the constants then agree, and only
    the files themselves can tell."""
    root = e.tmp / "repo-copy"
    for f in (*H.FROZEN_FILES, H.SCRIPT):
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((REPO / f).read_bytes() + (b"\n" if f == change else b""))
    mp.setattr(H, "REPO", root)
    have = H.frozen_files()
    if record:
        Path(H.FREEZE_RECORD_FILE).write_text(json.dumps({"analysis": {"sha256": have}}), encoding="utf-8")
    return have


def _plant_lock_live(e: Env, mp):
    path = e.raw / H.CONTROLS_RUN / "run.lock"
    assert records.take_lock(path, purpose="test")
    return lambda: records.release_lock(path)


def _plant_raises(obj, name: str):
    def plant(e: Env, mp) -> None:
        def boom(*a, **k):
            raise RuntimeError(f"{MARK} {MARK_NUM}")
        mp.setattr(obj, name, boom)
    return plant


# interim's faults before a loop record is read, each planted in turn, with the line it must give; then item D's
PRE_RECORD_FAULTS = {
    "run-id-path": dict(argv=_swap(lambda e: "t-run", lambda e: "../x"), want="refused: run-id"),
    "run-id-dry": dict(argv=_swap(lambda e: "t-run", lambda e: "dry-t-run"), want="refused: run-id"),
    "run-id-newline": dict(argv=_swap(lambda e: "t-run", lambda e: "t-run\n"), want="refused: run-id"),
    "run-ids-one": dict(argv=lambda e, a: _with_runs(a, H.LUNA_RUN), want="refused: run-ids"),
    "run-ids-none": dict(argv=lambda e, a: _with_runs(a), want="refused: run-ids"),
    "run-ids-twice": dict(argv=lambda e, a: _with_runs(a, H.LUNA_RUN, H.LUNA_RUN), want="refused: run-ids"),
    "run-ids-other": dict(argv=lambda e, a: _with_runs(a, H.LUNA_RUN, H.CONTROLS_RUN, "m2-k300"),
                          want="refused: run-ids"),
    "prereg-prefix": dict(argv=_swap(lambda e: e.sha, lambda e: e.sha[:12]), want="refused: prereg"),
    "prereg-other": dict(argv=_swap(lambda e: e.sha, lambda e: "0" * 64), want="refused: prereg"),
    "prereg-missing": dict(argv=lambda e, a: _drop(a, "--prereg-version"), want="refused: prereg"),
    "commit-missing": dict(argv=lambda e, a: _drop(a, "--commit"), want="refused: commit"),
    "commit-short": dict(argv=_swap(lambda e: COMMIT, lambda e: "abc123"), want="refused: commit"),
    "commit-upper": dict(argv=_swap(lambda e: COMMIT, lambda e: COMMIT.upper()), want="refused: commit"),
    "run-id-missing": dict(argv=lambda e, a: _drop(a, "--run-id"), want="refused: arguments"),
    "bogus-flag": dict(argv=lambda e, a: [*a, "--bogus"], want="refused: arguments"),
    "help": dict(argv=lambda e, a: [*a, "--help"], want="refused: arguments"),
    "output-exists": dict(plant=_plant_outputs_exist, want="refused: output-exists"),
    "output-folder": dict(plant=_plant_unmakeable_roots, want="refused: output-folder"),
    "prereg-edited": dict(plant=_plant_prereg("# PREREG: Bottomless\n\nFrozen text, edited.\n"),
                          want="refused: prereg"),
    "prereg-draft": dict(plant=_plant_prereg("# PREREG (draft): Bottomless\n\nFrozen text.\n"), want="refused: prereg"),
    "prereg-not-in-git": dict(plant=lambda e, mp: mp.setattr(H, "PREREG_CHECK_GIT", True), want="refused: prereg"),
    "head": dict(plant=_plant_git(git_commit="d" * 40), want="refused: commit"),
    "dirty-tree": dict(plant=_plant_git(git_dirty_tracked=True), want="refused: dirty-tree"),
    "untracked-code": dict(plant=_plant_git(git_untracked_code=True), want="refused: untracked-code"),
    "all-three": dict(plant=_plant_git(git_commit="d" * 40, git_dirty_tracked=True, git_untracked_code=True),
                      want="refused: untracked-code"),
    "git-fails": dict(plant=_plant_git_fails, want="refused: git"),
    "frozen-record": dict(plant=_plant_record(), want="refused: frozen-files"),
    "frozen-file": dict(plant=lambda e, mp: frozen_copies(e, mp, change="analysis/inference.py"),
                        want="refused: frozen-files"),
    "frozen-file-record-kept": dict(plant=lambda e, mp: frozen_copies(e, mp, change="analysis/loop_replay.py",
                                                                      record=False),
                                    want="refused: frozen-files"),
    "design-counts": dict(plant=lambda e, mp: mp.setattr(H, "DESIGN_COUNTS", {**H.DESIGN_COUNTS, "tpe": 999}),
                          want="refused: design"),
    "design-config": dict(plant=lambda e, mp: e.configs[H.CONTROLS_RUN].write_text("{not json", encoding="utf-8"),
                          want="refused: design"),
    "lock-live": dict(plant=_plant_lock_live, want="refused: lock"),
    "lock-garbage": dict(plant=lambda e, mp: (e.raw / H.LUNA_RUN / "run.lock").write_text("{", encoding="utf-8"),
                         want="refused: lock"),
    "error-in-the-checks": dict(plant=_plant_raises(H, "design"), want="refused: error"),
}
ITEM_D_FAULTS = {
    "luna-not-done": dict(mutate=_one("luna", _not_done), want="stop and ask: loop-states"),
    "luna-not-started": dict(mutate=_one("luna", lambda f: None), want="stop and ask: loop-states"),
    "tpe-check-pending": dict(mutate=_one("tpe", _check(status="pending")), want="stop and ask: loop-states"),
    "tpe-check-disagrees": dict(mutate=_one("tpe", _check(agree=False)), want="stop and ask: loop-states"),
    "c2-not-done": dict(mutate=_one("c2", _not_done), want="stop and ask: loop-states"),
    "error-in-item-d": dict(plant=_plant_raises(H, "check_state"), want="stop and ask: error"),
}


@pytest.mark.parametrize("name", [*PRE_RECORD_FAULTS, *ITEM_D_FAULTS])
def test_states_gives_interims_code_and_exit_code_for_each_fault_before_the_records(env, capsys, monkeypatch, name):
    """Section 15 item 1: each of interim's faults before a loop record is read, planted in turn (the command line,
    the output folder, the PREREG, the commit and tree, the frozen files, the design, the locks, an error in the
    checks), and each of item D's: ``states`` prints exactly interim's lines and exits with its code."""
    f = {**PRE_RECORD_FAULTS, **ITEM_D_FAULTS}[name]
    make_runs(env, mutate=f.get("mutate"))
    cleanup = f["plant"](env, monkeypatch) if "plant" in f else None
    change = f.get("argv") or (lambda e, a: a)
    try:
        ci, oi, ei = call(capsys, change(env, argv_real(env)))
        cs, os_, es = call(capsys, change(env, argv_states(env)))
    finally:
        if callable(cleanup):  # the live lock's release (a plant's other return values are not cleanups)
            cleanup()
    assert (cs, os_.splitlines()) == (ci, oi.splitlines())
    assert ci == (3 if f["want"].startswith("stop and ask") else 2) and f["want"] in oi.splitlines(), oi
    assert_fixed(oi, ei)
    assert_fixed(os_, es)
    assert not (outputs(env) / H.META_FILE).exists() and not (env.tmp / "states" / "t-run" / H.META_FILE).exists()


# two faults at once, one pair for each two checks that follow each other: the first check's line wins in both
FAULT_PAIRS = [("output-exists", "prereg-edited", "refused: output-exists"),
               ("prereg-edited", "dirty-tree", "refused: prereg"),
               ("head", "frozen-record", "refused: commit"),
               ("frozen-record", "design-counts", "refused: frozen-files"),
               ("design-counts", "lock-garbage", "refused: design"),
               ("lock-garbage", "luna-not-done", "refused: lock")]


@pytest.mark.parametrize("first,second,want", FAULT_PAIRS, ids=[f"{a}+{b}" for a, b, _ in FAULT_PAIRS])
def test_states_makes_interims_checks_in_interims_order(env, capsys, monkeypatch, first, second, want):
    """Two faults planted together: ``states`` and the interim both give the first check's line, so ``states``
    makes the checks in the same order."""
    faults = {**PRE_RECORD_FAULTS, **ITEM_D_FAULTS}
    f, g = faults[first], faults[second]
    make_runs(env, mutate=f.get("mutate") or g.get("mutate"))
    for x in (f, g):
        if "plant" in x:
            x["plant"](env, monkeypatch)
    ci, oi, ei = call(capsys, argv_real(env))
    cs, os_, es = call(capsys, argv_states(env))
    assert (cs, os_.splitlines()) == (ci, oi.splitlines()) and ci == 2 and oi.splitlines() == [want]


def test_the_loop_list_sha256_is_pinned():
    """Section 15 item 5: with item D's four lines true (every done flag true), the loop list's sha256 rebuilt from
    the two committed configs is ``LOOP_LIST_SHA256``, the value the pre-run entry states."""
    dz = H.design()
    states = [{"run_id": H.SIDE_RUN[s], "loop_id": lid, "done": True} for s in H.SIDES for lid in dz.loops[s]]
    assert H.loop_list_sha256(states) == LOOP_LIST_SHA256


def test_states_all_true_prints_interims_item_d_lines_and_loop_list_sha256(env, capsys):
    """On one fixture, an all-true ``states`` and the interim print the same four item D lines and the same loop
    list sha256 line; ``states`` then prints "done" (exit 0), the interim its two results lines and "done"."""
    make_runs(env, others=True)
    cs, os_, es = call(capsys, argv_states(env))
    ci, oi, ei = call(capsys, argv_real(env))
    s_lines, i_lines = os_.splitlines(), oi.splitlines()
    assert (cs, ci) == (0, 0)
    assert all(x.endswith(": true") for x in s_lines[:4]) and s_lines[4].startswith("loop list sha256: ")
    assert s_lines == [*i_lines[:5], "done"]
    assert len(i_lines) == 8 and i_lines[-1] == "done"
    assert_fixed(os_, es)


@pytest.mark.parametrize("change", [None, _not_done], ids=["success", "false-line"])
def test_states_reads_only_item_ds_files_and_computes_nothing(env, monkeypatch, change):
    """Section 15 item 1: over the whole of ``states`` (not only until its first line), the files opened are item D's
    allow-list (``assert_item_d_allow_list``, the blinding test's) and, for appending, its own errors.txt; nothing is
    listed; ``load_run``, ``loop_row``, ``inference.reads``, the structure check, the lines and the six calls are
    never called."""
    make_runs(env, others=True, mutate=None if change is None else _one("c2", change))

    def forbidden(*a, **k):
        raise AssertionError("states computes nothing beyond item D")
    for obj, name in ((ls, "load_run"), (ls, "loop_row"), (inf, "reads"), (H, "check_structure"), (H, "lines_of"),
                      (H, "six_calls"), (H, "synthetic_runs")):
        monkeypatch.setattr(obj, name, forbidden)
    console = io.StringIO()
    events, live = watch_files(monkeypatch, console, until_first_line=False)
    try:
        code = H.main(argv_states(env))
    finally:
        live[0] = False
    lines = console.getvalue().splitlines()
    if change is None:
        assert code == 0 and lines[-1] == "done" and lines[-2].startswith("loop list sha256: ") and len(lines) == 6
    else:
        assert code == 3 and lines[-1] == "stop and ask: loop-states" and len(lines) == 5
    assert_item_d_allow_list(env, events, appended=frozenset({H.STATES_ROOT / "t-run" / H.ERRORS_FILE}))


def _tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None) for p in root.rglob("*")}


@pytest.mark.parametrize("case", ["success", "false-line", "refused", "error-in-item-d"])
def test_states_writes_only_its_errors_txt(env, capsys, monkeypatch, case):
    """``states`` makes its own folder under ``STATES_ROOT`` and writes nothing but an ``errors.txt`` there (on a
    refusal, a stop or an error; none on success): no states.json, meta.json or results file, nothing under the run's
    roots, nothing else changed."""
    make_runs(env, others=True, mutate=_one("c2", _not_done) if case == "false-line" else None)
    if case == "refused":
        monkeypatch.setattr(H, "_git_state", lambda: git_clean(git_dirty_tracked=True))
    if case == "error-in-item-d":
        _plant_raises(H, "check_state")(env, monkeypatch)
    before = _tree(env.tmp)
    code, out, err = call(capsys, argv_states(env))
    after = _tree(env.tmp)
    assert code == {"success": 0, "false-line": 3, "refused": 2, "error-in-item-d": 3}[case]
    assert {k: v for k, v in after.items() if k in before} == before  # nothing changed or removed
    errors = f"states/t-run/{H.ERRORS_FILE}"
    assert set(after) - set(before) == {"states", "states/t-run", *([errors] if case != "success" else [])}
    assert_fixed(out, err)


@pytest.mark.parametrize("extra", [["--committed-root", "x"], ["--committed-root", ""], ["--bootstrap", "20000"],
                                   ["--synthetic"]])
def test_states_refuses_committed_root_bootstrap_and_synthetic_as_arguments(env, capsys, extra):
    make_runs(env)
    rc, out, err = call(capsys, argv_states(env) + extra)
    assert (rc, out.splitlines(), err) == (2, ["refused: arguments"], "")
    rc, out, err = call(capsys, ["states", "--synthetic", "--run-id", "dry-x"])
    assert (rc, out.splitlines(), err) == (2, ["refused: arguments"], "")
    assert not (env.tmp / "states").exists() and not (env.tmp / "out").exists()


def test_states_takes_raw_root_as_interim_takes_it(env, capsys, monkeypatch):
    """Without ``--raw-root`` both read ``loop_summary.RAW_ROOT``, so states and the run read the same records."""
    make_runs(env)
    monkeypatch.setattr(ls, "RAW_ROOT", env.raw)
    monkeypatch.setattr(ls, "COMMITTED_ROOT", env.com)
    cs, os_, _ = call(capsys, _drop(argv_states(env), "--raw-root"))
    ci, oi, _ = call(capsys, _drop(_drop(argv_real(env), "--raw-root"), "--committed-root"))
    assert (cs, ci) == (0, 0) and os_.splitlines()[:5] == oi.splitlines()[:5]


# section 15 item 2: the frozen files against PREREG's own sha256 too --------------------------------------------------
def test_the_frozen_sha256_constants_are_the_values_on_prereg_md_line_1155():
    """The four constants are exactly the values PREREG.md states on its line 1155, in its order (the test reads
    PREREG.md)."""
    line = (REPO / "PREREG.md").read_text(encoding="utf-8").splitlines()[1154]
    assert line.startswith("- **The analysis code freezes by hash**")
    assert re.findall(r"`(analysis/[a-z_]+\.py)` `([0-9a-f]{64})`", line) == list(H.PREREG_FROZEN_SHA256.items())
    assert tuple(H.PREREG_FROZEN_SHA256) == H.FROZEN_FILES and H.PREREG_FROZEN_SHA256 == PREREG_FROZEN_SHA


def test_the_four_frozen_files_at_head_match_the_constants():
    for path, sha in H.PREREG_FROZEN_SHA256.items():
        blob = subprocess.run(["git", "-C", str(REPO), "cat-file", "blob", f"HEAD:{path}"], capture_output=True,
                              check=True, timeout=60).stdout
        assert hashlib.sha256(blob).hexdigest() == sha, path


@pytest.mark.parametrize("path", H.FROZEN_FILES)
def test_a_changed_frozen_file_with_the_record_edited_to_match_refuses(env, capsys, monkeypatch, path):
    make_runs(env)
    have = frozen_copies(env, monkeypatch, change=path)
    assert have[path] != H.PREREG_FROZEN_SHA256[path]
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: frozen-files"]
    assert sorted(p.name for p in outputs(env).iterdir()) == [H.ERRORS_FILE]


def test_unchanged_frozen_copies_with_their_record_pass(env, capsys, monkeypatch):
    """The control for the test above: the same copies unchanged pass the check."""
    make_runs(env)
    assert frozen_copies(env, monkeypatch) == H.PREREG_FROZEN_SHA256
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 0 and out.splitlines()[-1] == "done"


@pytest.mark.parametrize("path", H.FROZEN_FILES)
def test_a_record_that_differs_from_the_constants_refuses_while_the_files_match_them(env, capsys, path):
    make_runs(env)
    assert H.frozen_files() == H.PREREG_FROZEN_SHA256
    _plant_record(path)(env, None)
    rc, out, err = call(capsys, argv_real(env))
    assert rc == 2 and out.splitlines() == ["refused: frozen-files"]


@pytest.mark.parametrize("cmd", ["interim", "states"])
@pytest.mark.parametrize("path", H.FROZEN_FILES)
def test_a_changed_frozen_file_with_the_record_left_at_preregs_values_refuses(env, capsys, monkeypatch, path, cmd):
    """The review's test gap (section 15): one frozen file changed under tmp while the freeze record stays as
    ``setup_env`` wrote it, equal to ``PREREG_FROZEN_SHA256``. The record and the constants agree, so a check that
    compared only those two, never reading the files, would pass; interim and ``states`` both refuse."""
    make_runs(env)
    record = Path(H.FREEZE_RECORD_FILE).read_bytes()
    have = frozen_copies(env, monkeypatch, change=path, record=False)
    assert Path(H.FREEZE_RECORD_FILE).read_bytes() == record
    assert json.loads(record)["analysis"]["sha256"] == H.PREREG_FROZEN_SHA256
    assert have[path] != H.PREREG_FROZEN_SHA256[path]
    assert all(have[p] == H.PREREG_FROZEN_SHA256[p] for p in H.FROZEN_FILES if p != path)
    rc, out, err = call(capsys, (argv_real if cmd == "interim" else argv_states)(env))
    assert (rc, out.splitlines()) == (2, ["refused: frozen-files"])
    assert_fixed(out, err)
    folder = outputs(env) if cmd == "interim" else env.tmp / "states" / "t-run"
    assert sorted(p.name for p in folder.iterdir()) == [H.ERRORS_FILE]


# the review's test gaps (section 15) ----------------------------------------------------------------------------------
def test_review_the_headroom_flag_reads_the_selected_loops_specs_not_every_loaded_loop(env, capsys):
    """Another headroom rule planted in a loop that is loaded but not selected (a luna-flex twin under another label,
    in the grid's config, with no rule, in a selected luna loop's cell and variant): the headroom flag stays empty;
    computed from every loaded loop, it would flag that cell and that variant (shown here on the same loops)."""
    p = env.configs[H.LUNA_RUN]
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["groups"].append({"experiment": "m2-f1-grid-twin", "instances": [INST[0]], "n_val": [200], "draws": [0],
                          "proposer": {**obj["proposer"], "label": "luna-twin"}, "accept_predict_headroom": None})
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    make_runs(env, others=True)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0 and out.splitlines()[-1] == "done", out
    assert json.loads((outputs(env) / H.META_FILE).read_text(encoding="utf-8"))["flags"]["headroom_mix"] == \
        {"cells": [], "variants": []}
    loaded = [lg for r in H.INPUT_RUNS for lg in ls.load_run(r, env.raw, env.com).loops]
    assert any(lg.label == "luna-twin" for lg in loaded)
    every = ls.headroom_mix(loaded)
    assert len(every["cells"]) == 1 and len(every["variants"]) == 1


def test_review_equal_truncation_counts_over_different_loops_do_not_coincide(env, capsys):
    """In one cell (luna, n = 2,000) one loop marked truncated only and another with a truncated read only: the
    counts per cell are equal (one and one) but the sets differ, so sensitivity.json says the two readings do not
    coincide."""
    flag, read = (f"main-{INST[0]}-d0-n2000-F1-D1-K100-luna-flex", f"main-{INST[1]}-d1-n2000-F1-D1-K100-luna-flex")

    def mutate(side, spec, f):
        return _flag_only(spec) if spec.loop_id == flag else _read_only(spec) if spec.loop_id == read else f
    make_runs(env, mutate=mutate)
    code, out, err = call(capsys, argv_real(env))
    assert code == 0 and out.splitlines()[-1] == "done"
    sens = json.loads((outputs(env) / H.SENSITIVITY_FILE).read_text(encoding="utf-8"))
    cell = sens["truncation_per_cell"]["luna"]["2000"]
    assert cell["truncated_loops"] == cell["truncated_reads"] == 1 and cell["left_out"] == 1
    assert sens["truncated_loops_equal_truncated_reads"] is False and sens["reading"] == H.SENS_READING[False]


def test_review_the_docstring_says_lunas_mean_true_gain_is_vgain_minus_optimism(env, capsys):
    """The module docstring says luna's mean true gain at n = 200 is ``h2_share``'s ``mean_vgain_SU`` minus its
    ``mean_O_SU``; and on a fixture that difference is the mean of the rows' own true gains in SU."""
    text = " ".join(H.__doc__.split())
    assert ("luna's mean true gain at n = 200, which is ``h2_share``'s ``mean_vgain_SU`` minus its ``mean_O_SU``"
            in text)
    make_runs(env)
    assert call(capsys, argv_real(env))[0] == 0
    f = json.loads((outputs(env) / H.PRIMARY_FILE).read_text(encoding="utf-8"))["tests"]["h2_share"]["bootstrap"]
    luna200 = [r for r in rows_direct(env)[0] if r["n_val"] == 200]
    assert f["fields"]["mean_vgain_SU"] - f["fields"]["mean_O_SU"] == \
        pytest.approx(math.fsum(r["tgain_SU"] for r in luna200) / len(luna200), abs=1e-12)


# section 15 item 13: the limits, named --------------------------------------------------------------------------------
def test_the_docstring_names_item_13s_limits():
    text = " ".join(H.__doc__.split())
    assert "section 15 item 13" in text
    assert all(x in text for x in ("``.pyc``", "``__pycache__``", "``.pyw``", "``__init__``", ".git/info/exclude",
                                   "-X pycache_prefix", "read-only probe"))
    # the review (section 15): #158's words, since harness.gitstate misses a .pyw in any folder outside the code
    # folders, a root folder's __init__.pyw included, not only at the root
    # and item 13's correction (2026-11-03): an ignored .pyw inside a code folder is missed too
    assert ("counts as code neither a ``.pyc`` file outside ``__pycache__`` nor a ``.pyw`` file that lies outside the "
            "code folders (at the root, or as a root folder's ``__init__``) or that git ignores inside them." in text)
    assert "``.pyw`` file at the repository root" not in text and "``__init__``) as code" not in text


# section 16 item 4: a program file in the root, named -----------------------------------------------------------------
def test_the_docstring_names_section_16_item_4s_route():
    text = " ".join(H.__doc__.split())
    assert "section 16 item 4" in text
    assert ("Nor do that rule and that probe see a program file in the checkout's root folder" in text)
    assert ("When ``cmd.exe`` or Python starts a program by name, Windows looks in the current folder before the "
            "system path" in text)
    assert all(x in text for x in ("``uv.exe``", "``uv.bat``", "``git.exe``", "``bottomless.detach``",
                                   "a fake ``git`` could make a changed tree look clean",
                                   "second read-only line, right after the probe",
                                   "a file placed after the check is not seen"))


# the 285H's wording on when the root is searched (its Nov 4 01:56 UTC post, difference 1) -----------------------------
def test_the_docstring_says_when_the_root_is_searched():
    text = " ".join(H.__doc__.split())
    assert ("Windows looks in the current folder before the system path, unless the environment sets "
            "``NoDefaultCurrentDirectoryInExePath``." in text)
    assert ("Such a job takes its environment from Windows' stored settings, not from the launching shell, and "
            "neither the 285H nor the N100 stores the variable there, so the job searches the root even when that "
            "shell sets it." in text)
    assert ("``states``, run in the foreground from the root, looks up ``git`` by name too, and searches the root "
            "only when its shell does not set the variable." in text)
    assert "(the tree checks', among others)" in text
    assert ("in a job that ``bottomless.detach`` starts through WMI, and the run starts from there as its child"
            in text)
    assert ("The same holds for ``bottomless.detach`` itself, run in the foreground from the root: it starts "
            "``powershell`` (for ``start`` and ``alive()``, which ``stop`` and ``status`` also call) and "
            "``taskkill`` (for ``stop``) by name." in text)
    assert "the same way" not in text


# section 17 item 1: what the checks trust -----------------------------------------------------------------------------
def test_the_docstring_names_what_the_checks_trust():
    text = " ".join(H.__doc__.split())
    assert ("The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git "
            "ignores. Everything else is trusted, not checked, for example: the venv (its ``Scripts`` folder, "
            "first on ``PATH`` under ``uv run``, and its packages), uv's Python folder, every folder on ``PATH`` "
            "up to and including those that hold ``git``, ``uv``, ``docker`` and ``powershell``, and "
            "PowerShell's module folders. A program, script or module placed in any of them can run in place "
            "of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package "
            "there can change the code that runs (section 17 item 1)." in text)


# the second review's fixes (section 15) -------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [lambda e: ["interim", "--synthetic", "--run-id", "dry-x\n"],
                                  lambda e: argv_real(e, "t-run\n"), lambda e: argv_states(e, "t-run\n")],
                         ids=["dry-run", "interim", "states"])
def test_a_run_id_with_a_trailing_newline_is_refused_as_a_run_id(env, capsys, argv):
    """``RUN_ID_RE`` ends in ``$``, which ``re.match`` lets match before a trailing newline; the id is matched whole
    (``fullmatch``), so such an id is "refused: run-id" before any folder is made (with ``match`` it got through the
    check, and on Windows ended in "refused: output-folder")."""
    make_runs(env)
    rc, out, err = call(capsys, argv(env))
    assert (rc, out.splitlines(), err) == (2, ["refused: run-id"], "")
    assert not any((env.tmp / x).exists() for x in ("out", "syn", "states"))


def test_states_checks_its_own_output_folder_not_the_runs(env, capsys):
    """Claude's reading (the review, section 15): with the run's folder already there and ``states``' own folder new,
    ``states`` prints its four true lines, the loop list's sha256 and "done" (exit 0), while the interim refuses
    "output-exists"; the launcher checks the run's folder before the child starts. The module docstring says so."""
    make_runs(env)
    outputs(env).mkdir(parents=True)
    cs, os_, es = call(capsys, argv_states(env))
    ci, oi, ei = call(capsys, argv_real(env))
    assert cs == 0 and os_.splitlines()[-1] == "done" and len(os_.splitlines()) == 6
    assert (ci, oi.splitlines()) == (2, ["refused: output-exists"])
    assert_fixed(os_, es)
    text = " ".join(H.__doc__.split())
    assert "(save that its output-folder check is on its own folder, not the run's: Claude's reading, below)" in text
    assert ("``states``' output-folder check is on its own folder, ``results/raw/h1h2-states/<run_id>/``, not on the "
            "run's: with the run's folder ``results/raw/h1h2/<run_id>/`` already there, ``states`` still prints "
            "\"done\" (exit 0) while the run would refuse \"output-exists\". The launcher checks the run's folder "
            "before the child starts") in text


def test_states_errors_txt_holds_item_ds_failing_loops_and_the_docstring_says_it_is_held_unopened(env, capsys):
    """On a false item D line ``states``' errors.txt names the failing loop (item 7 allows that because it stays
    unopened); the module docstring says it is held as the run's errors.txt is, never opened, listed or hashed."""
    make_runs(env, mutate=_one("c2", _not_done))
    code, out, err = call(capsys, argv_states(env))
    assert code == 3 and out.splitlines()[-1] == "stop and ask: loop-states"
    assert_fixed(out, err)
    assert MARK in (env.tmp / "states" / "t-run" / H.ERRORS_FILE).read_text(encoding="utf-8")  # a loop id
    text = " ".join(H.__doc__.split())
    assert ("``states`` writes only an ``errors.txt``, in ``results/raw/h1h2-states/<run_id>/``, held as the run's is: "
            "never opened, listed or hashed until the researcher decides") in text
