"""analysis/h1h2_check.py (section 13's item 9): the independent check of H1's slope, H2's share contrast and
luna − TPE, on synthetic loop records only, in temporary folders.

The fixtures are loops in the harness's record format: specs from the committed M2 configs (``harness.config``, which
reads no results file), records built field by field and, for a sample, passed through ``records.check_record``, and
loop.json as ``loop.Loop._exit`` writes it. Each loop is generated from its own ledger (its starter's V_0 and T_0, its
accepted incumbents' V and full-set T, and σ0), and the expected points are recomputed here from the ledgers by a
restatement in numpy (``brute``), never through the module's functions; the hand-built grid's points are written out
as formulas. No runner code is used or compared: another agent compares the two later.

``--out-dir`` must lie under this checkout's results/raw/ (``hc.out_root``). Every test here moves that root to its own
temporary folder, so no test writes into the checkout's results/; the real root is checked by path arithmetic only,
and the subprocess test runs a copy of the module in a temporary checkout layout.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from analysis import h1h2_check as hc
from harness import config, records

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "harness" / "configs"
FULL = 1_000_000  # the private rows of a full-set T (index 0's T_rows)
TRUE = "all three points agree to 1e-9: true"
FALSE = "all three points agree to 1e-9: false"
SENT = "SENTINEL-H1H2"  # planted in model fields, decoy specs and the runner file's other fields
SENT_ID = "sentinel-h1h2-loop"  # planted in loop ids (lowercase, as instance ids are)
SENT_NUM = 0.4321098765  # planted in V and T of records the points never read
COMPACT = ("run_id", "loop_id", "n_val", "a", "t", "k", "proposer_kind", "parent_attempt", "incumbent_after", "status",
           "failure_stage", "failure_kind", "failed_at", "would_accept", "accepted", "accept_blocked", "V_ll", "T_ll",
           "T_rows", "dT_ll", "dT_full", "near_delta", "label_rows", "model_returned")
HEADER = "h1h2_check: errors.txt (gitignored; it may hold values or loop ids)\n"
# errors.txt beside a false line whose only cause is that the pairs do not all agree: the same bytes whichever pair
# disagrees and whether or not H1's slope is defined on either side
DISAGREE_TEXT = HEADER + "verdict: false\nreasons:\npoints_do_not_all_agree\n"
# errors.txt's start beside a false line whose reason is a selected spec's truncated_K_rule (its exception text follows)
K_RULE_TEXT = HEADER + "verdict: false\nreasons:\ntruncated_K_rule_not_carry_forward\nexception:\n"
BIG = 10 ** 400  # a JSON integer too large for a float
REAL_OUT_ROOT = hc.out_root  # the module's own, kept before the fixture below replaces it in each test


@pytest.fixture(autouse=True)
def _out_root_is_temporary(tmp_path, monkeypatch):
    """--out-dir must lie under ``hc.out_root()``, this checkout's results/raw/; here it is each test's own temporary
    folder, so the out-dirs below (all under tmp_path) are allowed and nothing is written into the checkout."""
    monkeypatch.setattr(hc, "out_root", lambda: tmp_path)


# ---------------------------------------------------------------------------------------------- specs and records
@lru_cache(maxsize=None)
def _config_specs(name: str) -> tuple[str, ...]:
    cfg = config.parse_config(json.loads((CONFIGS / name).read_text(encoding="utf-8")))
    return tuple(json.dumps(s.to_json()) for s in cfg.loops)


def config_specs(name: str) -> list[dict]:
    return [json.loads(s) for s in _config_specs(name)]


def harness_loop_id(spec: dict) -> str:
    return config.LoopSpec.from_json(spec).loop_id


def mn(n: int) -> int:
    return max(200_000, 30 * n)


def gen_loop(spec: dict, V0: float, T0: float, steps: list[tuple], *, sigma0: float = 0.5, truncate: bool = False,
             run_id: str = "syn", model_returned: str | None = None, validate: bool = False):
    """One loop's records (dicts of harness fields), loop.json and ledger. ``steps`` are the attempts after index 0:
    ("accept", V, T_full) makes a new incumbent; ("reject",), ("reject_near",), ("blocked",), ("completion",),
    ("impure",) and ("fail",) never do, and carry V and T values (SENT_NUM-based) that the points must not read.
    After the steps, rejects run until k = K (done), or with ``truncate`` reply failures until max_attempts."""
    n, K, kind, fs = spec["n_val"], spec["K"], spec["proposer"]["kind"], spec["full_scoring"]
    lid = harness_loop_id(spec)
    base = dict(run_id=run_id, loop_id=lid, n_val=n)
    if kind == "llm":
        base["model_returned"] = model_returned or "gpt-6-luna"
    recs = [dict(base, a=0, t=0, k=0, proposer_kind="starter", parent_attempt=None, incumbent_after=0,
                 status="valid", accepted=True, V_ll=V0, T_ll=T0, T_rows=FULL)]
    inc, incV, incT, a, t = 0, V0, T0, 0, 0
    rows = mn(n)

    def push(**f):
        recs.append(dict(base, a=a, proposer_kind=kind, parent_attempt=inc, **f))

    seq = list(steps)
    while True:
        if t >= K:
            reason = "done"
            break
        if a >= spec["max_attempts"]:
            reason = "truncated"
            break
        step = seq.pop(0) if seq else (("fail",) if truncate else ("reject",))
        a += 1
        what = step[0]
        if what == "accept":
            V, T = step[1], step[2]
            near = fs == "near_delta" and (a % 2 == 0)
            full_label = fs == "accepted_or_near_delta" or near or fs == "all"
            t += 1
            push(t=t, k=t, incumbent_after=a, status="valid", would_accept=True, accepted=True, V_ll=V,
                 T_ll=T if full_label else T + SENT_NUM, T_rows=FULL if full_label else rows,
                 dT_ll=(incT - T) if full_label else SENT_NUM, dT_full=None if fs == "all" else incT - T,
                 near_delta=near, label_rows=FULL if full_label else rows)
            inc, incV, incT = a, V, T
        elif what in ("reject", "reject_near"):
            t += 1
            near = what == "reject_near"
            push(t=t, k=t, incumbent_after=inc, status="valid", would_accept=False, accepted=False,
                 V_ll=incV + SENT_NUM / 100, T_ll=incT - SENT_NUM / 10, T_rows=FULL if near else rows,
                 dT_ll=SENT_NUM / 10, dT_full=SENT_NUM / 10 if near else None, near_delta=near,
                 label_rows=FULL if near else rows)
        elif what == "blocked":  # would be accepted, but the predict headroom rule keeps it out (§4.6)
            t += 1
            push(t=t, k=t, incumbent_after=inc, status="valid", would_accept=True, accepted=False,
                 accept_blocked="predict_headroom", V_ll=incV - SENT_NUM / 10, T_ll=incT - SENT_NUM / 5,
                 T_rows=FULL, dT_ll=SENT_NUM / 5, dT_full=SENT_NUM / 5, near_delta=False, label_rows=FULL)
        elif what == "completion":  # would be accepted, but its completion to the full set fails
            push(t=None, k=t, incumbent_after=inc, status="failed", failure_stage="predict",
                 failure_kind="predict_timeout", failed_at="completion", would_accept=True, accepted=False,
                 V_ll=incV - SENT_NUM / 10, T_ll=incT - SENT_NUM / 5, T_rows=rows, dT_ll=SENT_NUM / 5)
        elif what == "impure":
            push(t=None, k=t, incumbent_after=inc, status="failed", failure_stage="predict", failure_kind="impure",
                 would_accept=True, accepted=False, V_ll=incV - SENT_NUM / 10, T_ll=incT - SENT_NUM / 5,
                 T_rows=rows, dT_ll=SENT_NUM / 5)
        elif what == "fail":
            push(t=None, k=t, incumbent_after=inc, status="failed", failure_stage="reply", failure_kind="no_code",
                 accepted=False)
        else:
            raise ValueError(what)
    if validate:
        for r in recs:
            records.check_record(records.new_record(**r))
    info = {"loop_id": lid, "exit_reason": reason, "exit_detail": None, "done": True,
            "truncated": reason == "truncated", "K_reached": t, "attempts": a, "valid": t,
            "accepted": sum(bool(r["accepted"]) for r in recs[1:]),
            "failures": sum(r["status"] == "failed" for r in recs), "cpu_seconds": 1.0, "llm_cost_usd": 0.0,
            "tier_mismatches": 0, "final_incumbent": inc, "sigma0_ll": sigma0, "sigma0_err": 0.4, "T_0": T0,
            "starter_cache": "draw-cache", "updated_utc": "2026-11-02T00:00:00+00:00"}
    if kind != "llm":
        info["sandbox_check"] = {"status": "ok", "agree": True}
    ledger = {"V0": V0, "VK": incV, "T0": T0, "TK": incT, "sigma0": sigma0, "n": n,
              "cell": (spec["instance_id"], spec["draw"])}
    return recs, info, ledger


def write_loop(run_dir: Path, spec: dict, recs: list[dict] | None = None, info: dict | None = None, *,
               compact: bool = True, name: str | None = None) -> Path:
    d = Path(run_dir) / "loops" / (name or harness_loop_id(spec))
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    if info is not None:
        (d / "loop.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if recs is not None:
        rows = [records.new_record(**r) if not compact else {k: r.get(k) for k in COMPACT} for r in recs]
        (d / "proposals.jsonl").write_text("".join(records.dumps(r, separators=(",", ":")) + "\n" for r in rows),
                                           encoding="utf-8")
    return d


def with_spec(spec: dict, proposer: dict | None = None, **over) -> dict:
    out = json.loads(json.dumps(spec))
    out.update(over)
    if proposer:
        out["proposer"] = {**out["proposer"], **proposer}
    return out


def decoy_specs() -> tuple[list[dict], list[dict]]:
    """Specs that must not be selected, for the luna run and the controls run: D2, K = 300, F0/F3 and the pilots from
    their own committed configs; GLM-5.3, another model under luna's label, luna's model under another label, n =
    500 and a sentinel loop id, made from a grid spec; the controls' other kinds and C3-TPE at other n come with the
    controls config itself."""
    g = config_specs("m2-f1-grid.json")[0]
    tpe = next(s for s in config_specs("m2-controls.json") if s["proposer"]["kind"] == "c3-tpe")
    # a loop id holds no model, so another model under luna's label sits in a cell of its own (one label, one spec)
    luna = [config_specs("m2-d2.json")[0], config_specs("m2-k300.json")[0], config_specs("m2-f0f3.json")[0],
            config_specs("m2-f0f3.json")[-1], *config_specs("m2-pilots.json")[:3],
            with_spec(g, {"label": "glm", "provider": "deepinfra", "model": "zai-org/GLM-5.3"}),
            with_spec(g, {"model": SENT}, instance_id="pool-099"),
            with_spec(g, {"model": "gpt-6-luna-2"}, instance_id="pool-098"),
            with_spec(g, {"label": "luna-std", "tier": "default"}), with_spec(g, n_val=500),
            with_spec(g, instance_id=SENT_ID, disclosure="D2"), with_spec(g, namespace="pilot"), tpe]
    ctl = [with_spec(tpe, disclosure="D2"), with_spec(tpe, K=300), with_spec(tpe, namespace="pilot"),
           with_spec(tpe, n_val=500), with_spec(tpe, arm="F3"), g, *config_specs("m2-c5-mixes.json")[:2]]
    return luna, ctl


# --------------------------------------------------------------------------------------------------------- grids
SQ200 = math.sqrt(200)
G = {200: 0.10, 2000: 0.05, 20000: 0.02}  # the hand grid's validation gain by n (luna)
TG = {200: 0.04, 2000: 0.02, 20000: 0.005}  # its true gain by n (luna)
HAND = {"h1_slope": math.log(0.25) / math.log(100), "h2_share": 0.03 * SQ200, "tpe_contrast": 0.09 * SQ200}
HAND_TRUNCATED = {("pool-000", 3, 2000), ("pool-002", 4, 200), ("pool-007", 9, 20000)}


def hand_plan(side: str, spec: dict) -> dict:
    """The hand grid: σ0 is 0.5 on the even instances and 0.25 on the odd ones (so 1/σ0 averages 3); luna's per-n
    optimism averages 0.06, 0.03 and 0.015 nats (so b = ln 0.25 / ln 100), its validation gain at n = 200 being
    0.10 ± 0.01 by draw parity (averaging out); H2's share contrast is then 0.01 ± 0.005 nats a loop at n = 200,
    which is 0.03·√200 SU on average; C3-TPE gains 0.06 on V and 0.03 on T, so luna − TPE is (0.03 ± 0.01) nats a
    cell, 0.09·√200 SU on average."""
    iid, d, n = spec["instance_id"], spec["draw"], spec["n_val"]
    i = int(iid.split("-")[1])
    insts = sorted({s["instance_id"] for s in config_specs("m2-f1-grid.json")})
    sigma0 = 0.5 if insts.index(iid) % 2 == 0 else 0.25
    T0 = 0.60 + 0.001 * i + 0.0001 * d  # one starter per cell: the same T_0 at every n and for both sides
    V0 = 0.70 + 0.0003 * i + 0.00007 * d + {200: 0.0, 2000: 0.002, 20000: 0.003}[n]
    if side == "luna":
        g = G[n] + ((0.01 if d % 2 == 0 else -0.01) if n == 200 else 0.0)
        tg = TG[n]
        steps = [("fail",), ("reject",), ("accept", V0 - g / 3, T0 - tg), ("blocked",), ("completion",),
                 ("impure",), ("reject_near",), ("accept", V0 - 2 * g / 3, T0 + 0.01), ("reject",),
                 ("accept", V0 - g, T0 - tg), ("blocked",), ("reject_near",)]
    else:
        steps = [("reject",), ("accept", V0 - 0.03, T0 - 0.01), ("completion",), ("reject_near",),
                 ("accept", V0 - 0.045, T0 - 0.02), ("fail",), ("accept", V0 - 0.06, T0 - 0.03), ("reject_near",)]
    return {"V0": V0, "T0": T0, "sigma0": sigma0, "steps": steps, "truncate": (iid, d, n) in HAND_TRUNCATED}


def random_plan(seed: int, h1_negative: bool = False, per_loop: bool = False):
    """Random ledgers per cell: σ0 and T_0 per (instance, draw) (with ``per_loop``, per loop instead, so the loops of a
    cell differ there), V_0 per (cell, n), 0-6 accepted incumbents with V falling and T wandering, noise steps of
    every kind between them, and about one loop in ten truncated."""
    cells: dict = {}

    def plan(side: str, spec: dict) -> dict:
        iid, d, n = spec["instance_id"], spec["draw"], spec["n_val"]
        rng = random.Random(f"{seed}/{side}/{iid}/{d}/{n}")
        c = cells.setdefault((iid, d), random.Random(f"{seed}/{iid}/{d}"))
        cell = cells.setdefault((iid, d, "v"), {"sigma0": c.uniform(0.2, 0.8), "T0": c.uniform(0.35, 0.65)})
        sigma0, T0 = cell["sigma0"], cell["T0"]
        if per_loop:
            own = random.Random(f"{seed}/{side}/{iid}/{d}/{n}/own")
            sigma0, T0 = own.uniform(0.2, 0.8), own.uniform(0.35, 0.65)
        V0 = cells.setdefault((iid, d, n, "V0"), cell["T0"] + c.uniform(-0.05, 0.05))
        V, T, steps = V0, T0, []
        noise = ["reject", "reject_near", "completion", "fail"] + (["blocked", "impure"] if side == "luna" else [])
        sink = h1_negative and n == 20000 and side == "luna"  # true risk falls faster than V: optimism < 0
        for _ in range(rng.randint(1, 6) if sink else rng.randint(0, 6)):
            steps += [(rng.choice(noise),) for _ in range(rng.randint(0, 3))]
            V -= rng.uniform(0.001, 0.03) * (1.0 if n == 200 else 0.6 if n == 2000 else 0.3)
            T += rng.uniform(-0.012, 0.008) - (0.03 if sink else 0.0)
            steps.append(("accept", V, T))
        return {"V0": V0, "T0": T0, "sigma0": sigma0, "steps": steps, "truncate": rng.random() < 0.1}
    return plan


SMALL_CELLS = {(i, d) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for d in range(5)}


@pytest.fixture
def small_design(monkeypatch):
    """A grid of 4 instances x 5 draws: the module's designed counts set to its 60 luna and 20 TPE loops, so that the
    cases below read a few hundred files, not thousands (the full counts are checked on the full hand grid and in
    ``check_design``'s own tests)."""
    monkeypatch.setattr(hc, "N_LUNA", 3 * len(SMALL_CELLS))
    monkeypatch.setattr(hc, "N_TPE", len(SMALL_CELLS))
    return SMALL_CELLS


def build_grid(raw: Path, plan, *, decoys: bool = True, validate_first: int = 12, cells: set | None = None,
               control_specs: int = 6):
    """The two runs under ``raw``: m2-f1-grid's luna loops, and m2-controls' C3-TPE loops at n = 200 with records;
    every ``control_specs``-th other control of m2-controls as a spec alone (0: none; the selection is checked on all
    1,200 specs in memory, and each file read here costs time); with ``decoys``, the decoy specs in both runs.
    ``cells`` keeps only those (instance, draw) cells. The first ``validate_first`` loops' records go through
    ``records.check_record``. Returns the ledgers by side."""
    ledgers = {"luna": [], "tpe": []}
    count = others = 0
    for side, run, specs in (("luna", hc.LUNA_RUN, config_specs("m2-f1-grid.json")),
                             ("tpe", hc.TPE_RUN, config_specs("m2-controls.json"))):
        for spec in specs:
            if cells is not None and (spec["instance_id"], spec["draw"]) not in cells:
                continue
            if side == "tpe" and not (spec["proposer"]["kind"] == "c3-tpe" and spec["n_val"] == 200):
                others += 1
                if control_specs and others % control_specs == 0:
                    write_loop(raw / run, spec)  # a control the check never selects: its spec alone
                continue
            p = plan(side, spec)
            recs, info, ledger = gen_loop(spec, p["V0"], p["T0"], p["steps"], sigma0=p["sigma0"],
                                          truncate=p["truncate"], run_id=run, model_returned=SENT if side == "luna"
                                          else None, validate=count < validate_first)
            count += 1
            write_loop(raw / run, spec, recs, info)
            ledgers[side].append(ledger)
    if decoys:
        dl, dc = decoy_specs()
        for s in dl:
            write_loop(raw / hc.LUNA_RUN, s)
        for s in dc:
            write_loop(raw / hc.TPE_RUN, s)
    return ledgers


def brute(ledgers: dict) -> dict:
    """The three points restated in numpy from the ledgers."""
    luna, tpe = ledgers["luna"], ledgers["tpe"]
    ns = np.array([200.0, 2000.0, 20000.0])
    o = lambda r: (r["V0"] - r["VK"]) - (r["T0"] - r["TK"])  # noqa: E731
    su = lambda r: r["sigma0"] / math.sqrt(r["n"])  # noqa: E731
    means = np.array([np.mean([o(r) for r in luna if r["n"] == n]) for n in (200, 2000, 20000)])
    h1 = None if means.min() <= 0 else float(np.polyfit(np.log(ns), np.log(means), 1)[0])
    share = float(np.mean([(0.5 * (r["V0"] - r["VK"]) - (r["T0"] - r["TK"])) / su(r) for r in luna
                           if r["n"] == 200]))
    by = {r["cell"]: r for r in tpe}
    contrast = float(np.mean([o(r) / su(r) - o(by[r["cell"]]) / su(by[r["cell"]]) for r in luna if r["n"] == 200]))
    return {"h1_slope": h1, "h2_share": share, "tpe_contrast": contrast}


def write_runner(path: Path, values: dict, *, drop: str | None = None, raw_text: str | None = None) -> Path:
    """An h1h2.json with the three fields (and other fields holding sentinels, which the check must never read)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")
        return path
    tests = {}
    for name, v in values.items():
        if name == drop:
            continue
        tests[name] = {"bootstrap": {"point": v, "ci95": [SENT_NUM, SENT], "replicates_sha256": SENT},
                       "mixed": {"point": SENT_NUM, "note": SENT}}
    doc = {"tests": tests, "loops": [SENT_ID], "counts": {"luna": 361}, "note": SENT}
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def hand_grid(tmp_path_factory):
    raw = tmp_path_factory.mktemp("hand") / "raw"
    ledgers = build_grid(raw, hand_plan)
    return raw, ledgers


def run_main(capsys, *args) -> tuple[int, str, str]:
    code = hc.main([str(a) for a in args])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def assert_console(out: str, err: str, line: str) -> None:
    assert out == line + "\n" and err == ""
    for s in (SENT, SENT_ID, f"{SENT_NUM}", "pool-", "luna", "360", "120"):
        assert s not in out and s not in err


# ------------------------------------------------------------------------------------------- the points by hand
def test_hand_grid_points(hand_grid):
    raw, ledgers = hand_grid
    got = hc.compute_points(raw)
    for name, want in HAND.items():
        assert got[name] == pytest.approx(want, rel=1e-12, abs=1e-12), name
    assert got == pytest.approx(brute(ledgers), rel=1e-12, abs=1e-12)  # the restatement agrees with the formulas


def test_hand_grid_cli_true(hand_grid, tmp_path, capsys):
    raw, _ = hand_grid
    runner = write_runner(tmp_path / "runner" / "h1h2.json", HAND)
    out_dir = tmp_path / "out" / "check"
    code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
    assert code == 0
    assert_console(out, err, TRUE)
    text = (out_dir / "errors.txt").read_text(encoding="utf-8")
    assert text == HEADER + "verdict: true\n"  # nothing beside a true line but that
    assert [f.name for f in out_dir.iterdir()] == ["errors.txt"]


def test_selection_ignores_decoys(hand_grid):
    raw, _ = hand_grid
    luna = hc.select(raw, hc.LUNA_RUN, hc.is_luna)
    tpe = hc.select(raw, hc.TPE_RUN, hc.is_tpe)
    assert sorted(d.name for d in luna) == sorted(harness_loop_id(s) for s in config_specs("m2-f1-grid.json"))
    assert sorted(d.name for d in tpe) == sorted(harness_loop_id(s) for s in config_specs("m2-controls.json")
                                                 if s["proposer"]["kind"] == "c3-tpe" and s["n_val"] == 200)
    assert len(luna) == 360 and len(tpe) == 120
    on_disk = {run: {d.name for d in (raw / run / "loops").iterdir()} for run in (hc.LUNA_RUN, hc.TPE_RUN)}
    dl, dc = decoy_specs()
    assert {harness_loop_id(s) for s in dl} <= on_disk[hc.LUNA_RUN]  # the decoys are there, each with a spec.json
    assert {harness_loop_id(s) for s in dc} <= on_disk[hc.TPE_RUN]
    assert len(on_disk[hc.TPE_RUN]) == 120 + 1080 // 6 + len(dc)  # and a sixth of the other controls


def test_selection_on_the_committed_configs():
    """Every grid loop is luna and none is TPE; exactly the 120 C3-TPE loops at n = 200 of the controls are TPE; no
    loop of the other M2 configs (D2, K = 300, F0/F3, the pilots, C5's mixes, C3-random at 2k/20k) is either."""
    grid, ctl = config_specs("m2-f1-grid.json"), config_specs("m2-controls.json")
    assert all(hc.is_luna(s) and not hc.is_tpe(s) for s in grid) and len(grid) == 360
    tpe = [s for s in ctl if hc.is_tpe(s)]
    assert len(tpe) == 120 and all(s["proposer"]["kind"] == "c3-tpe" and s["n_val"] == 200 for s in tpe)
    assert not any(hc.is_luna(s) for s in ctl)
    for name in ("m2-d2.json", "m2-k300.json", "m2-f0f3.json", "m2-f0f3-d89.json", "m2-pilots.json",
                 "m2-c5-f0f3.json", "m2-c5-mixes.json", "m2-controls-c3r-2k-20k.json"):
        assert not any(hc.is_luna(s) or hc.is_tpe(s) for s in config_specs(name)), name
    dl, dc = decoy_specs()
    assert not any(hc.is_luna(s) for s in dl) and not any(hc.is_tpe(s) for s in dc)
    assert len({harness_loop_id(s) for s in dl}) == len(dl)
    assert not {harness_loop_id(s) for s in dl} & {harness_loop_id(s) for s in grid}
    assert not {harness_loop_id(s) for s in dc} & {harness_loop_id(s) for s in ctl}


def test_loop_id_is_the_harness_loop_id():
    for name in ("m2-f1-grid.json", "m2-controls.json", "m2-d2.json", "m2-k300.json", "m2-pilots.json"):
        for s in config_specs(name):
            assert hc.loop_id(s) == harness_loop_id(s)


# ---------------------------------------------------------------------------------- randomized against numpy
@pytest.mark.parametrize("seed", [1, 2])
def test_random_grids_match_the_restatement(tmp_path, capsys, small_design, seed):
    raw = tmp_path / "raw"
    ledgers = build_grid(raw, random_plan(seed), validate_first=40, cells=small_design, control_specs=3)
    assert len(ledgers["luna"]) == 60 and len(ledgers["tpe"]) == 20
    want = brute(ledgers)
    assert want["h1_slope"] is not None
    got = hc.compute_points(raw)
    for name in hc.FIELDS:
        assert abs(got[name] - want[name]) <= 1e-12, name
    ok = write_runner(tmp_path / "r1" / "h1h2.json", want)
    code, out, err = run_main(capsys, "--runner-output", ok, "--out-dir", tmp_path / "o1", "--raw-root", raw)
    assert code == 0
    assert_console(out, err, TRUE)
    off = dict(want, tpe_contrast=want["tpe_contrast"] + 2e-9)
    bad = write_runner(tmp_path / "r2" / "h1h2.json", off)
    code, out, err = run_main(capsys, "--runner-output", bad, "--out-dir", tmp_path / "o2", "--raw-root", raw)
    assert code == 3
    assert_console(out, err, FALSE)
    assert (tmp_path / "o2" / "errors.txt").read_text(encoding="utf-8") == DISAGREE_TEXT  # no per-pair status


def test_h1_undefined_both_sides_and_one_side(tmp_path, capsys, small_design):
    """A per-n mean of optimism ≤ 0 makes H1's slope undefined (PREREG §3.1, line 145): runner null agrees; a runner
    number disagrees. errors.txt never shows which: beside every false line below (H1 undefined on one side; on both
    sides with H2's share off; a number on the runner's side with H2's share off too; a runner number too large for a
    float) it is the same bytes, the ones a disagreement gives where H1 is defined on both sides
    (test_random_grids_match_the_restatement; and test_a_runner_number_too_large_for_a_float_is_false)."""
    raw = tmp_path / "raw"
    ledgers = build_grid(raw, random_plan(7, h1_negative=True), decoys=False, cells=small_design, control_specs=0)
    want = brute(ledgers)
    assert want["h1_slope"] is None
    got = hc.compute_points(raw)
    assert got["h1_slope"] is None
    code, out, err = run_main(capsys, "--runner-output", write_runner(tmp_path / "a" / "h1h2.json", want),
                              "--out-dir", tmp_path / "oa", "--raw-root", raw)
    assert code == 0
    assert_console(out, err, TRUE)
    assert (tmp_path / "oa" / "errors.txt").read_text(encoding="utf-8") == HEADER + "verdict: true\n"
    share_off = want["h2_share"] + 1
    for name, runner in (("b", dict(want, h1_slope=-0.5)), ("c", dict(want, h2_share=share_off)),
                         ("d", dict(want, h1_slope=-0.5, h2_share=share_off)), ("e", dict(want, h1_slope=BIG))):
        code, out, err = run_main(capsys, "--runner-output", write_runner(tmp_path / name / "h1h2.json", runner),
                                  "--out-dir", tmp_path / f"o{name}", "--raw-root", raw)
        assert code == 3
        assert_console(out, err, FALSE)
        assert (tmp_path / f"o{name}" / "errors.txt").read_text(encoding="utf-8") == DISAGREE_TEXT, name


def test_check_defined_runner_null_is_false(hand_grid, tmp_path, capsys):
    raw, _ = hand_grid
    runner = write_runner(tmp_path / "r" / "h1h2.json", dict(HAND, h1_slope=None))
    code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", tmp_path / "o", "--raw-root", raw)
    assert code == 3
    assert_console(out, err, FALSE)
    assert (tmp_path / "o" / "errors.txt").read_text(encoding="utf-8") == DISAGREE_TEXT


def test_each_loop_uses_its_own_sigma0_and_T0(tmp_path, capsys, small_design):
    """σ0 and T_0 are read per loop, as PREREG's per-loop E1 and SU read them (§6.1, line 698; §4.1, line 207): a grid
    in which every loop of a cell records its own σ0 and T_0 gives the restatement's points (each loop's SU by its own
    σ0, its E1 from its own T_0) and the true line. A cell-shared σ0 would read the n = 200 points differently, so
    the grid tells the two readings apart."""
    raw = tmp_path / "raw"
    ledgers = build_grid(raw, random_plan(5, per_loop=True), decoys=False, cells=small_design, control_specs=0)
    by_cell: dict = {}
    for r in ledgers["luna"] + ledgers["tpe"]:
        by_cell.setdefault(r["cell"], []).append((r["sigma0"], r["T0"]))
    assert len(by_cell) == len(small_design)
    for values in by_cell.values():  # four loops a cell (three luna n's and TPE), no two sharing σ0 or T_0
        assert len(values) == 4 and len({s for s, _ in values}) == 4 and len({t for _, t in values}) == 4
    want = brute(ledgers)
    got = hc.compute_points(raw)
    for name in hc.FIELDS:
        if want[name] is None:
            assert got[name] is None, name
        else:
            assert abs(got[name] - want[name]) <= 1e-12, name
    tpe_sigma0 = {r["cell"]: r["sigma0"] for r in ledgers["tpe"]}
    shared = brute({side: [dict(r, sigma0=tpe_sigma0[r["cell"]]) for r in rows] for side, rows in ledgers.items()})
    for name in ("h2_share", "tpe_contrast"):
        assert abs(shared[name] - want[name]) > 1e-6, name
    code, out, err = run_main(capsys, "--runner-output", write_runner(tmp_path / "r" / "h1h2.json", want),
                              "--out-dir", tmp_path / "o", "--raw-root", raw)
    assert code == 0
    assert_console(out, err, TRUE)


# ------------------------------------------------------------------------------------------ the verdict rule
def test_pair_agrees_edges():
    s = hc.pair_agrees
    assert s(None, None) is True
    assert s(None, 0.1) is False and s(0.1, None) is False
    assert s(hc.MISSING, None) is False and s(hc.MISSING, 0.1) is False
    assert s(float("nan"), 0.1) is False and s(float("inf"), 0.1) is False
    assert s(0.1, float("nan")) is False
    assert s(True, 1.0) is False and s("0.1", 0.1) is False
    assert s([0.1], 0.1) is False and s({"point": 0.1}, 0.1) is False
    assert s(1e-9, 0.0) is True and s(0.0, 1e-9) is True  # exactly 1e-9 apart
    assert s(-1e-9, 0.0) is True
    assert s(math.nextafter(1e-9, 1.0), 0.0) is False  # just over
    assert s(0.5 + 2 ** -30, 0.5) is True and s(0.5 + 2 ** -29, 0.5) is False
    assert s(0, 0.0) is True and s(-0.37, -0.37) is True


def test_pair_agrees_a_number_too_large_for_a_float():
    """An int too large for a float (a JSON 10**400) against a defined value disagrees and raises nothing, in either
    order; against null (either order) it disagrees too. An OverflowError met only against a number would put a
    traceback in errors.txt that shows the check's point is defined."""
    s = hc.pair_agrees
    for runner, check in ((BIG, 0.1), (0.1, BIG), (-BIG, -0.37), (-0.37, -BIG), (BIG, 0), (0, BIG),
                          (BIG, None), (None, BIG), (-BIG, None)):
        assert s(runner, check) is False
    assert hc.verdict({"h1_slope": BIG, "h2_share": 0.2, "tpe_contrast": -0.1},
                      {"h1_slope": -0.4, "h2_share": 0.2, "tpe_contrast": -0.1}) is False


def test_a_runner_number_too_large_for_a_float_is_false(hand_grid, tmp_path, capsys):
    """Each runner field as 10**400 in h1h2.json, against the hand grid's defined points: the false line, and
    errors.txt the bytes any disagreement gives (no traceback); test_h1_undefined_both_sides_and_one_side gives the
    same bytes for 10**400 against an undefined H1 slope."""
    raw, _ = hand_grid
    for name in hc.FIELDS:
        runner = write_runner(tmp_path / f"r-{name}" / "h1h2.json", dict(HAND, **{name: BIG}))
        assert hc.runner_fields(runner)[name] == BIG
        out_dir = tmp_path / f"o-{name}"
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == 3
        assert_console(out, err, FALSE)
        assert (out_dir / "errors.txt").read_text(encoding="utf-8") == DISAGREE_TEXT, name


def test_verdict_needs_all_three():
    check = {"h1_slope": -0.4, "h2_share": 0.2, "tpe_contrast": -0.1}
    assert hc.verdict(dict(check), check) is True
    for name in check:
        assert hc.verdict(dict(check, **{name: check[name] + 1e-6}), check) is False
        runner = dict(check)
        del runner[name]
        assert hc.verdict(runner, check) is False


def test_runner_fields_reads_only_the_three(tmp_path):
    p = write_runner(tmp_path / "h1h2.json", {"h1_slope": None, "h2_share": 0.25, "tpe_contrast": -1})
    f = hc.runner_fields(p)
    assert f == {"h1_slope": None, "h2_share": 0.25, "tpe_contrast": -1}
    p2 = write_runner(tmp_path / "x.json", {}, raw_text='{"tests": {"h1_slope": {"bootstrap": 3}, '
                                                       '"h2_share": [], "tpe_contrast": {"bootstrap": {}}}}')
    assert all(v is hc.MISSING for v in hc.runner_fields(p2).values())
    p3 = write_runner(tmp_path / "y.json", {}, raw_text='{"tests": {"h2_share": {"bootstrap": {"point": NaN}}}}')
    f3 = hc.runner_fields(p3)
    assert math.isnan(f3["h2_share"]) and f3["h1_slope"] is hc.MISSING


@pytest.mark.parametrize("case", ["missing_field", "nan", "string", "not_json", "no_file", "bool"])
def test_bad_runner_files_are_false(hand_grid, tmp_path, capsys, case):
    raw, _ = hand_grid
    p = tmp_path / "r" / "h1h2.json"
    if case == "missing_field":
        write_runner(p, HAND, drop="h2_share")
    elif case == "nan":
        write_runner(p, dict(HAND, tpe_contrast=float("nan")))
    elif case == "string":
        write_runner(p, dict(HAND, h1_slope=str(HAND["h1_slope"])))
    elif case == "bool":
        write_runner(p, dict(HAND, h2_share=True))
    elif case == "not_json":
        write_runner(p, {}, raw_text='{"tests": ' + SENT)
    code, out, err = run_main(capsys, "--runner-output", p, "--out-dir", tmp_path / "o", "--raw-root", raw)
    assert code == 3
    assert_console(out, err, FALSE)
    assert (tmp_path / "o" / "errors.txt").is_file()


# ------------------------------------------------------------------------------------------- the console rules
def test_out_dir_must_be_new(hand_grid, tmp_path, capsys):
    raw, _ = hand_grid
    runner = write_runner(tmp_path / "r" / "h1h2.json", HAND)
    out_dir = tmp_path / "o"
    out_dir.mkdir()
    code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
    assert code == 3
    assert_console(out, err, FALSE)
    assert list(out_dir.iterdir()) == []  # nothing written into a folder it did not make


def test_out_dir_must_be_under_results_raw(hand_grid, tmp_path, capsys, monkeypatch):
    """--out-dir must resolve strictly under this checkout's results/raw/ (here a temporary stand-in for it): a folder
    elsewhere, results/raw/ itself, a sibling whose name starts the same, and paths whose .. climbs out each give the
    false line with nothing made anywhere; a new folder under it, given absolute or relative to the working
    directory, gives the true line."""
    raw, _ = hand_grid
    root = tmp_path / "checkout" / "results" / "raw"
    root.mkdir(parents=True)
    monkeypatch.setattr(hc, "out_root", lambda: root)
    runner = write_runner(tmp_path / "r" / "h1h2.json", HAND)
    for out_dir in (tmp_path / "elsewhere" / "check", root, root.parent / "rawx" / "check", root / ".." / "check",
                    root / "a" / ".." / ".." / "check", tmp_path / "check"):
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == 3, out_dir
        assert_console(out, err, FALSE)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkout", "r"]
    assert list(root.parent.iterdir()) == [root] and list(root.iterdir()) == []
    monkeypatch.chdir(root)
    for i, out_dir in enumerate(("..", "../rawx", "sub/../../x")):  # relative, climbing out: refused
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == 3, out_dir
        assert_console(out, err, FALSE)
    assert list(root.parent.iterdir()) == [root] and list(root.iterdir()) == []
    assert hc.resolve_out_dir("h1h2-check/b") == (root / "h1h2-check" / "b").resolve()  # relative, under it
    code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", root / "h1h2-check" / "a",
                              "--raw-root", raw)
    assert code == 0
    assert_console(out, err, TRUE)
    assert [f.name for f in (root / "h1h2-check" / "a").iterdir()] == ["errors.txt"]


def test_results_raw_itself_is_refused_before_it_exists(hand_grid, tmp_path, capsys, monkeypatch):
    """results/raw/ itself is refused as --out-dir by the rule that the target lies strictly under it, not only by
    mkdir finding the folder there already: with the stand-in root not made yet, the root itself, or a path that
    resolves to it, gives the false line and makes nothing."""
    raw, _ = hand_grid
    root = tmp_path / "checkout" / "results" / "raw"
    monkeypatch.setattr(hc, "out_root", lambda: root)
    runner = write_runner(tmp_path / "r" / "h1h2.json", HAND)
    for out_dir in (root, root / "a" / ".."):
        assert hc.out_root() == root and not (tmp_path / "checkout").exists()
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == 3, out_dir
        assert_console(out, err, FALSE)
        assert not (tmp_path / "checkout").exists()  # nothing made: not the root, nor any folder above it
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r"]


@pytest.mark.parametrize("kind", ["junction", "symlink"])
def test_out_dir_through_a_link_out_of_results_raw_is_refused(hand_grid, tmp_path, capsys, monkeypatch, kind):
    """--out-dir is resolved with links followed: a link under the stand-in results/raw/ that points outside it (a
    directory junction, on Windows only; a directory symbolic link, wherever this process may make one) makes a path
    through it (and the link itself) a folder outside results/raw/, which gives the false line with nothing made at
    the link's target. A reading that follows no links (os.path.abspath) would make the folder there, through the
    link, and give the true line."""
    if kind == "junction" and sys.platform != "win32":
        pytest.skip("a directory junction is a Windows link")
    raw, _ = hand_grid
    root = tmp_path / "checkout" / "results" / "raw"
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(hc, "out_root", lambda: root)
    runner = write_runner(tmp_path / "r" / "h1h2.json", HAND)
    link = root / "link"
    if kind == "junction":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        try:
            os.symlink(outside, link, target_is_directory=True)
        except (OSError, NotImplementedError) as e:  # Windows without the symbolic-link privilege: WinError 1314
            pytest.skip(f"this process may not make a symbolic link ({type(e).__name__})")
    try:
        assert (link.is_junction() if kind == "junction" else link.is_symlink())
        assert link.resolve() == outside.resolve()
        assert Path(os.path.abspath(link / "check")).is_relative_to(root)  # under the root, read without links
        for out_dir in (link / "check", link / "a" / "b", link / "a" / ".." / "check", link):
            code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
            assert code == 3, out_dir
            assert_console(out, err, FALSE)
        assert list(outside.iterdir()) == []  # nothing made through the link
        assert [p.name for p in root.iterdir()] == ["link"]
    finally:  # the link only; its target stays
        if kind == "junction":
            os.rmdir(link)
        else:
            link.unlink()
    assert outside.is_dir() and list(outside.iterdir()) == []


@pytest.mark.parametrize("argv", [[], ["-h"], ["--help"], ["--runner-output", "x"], ["--out-dir", "y"],
                                  ["--runner-output", "x", "--out-dir", "y", "--bogus", "1"],
                                  ["--runner-out", "x", "--out-dir", "y"]])
def test_bad_arguments_print_only_the_false_line(tmp_path, capsys, monkeypatch, argv):
    """Every case is given a temporary --raw-root that does not exist, so none could fall back to the default (the
    checkout's real loop records) even if the parser accepted it."""
    monkeypatch.chdir(tmp_path)  # a relative --out-dir lands in the temporary folder
    no_raw = tmp_path / "no-raw-root"
    parsed = hc.parse_args(["--runner-output", "x", "--out-dir", "y", "--raw-root", str(no_raw)])
    assert Path(parsed.raw_root) == no_raw  # appended last, it is the root a parsed case would read
    code, out, err = run_main(capsys, *argv, "--raw-root", no_raw)
    assert code == 3
    assert_console(out, err, FALSE)
    assert list(tmp_path.iterdir()) == []  # nothing made


def test_default_raw_root_is_this_checkout(tmp_path, monkeypatch):
    """Derived from the file's location, not the working directory (path arithmetic only: nothing under results/ is
    opened here); so is the root --out-dir must lie under, this checkout's results/raw/."""
    monkeypatch.chdir(tmp_path)
    assert hc.default_raw_root() == REPO / "results" / "raw" / "loops"
    args = hc.parse_args(["--runner-output", "r.json", "--out-dir", "o"])
    assert Path(args.raw_root) == REPO / "results" / "raw" / "loops"
    assert REAL_OUT_ROOT() == REPO / "results" / "raw"


def _edit_records(d: Path, change) -> None:
    lines = (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    (d / "proposals.jsonl").write_text("".join(json.dumps(change(json.loads(x))) + "\n" for x in lines),
                                       encoding="utf-8")


def _edit_json(path: Path, **over) -> None:
    path.write_text(json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), **over)), encoding="utf-8")


def test_defects_in_a_true_grid_make_it_false(tmp_path, capsys, small_design):
    """One small grid whose verdict is true; then, one at a time and undone after, a defect that must make it false
    with the console unchanged: a sentinel string as a selected incumbent's V; a sentinel loop id in a selected
    loop's records; a loop not done; a selected loop whose spec's truncated_K_rule is not carry_forward (its fixed
    reason code in errors.txt); a luna loop missing; a TPE loop missing (its cell then lacks its partner). Each
    exception's text (which may name the sentinel) goes to errors.txt only. A selected loop's σ0 differing from its
    cell's others is no defect: the verdict stays true (an n = 2,000 loop's σ0 enters no point)."""
    raw = tmp_path / "raw"
    want = brute(build_grid(raw, random_plan(3), cells=small_design, control_specs=3))
    runner = write_runner(tmp_path / "r" / "h1h2.json", want)
    luna_dir = raw / hc.LUNA_RUN / "loops" / "main-pool-003-d4-n2000-F1-D1-K100-luna-flex"
    tpe_dir = raw / hc.TPE_RUN / "loops" / "main-pool-029-d1-n200-F1-D1-K100-c3t"
    away = tmp_path / "away"
    away.mkdir()
    runs = iter(range(100))

    def verdict(expect: str, needle: str | None = None) -> None:
        out_dir = tmp_path / f"o{next(runs)}"
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == (0 if expect == TRUE else 3)
        assert_console(out, err, expect)
        if needle is not None:
            assert needle in (out_dir / "errors.txt").read_text(encoding="utf-8")

    def keep(*paths):
        return {p: p.read_bytes() for p in paths}

    def restore(saved):
        for p, b in saved.items():
            p.write_bytes(b)

    verdict(TRUE)
    saved = keep(luna_dir / "proposals.jsonl")
    inc = json.loads((luna_dir / "loop.json").read_text(encoding="utf-8"))["final_incumbent"]
    _edit_records(luna_dir, lambda r: dict(r, V_ll=SENT) if r["a"] == inc else r)
    verdict(FALSE, SENT)
    restore(saved)
    verdict(TRUE)
    saved = keep(tpe_dir / "proposals.jsonl")
    _edit_records(tpe_dir, lambda r: dict(r, loop_id=SENT_ID))
    verdict(FALSE, "is not this loop's record")
    restore(saved)
    saved = keep(tpe_dir / "loop.json")
    _edit_json(tpe_dir / "loop.json", done=False, exit_reason="paused: api")
    verdict(FALSE, "not done")
    restore(saved)
    saved = keep(luna_dir / "loop.json")
    _edit_json(luna_dir / "loop.json", sigma0_ll=0.123)
    verdict(TRUE)
    restore(saved)
    for d, rule in ((tpe_dir, "exclude"), (luna_dir, "read_at_t_max")):
        saved = keep(d / "spec.json")
        _edit_json(d / "spec.json", truncated_K_rule=rule)
        verdict(FALSE, "reasons:\ntruncated_K_rule_not_carry_forward\nexception:\n")
        restore(saved)
    for d in (luna_dir, tpe_dir):
        d.rename(away / d.name)
        verdict(FALSE, "selection:")
        (away / d.name).rename(d)
    verdict(TRUE)


def _k_rule_bench(tmp_path: Path, capsys):
    """A small true grid with no decoys, for the K-rule tests below: its raw root; its first and last luna folders and
    its last TPE folder; ``errors(expect)``, which runs the command on it (each time into a new --out-dir), checks the
    console and returns errors.txt; ``bad_rule(d, rule)``, which runs it with folder ``d``'s spec giving ``rule`` (the
    spec still selected) and puts the spec back; and ``refused(text, d)``, whether errors.txt is the K rule's code
    with folder ``d``'s refusal as the exception."""
    raw = tmp_path / "raw"
    want = brute(build_grid(raw, random_plan(3), decoys=False, cells=SMALL_CELLS, control_specs=0))
    runner = write_runner(tmp_path / "r" / "h1h2.json", want)
    luna = sorted((raw / hc.LUNA_RUN / "loops").iterdir())
    first, last_luna, last_tpe = luna[0], luna[-1], sorted((raw / hc.TPE_RUN / "loops").iterdir())[-1]
    runs = iter(range(100))

    def errors(expect: str) -> str:
        out_dir = tmp_path / f"o{next(runs)}"
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == (0 if expect == TRUE else 3)
        assert_console(out, err, expect)
        return (out_dir / "errors.txt").read_text(encoding="utf-8")

    def bad_rule(d: Path, rule: str) -> str:
        saved = (d / "spec.json").read_bytes()
        _edit_json(d / "spec.json", truncated_K_rule=rule)
        keep = hc.is_luna if d.parent == first.parent else hc.is_tpe
        assert keep(json.loads((d / "spec.json").read_text(encoding="utf-8")))  # still selected
        text = errors(FALSE)
        (d / "spec.json").write_bytes(saved)
        return text

    def refused(text: str, d: Path) -> bool:
        return (text.startswith(K_RULE_TEXT) and text.count("reasons:") == 1
                and f"{d.parent.parent.name}/{d.name}: the spec's truncated_K_rule is not carry_forward" in text)

    return raw, first, last_luna, last_tpe, errors, bad_rule, refused


def test_the_K_rule_is_checked_on_every_selected_spec_first(tmp_path, capsys, small_design):
    """truncated_K_rule is checked on every selected spec of both runs before any loop's records are read and before
    any selection problem raises: a selected spec that gives another rule puts its fixed code in errors.txt (and its
    own refusal as the exception) even when a loop read before it is broken in another way (the first luna loop not
    done, with the bad rule in the TPE run or later in the luna run), a folder that sorts first in the luna run has
    no spec.json, a selected folder is not its spec's loop id (the bad rule on that folder itself, or in the other
    run), or one run has no loops folder (the bad rule in the other run, either way round). The verdict is false in
    every case, as with the other defect alone, whose errors.txt gives no code."""
    raw, first, last_luna, last_tpe, errors, bad_rule, refused_by_the_rule = _k_rule_bench(tmp_path, capsys)
    assert errors(TRUE) == HEADER + "verdict: true\n"
    saved = first.joinpath("loop.json").read_bytes()
    _edit_json(first / "loop.json", done=False, exit_reason="paused: api")
    alone = errors(FALSE)
    assert "not done" in alone and "reasons:" not in alone  # the other defect alone: false, with no code
    for d, rule in ((last_tpe, "exclude"), (last_luna, "read_at_t_max")):
        text = bad_rule(d, rule)
        assert refused_by_the_rule(text, d) and "not done" not in text, d.name
    first.joinpath("loop.json").write_bytes(saved)
    assert errors(TRUE) == HEADER + "verdict: true\n"
    no_spec = raw / hc.LUNA_RUN / "loops" / "main-aaa-no-spec"
    no_spec.mkdir()
    assert sorted(no_spec.parent.iterdir())[0] == no_spec
    alone = errors(FALSE)
    assert "spec.json unreadable" in alone and "reasons:" not in alone
    for d, rule in ((last_tpe, "read_at_t_max"), (last_luna, "exclude")):
        text = bad_rule(d, rule)
        assert refused_by_the_rule(text, d) and "spec.json unreadable" not in text, d.name
    no_spec.rmdir()
    assert errors(TRUE) == HEADER + "verdict: true\n"
    misnamed = first.rename(first.with_name("main-zzz-misnamed"))  # a selected folder, now not its spec's loop id
    alone = errors(FALSE)
    assert "is not the spec's loop id" in alone and "reasons:" not in alone
    for d, rule in ((misnamed, "exclude"), (last_tpe, "read_at_t_max")):  # kept, so its own rule is checked too
        text = bad_rule(d, rule)
        assert refused_by_the_rule(text, d) and "is not the spec's loop id" not in text, d.name
    misnamed.rename(first)
    assert errors(TRUE) == HEADER + "verdict: true\n"
    # one run with no loops folder (the luna run, then the TPE run), and the bad rule in the other run
    for loops, d, rule in ((first.parent, last_tpe, "exclude"), (last_tpe.parent, last_luna, "read_at_t_max")):
        away = loops.rename(loops.with_name("loops-away"))
        alone = errors(FALSE)
        assert "no loops folder" in alone and "reasons:" not in alone
        text = bad_rule(d, rule)
        assert refused_by_the_rule(text, d) and "no loops folder" not in text, d.name
        away.rename(loops)
    assert errors(TRUE) == HEADER + "verdict: true\n"


def test_no_exception_in_a_scan_hides_the_K_rule(tmp_path, capsys, small_design, monkeypatch):
    """A scan lets no exception out, so the K rule is still checked first on every selected spec: a spec.json nested
    too deeply to decode (a RecursionError, which is neither an OSError nor a ValueError), a loops folder that cannot
    be listed (a PermissionError), and a selected spec whose loop id cannot be made (a RecursionError) are each a
    selection problem, false with no code alone, and beside a selected spec giving another rule errors.txt gives the
    K rule's code with that spec's refusal (the folder whose loop id cannot be made is kept, so its own rule counts)."""
    raw, first, last_luna, last_tpe, errors, bad_rule, refused_by_the_rule = _k_rule_bench(tmp_path, capsys)
    assert errors(TRUE) == HEADER + "verdict: true\n"
    deep = raw / hc.TPE_RUN / "loops" / "main-aaa-deep"
    deep.mkdir()
    (deep / "spec.json").write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    alone = errors(FALSE)
    assert "spec.json unreadable (RecursionError)" in alone and "reasons:" not in alone
    for d, rule in ((last_luna, "exclude"), (last_tpe, "read_at_t_max")):
        text = bad_rule(d, rule)
        assert refused_by_the_rule(text, d) and "RecursionError" not in text, d.name
    shutil.rmtree(deep)
    assert errors(TRUE) == HEADER + "verdict: true\n"
    tpe_loops, real_iterdir = last_tpe.parent, Path.iterdir

    def iterdir(self):
        if self == tpe_loops:
            raise PermissionError(13, "Access is denied", str(self))
        return real_iterdir(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "iterdir", iterdir)
        alone = errors(FALSE)
        assert "cannot be listed (PermissionError)" in alone and "reasons:" not in alone
        text = bad_rule(last_luna, "exclude")
        assert refused_by_the_rule(text, last_luna) and "PermissionError" not in text
    assert errors(TRUE) == HEADER + "verdict: true\n"
    real_loop_id = hc.loop_id

    def loop_id(spec):
        if spec["proposer"]["kind"] == hc.TPE_KIND:
            raise RecursionError("maximum recursion depth exceeded while getting the str of an object")
        return real_loop_id(spec)

    with monkeypatch.context() as m:
        m.setattr(hc, "loop_id", loop_id)
        alone = errors(FALSE)
        assert "is not the spec's loop id" in alone and "reasons:" not in alone
        text = bad_rule(last_tpe, "read_at_t_max")
        assert refused_by_the_rule(text, last_tpe) and "RecursionError" not in text
    assert errors(TRUE) == HEADER + "verdict: true\n"


def test_sentinels_when_errors_txt_cannot_be_written(hand_grid, tmp_path, capsys, monkeypatch):
    raw, _ = hand_grid

    def refuse(path, text):
        raise OSError(f"{SENT} {SENT_ID} {SENT_NUM}: cannot write {path}")

    monkeypatch.setattr(hc, "write_errors", refuse)
    for values in (HAND, dict(HAND, h2_share=SENT_NUM)):  # would be true; and false
        runner = write_runner(tmp_path / "r" / "h1h2.json", values)
        out_dir = tmp_path / f"o{len(list(tmp_path.iterdir()))}"
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", out_dir, "--raw-root", raw)
        assert code == 3
        assert_console(out, err, FALSE)
        assert not (out_dir / "errors.txt").exists()


def test_a_warning_or_stray_output_makes_it_false(hand_grid, tmp_path, capsys, monkeypatch):
    """A warning raised while computing is an exception here (its text in errors.txt, as an exception's), and anything
    printed while computing stays off the console and out of errors.txt, which gets its fixed code only; either
    makes the line false."""
    raw, _ = hand_grid
    runner = write_runner(tmp_path / "r" / "h1h2.json", HAND)
    real = hc.compute_points

    def warns(root):
        import warnings
        warnings.warn(f"{SENT} {SENT_NUM}")
        return real(root)

    def prints(root):
        print(f"{SENT} {SENT_NUM}")
        print(SENT_ID, file=sys.stderr)
        return real(root)

    for i, fake in enumerate((warns, prints)):
        monkeypatch.setattr(hc, "compute_points", fake)
        code, out, err = run_main(capsys, "--runner-output", runner, "--out-dir", tmp_path / f"o{i}",
                                  "--raw-root", raw)
        assert code == 3
        assert_console(out, err, FALSE)
        text = (tmp_path / f"o{i}" / "errors.txt").read_text(encoding="utf-8")
        if fake is warns:
            assert SENT in text and "exception:" in text
        else:
            assert text == HEADER + "verdict: false\nreasons:\noutput_while_computing\n"


def test_errors_txt_reason_codes_are_fixed():
    """The reason codes beside a false line are fixed strings, none naming a pair, a value or definedness."""
    assert hc.REASONS == ("points_do_not_all_agree", "truncated_K_rule_not_carry_forward", "output_while_computing")
    for code in hc.REASONS:
        assert not any(s in code for s in ("h1", "h2", "tpe", "slope", "share", "undefined", "null", "none"))


def test_subprocess_console_and_exit_codes(hand_grid, tmp_path):
    """The command as the 285H runs it (``python -m analysis.h1h2_check``): one line on stdout, nothing on stderr,
    exit 0 or 3. It runs a byte copy of the module in a temporary checkout layout, so that the results/raw/ it
    derives from its own location is a temporary folder: a new --out-dir there gives true (which only that copy
    allows) or false; one outside it gives false with nothing made."""
    raw, _ = hand_grid
    co = tmp_path / "checkout"
    (co / "analysis").mkdir(parents=True)
    (co / "analysis" / "__init__.py").write_text("", encoding="utf-8")  # a regular package: found first, from cwd
    shutil.copyfile(REPO / "analysis" / "h1h2_check.py", co / "analysis" / "h1h2_check.py")
    under = co / "results" / "raw" / "h1h2-check"
    (co / "results" / "raw").mkdir(parents=True)
    cases = ((HAND, under / "t", 0, TRUE), (dict(HAND, h1_slope=HAND["h1_slope"] + 1e-8), under / "f", 3, FALSE),
             (HAND, tmp_path / "outside", 3, FALSE))
    for i, (values, out_dir, code, line) in enumerate(cases):
        runner = write_runner(tmp_path / f"r{i}" / "h1h2.json", values)
        p = subprocess.run([sys.executable, "-m", "analysis.h1h2_check", "--runner-output", str(runner),
                            "--out-dir", str(out_dir), "--raw-root", str(raw)],
                           cwd=co, capture_output=True, timeout=300)
        assert p.returncode == code
        assert p.stderr == b""
        assert p.stdout.decode("utf-8").splitlines() == [line] and p.stdout.endswith(b"\n")
    assert (under / "t" / "errors.txt").read_text(encoding="utf-8") == HEADER + "verdict: true\n"
    assert (under / "f" / "errors.txt").read_text(encoding="utf-8") == DISAGREE_TEXT
    assert not (tmp_path / "outside").exists()


# ------------------------------------------------------------------------------------ the design's refusals
def lv(instance: str, draw: int, n: int, *, sigma0: float = 0.5, T0: float = 0.6, VK: float = 0.6,
       TK: float = 0.58) -> hc.LoopValues:
    return hc.LoopValues(loop=f"{instance}-{draw}-{n}", instance=instance, draw=draw, n=n, V0=0.7, VK=VK, T0=T0,
                         TK=TK, sigma0=sigma0)


def design(instances=12, draws=10):
    cells = [(f"pool-{i:03d}", d) for i in range(instances) for d in range(draws)]
    luna = [lv(i, d, n) for n in (200, 2000, 20000) for i, d in cells]
    tpe = [lv(i, d, 200) for i, d in cells]
    return luna, tpe


def test_check_design_accepts_the_designed_grid():
    hc.check_design(*design())


def test_check_design_takes_each_loops_own_sigma0_and_T0():
    """The loops of a cell differing in σ0 or T_0 (by far, or by one ulp) is no reason for false: each loop's own is
    read."""
    luna, tpe = design()
    tpe = tpe[:-1] + [lv(*tpe[-1].cell, 200, sigma0=0.51)]
    luna = luna[:-1] + [lv(*luna[-1].cell, luna[-1].n, T0=0.61)]
    luna = [lv(*luna[0].cell, luna[0].n, T0=math.nextafter(0.6, 1.0), sigma0=math.nextafter(0.5, 0.0)), *luna[1:]]
    hc.check_design(luna, tpe)


@pytest.mark.parametrize("change", ["luna_missing", "tpe_missing", "luna_extra", "tpe_extra", "luna_duplicate",
                                    "tpe_duplicate", "partner_missing", "n_cells_differ", "not_a_product",
                                    "only_two_n"])
def test_check_design_refusals(change):
    luna, tpe = design()
    if change == "luna_missing":
        luna = luna[:-1]
    elif change == "tpe_missing":
        tpe = tpe[1:]
    elif change == "luna_extra":
        luna = luna + [lv("pool-099", 0, 200)]
    elif change == "tpe_extra":
        tpe = tpe + [lv("pool-099", 0, 200)]
    elif change == "luna_duplicate":
        luna = luna[:-1] + [luna[0]]
    elif change == "tpe_duplicate":
        tpe = tpe[:-1] + [tpe[0]]
    elif change == "partner_missing":  # 120 TPE loops, one in a cell luna does not have
        tpe = tpe[:-1] + [lv("pool-011", 10, 200)]
    elif change == "n_cells_differ":  # 360 luna loops, but n = 2,000 covers another cell
        luna = [x for x in luna if not (x.n == 2000 and x.cell == ("pool-000", 0))] + [lv("pool-000", 10, 2000)]
    elif change == "not_a_product":  # every side moves one cell to an eleventh draw
        luna = [x if x.cell != ("pool-000", 9) else lv("pool-000", 10, x.n) for x in luna]
        tpe = [x if x.cell != ("pool-000", 9) else lv("pool-000", 10, 200) for x in tpe]
    elif change == "only_two_n":  # 360 loops, but the third n is not one of H1's
        luna = [x for x in luna if x.n != 20000] + [lv(x.instance, x.draw, 500) for x in luna if x.n == 20000]
    with pytest.raises(hc.CheckError):
        hc.check_design(luna, tpe)




# --------------------------------------------------------------------------------------------- reading one loop
LUNA_SPEC = lambda **over: with_spec(config_specs("m2-f1-grid.json")[0], **over)  # noqa: E731
TPE_SPEC = lambda **over: with_spec(next(s for s in config_specs("m2-controls.json")  # noqa: E731
                                         if s["proposer"]["kind"] == "c3-tpe"), **over)


def one_loop(tmp_path, spec, V0, T0, steps, *, truncate=False, compact=False, sigma0=0.5):
    recs, info, ledger = gen_loop(spec, V0, T0, steps, truncate=truncate, sigma0=sigma0, validate=True)
    d = write_loop(tmp_path / "run", spec, recs, info, compact=compact)
    return d, recs, info, ledger


@pytest.mark.parametrize("compact", [False, True])
def test_one_luna_loop_by_hand(tmp_path, compact):
    """V_K is the incumbent's (not a better V that was blocked, failed its completion or was impure); T_K is the
    full-set T of the incumbent, through an accepted edit that made T worse."""
    steps = [("fail",), ("reject",), ("accept", 0.68, 0.59), ("blocked",), ("completion",), ("impure",),
             ("reject_near",), ("accept", 0.66, 0.605), ("accept", 0.65, 0.595), ("blocked",), ("reject_near",)]
    d, recs, info, _ = one_loop(tmp_path, LUNA_SPEC(), 0.70, 0.60, steps, compact=compact)
    assert info["exit_reason"] == "done" and info["K_reached"] == 100
    v = hc.loop_values(d)
    assert (v.V0, v.VK, v.T0) == (0.70, 0.65, 0.60)
    assert v.TK == pytest.approx(0.595, abs=1e-15)
    assert v.optimism == pytest.approx((0.70 - 0.65) - (0.60 - 0.595), abs=1e-15)
    assert v.optimism_su == pytest.approx(0.045 * math.sqrt(200) / 0.5, rel=1e-12)
    assert v.share_contrast_su == pytest.approx((0.5 * 0.05 - 0.005) * math.sqrt(200) / 0.5, rel=1e-12)


def test_one_tpe_loop_reads_the_chain_not_the_prefix_T(tmp_path):
    """Under near_delta an accepted edit that is not near δ logs its T_ll on the prefix rows; the full-set T is the
    parent's minus dT_full (PREREG §6.1, line 715)."""
    steps = [("accept", 0.69, 0.598), ("reject_near",), ("accept", 0.67, 0.590), ("completion",), ("fail",),
             ("accept", 0.665, 0.5925)]
    d, recs, info, _ = one_loop(tmp_path, TPE_SPEC(), 0.70, 0.60, steps)
    acc = [r for r in recs if r["accepted"] and r["a"] > 0]
    assert TPE_SPEC()["full_scoring"] == "near_delta"
    assert [r["T_rows"] == FULL for r in acc] == [False, False, True]  # two prefix T_ll, then a near-δ full one
    v = hc.loop_values(d)
    assert v.VK == 0.665 and v.TK == pytest.approx(0.5925, abs=1e-15)


def test_no_accepted_edit_and_carry_forward(tmp_path):
    d, *_ = one_loop(tmp_path / "a", LUNA_SPEC(), 0.70, 0.60, [("reject",), ("fail",), ("blocked",)])
    v = hc.loop_values(d)
    assert (v.VK, v.TK, v.optimism) == (0.70, 0.60, 0.0)
    d, recs, info, _ = one_loop(tmp_path / "b", LUNA_SPEC(), 0.70, 0.60,
                                [("accept", 0.69, 0.59), ("reject",), ("accept", 0.68, 0.585)], truncate=True)
    assert info["exit_reason"] == "truncated" and info["K_reached"] == 3 and info["attempts"] == 150
    v = hc.loop_values(d)
    assert (v.VK, v.TK) == (0.68, pytest.approx(0.585, abs=1e-15))


def test_read_at_K_rule():
    recs = [{"a": 0, "k": 0, "incumbent_after": 0}, {"a": 1, "k": 1, "incumbent_after": 1},
            {"a": 2, "k": 1, "incumbent_after": 1}, {"a": 3, "k": 2, "incumbent_after": 3},
            {"a": 4, "k": 3, "incumbent_after": 3}]
    cf = "carry_forward"
    assert hc.read_at_K(recs, 1, "done", cf, "x") == 1
    assert hc.read_at_K(recs, 2, "done", cf, "x") == 3
    assert hc.read_at_K(recs, 3, "done", cf, "x") == 3
    assert hc.read_at_K(recs, 100, "truncated", cf, "x") == 3  # carry-forward
    with pytest.raises(hc.CheckError):
        hc.read_at_K(recs, 100, "done", cf, "x")
    with pytest.raises(hc.CheckError):
        hc.read_at_K(recs, 100, "paused: api", cf, "x")
    for rule in ("exclude", "read_at_t_max", None):  # only carry_forward is read, even where no rule is needed
        for K, reason in ((3, "done"), (100, "truncated")):
            with pytest.raises(hc.CheckError) as e:
                hc.read_at_K(recs, K, reason, rule, "x")
            assert e.value.code == "truncated_K_rule_not_carry_forward"


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("rule", ["exclude", "read_at_t_max", "missing", None, "Carry_Forward", "carry-forward", 1])
def test_truncated_K_rule_must_be_carry_forward(tmp_path, rule, truncate):
    """A selected loop is read at K by its spec's own truncated_K_rule only when that is carry_forward (PREREG §9.4,
    line 1200; the committed M2 configs say so); any other rule, or none, raises with the fixed reason code, whether
    the loop was truncated or not."""
    spec = LUNA_SPEC()
    assert spec["truncated_K_rule"] == "carry_forward"
    d, _, info, _ = one_loop(tmp_path, spec, 0.70, 0.60, [("accept", 0.68, 0.59)], truncate=truncate)
    assert info["truncated"] is truncate
    assert hc.loop_values(d).VK == 0.68
    other = {k: v for k, v in spec.items() if k != "truncated_K_rule"}
    if rule != "missing":
        other["truncated_K_rule"] = rule
    (d / "spec.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(hc.CheckError) as e:
        hc.loop_values(d)
    assert e.value.code == hc.REASON_K_RULE == "truncated_K_rule_not_carry_forward"


def test_committed_lines_only(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_bytes(b'{"a": 0}\n{"a": 1}\n{"a": 2, "torn')
    assert hc.read_committed_jsonl(p) == [{"a": 0}, {"a": 1}]
    p.write_bytes(b'{"a": 0}\nnot json\n')
    with pytest.raises(hc.CheckError):
        hc.read_committed_jsonl(p)
    p.write_bytes(b'{"a": 0}\n[1, 2]\n')
    with pytest.raises(hc.CheckError):
        hc.read_committed_jsonl(p)


def _rewrite(d: Path, change) -> None:
    recs = hc.read_committed_jsonl(d / "proposals.jsonl")
    recs = change(recs)
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


@pytest.mark.parametrize("damage", ["index0_kind", "parent", "incumbent_after", "accepted_failed", "k_jump",
                                    "a_gap", "chain_T", "dT_full_missing", "V_string", "loop_json_K",
                                    "loop_json_final", "loop_json_T0", "sigma0", "not_done", "exit_reason",
                                    "folder_name", "other_loop", "done_below_K"])
def test_loop_damage_raises(tmp_path, damage):
    steps = [("accept", 0.68, 0.59), ("reject",), ("accept", 0.66, 0.58), ("fail",)]
    d, recs, info, _ = one_loop(tmp_path, LUNA_SPEC(), 0.70, 0.60, steps)
    acc = [r["a"] for r in recs if r["accepted"] and r["a"] > 0]

    def at(a, **f):
        return lambda rs: [dict(r, **f) if r["a"] == a else r for r in rs]

    def loop_json(**f):
        (d / "loop.json").write_text(json.dumps(dict(info, **f)), encoding="utf-8")

    if damage == "index0_kind":
        _rewrite(d, at(0, proposer_kind="c2-base"))
    elif damage == "parent":
        _rewrite(d, at(acc[1], parent_attempt=0))
    elif damage == "incumbent_after":
        _rewrite(d, at(acc[1] + 1, incumbent_after=acc[0]))
    elif damage == "accepted_failed":
        _rewrite(d, at(acc[1], status="failed"))
    elif damage == "k_jump":
        _rewrite(d, at(5, k=recs[5]["k"] + 2))
    elif damage == "a_gap":
        _rewrite(d, lambda rs: rs[:3] + rs[4:])
    elif damage == "chain_T":  # a full-set T_ll that the chained T contradicts
        _rewrite(d, at(acc[1], T_ll=0.5))
    elif damage == "dT_full_missing":
        _rewrite(d, at(acc[1], dT_full=None))
    elif damage == "V_string":
        _rewrite(d, at(acc[1], V_ll=SENT))
    elif damage == "loop_json_K":
        loop_json(K_reached=99)
    elif damage == "loop_json_final":
        loop_json(final_incumbent=acc[0])
    elif damage == "loop_json_T0":
        loop_json(T_0=0.61)
    elif damage == "sigma0":
        loop_json(sigma0_ll=0.0)
    elif damage == "not_done":
        loop_json(done=False, exit_reason="paused: api")
    elif damage == "exit_reason":
        loop_json(exit_reason="stopped by request")
    elif damage == "folder_name":
        d = d.rename(d.with_name(SENT_ID))
    elif damage == "other_loop":
        _rewrite(d, at(3, loop_id=SENT_ID))
    elif damage == "done_below_K":
        _rewrite(d, lambda rs: rs[:-1])
        loop_json(K_reached=recs[-2]["k"], final_incumbent=recs[-2]["incumbent_after"],
                  attempts=info["attempts"] - 1)
    if damage == "folder_name":
        with pytest.raises(hc.CheckError):
            hc.select(tmp_path, "run", hc.is_luna)
        return
    with pytest.raises(hc.CheckError):
        hc.loop_values(d)


def test_a_folder_without_a_spec_cannot_be_classified(tmp_path):
    (tmp_path / "run" / "loops" / "main-pool-000-d0-n200-F1-D1-K100-luna-flex").mkdir(parents=True)
    with pytest.raises(hc.CheckError):
        hc.select(tmp_path, "run", hc.is_luna)
    with pytest.raises(hc.CheckError):
        hc.select(tmp_path, "absent", hc.is_luna)


def test_the_module_imports_no_runner_or_frozen_analysis_code():
    """Independence: the check imports nothing from the runner, the frozen analysis files or the harness."""
    import ast

    tree = ast.parse((REPO / "analysis" / "h1h2_check.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert names <= {"__future__", "argparse", "contextlib", "io", "json", "math", "sys", "traceback", "warnings",
                     "dataclasses", "pathlib"}, names
