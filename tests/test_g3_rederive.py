"""analysis/g3_rederive.py: G3's independent re-derivation, on committed synthetic fixtures only, in temporary folders.

The fixtures (one module-scoped world under pytest's tmp_path_factory), shaped as the interface's section 15 says A11's
dry run is (15.1 items 1, 2, 10, 11, 13, 14; one B for the runner, the members and both exports):
- harness-shaped loop folders written field by field from per-loop ledgers: the luna F1 grid and the real-data greedy
  loops (specs from the committed ``harness/configs/m2-f1-grid.json`` and ``m3-real-greedy.json``, with per-attempt
  arrays, and on real data the δ fields ``real.delta`` gives, so that ``gates.evaluate`` reads them), and minimal specs
  for C3-TPE, C2 (index 0 ``c2-base``), F0, the K = 300 loops, the two online gated arms and the real-data online
  loops; a started pending loop and a never-started one listed in ``not_done``, an excluded loop, a stray folder that
  the run's committed ``partition.json`` leaves out, a K = 300 loop without ``dT_full`` (member 2 leaves it out) and an
  online loop with no resolved edit;
- the SCM and real exports made by ``gates.evaluate.run`` on those records and copied gate result files, under the
  amended PREREG with the git check off;
- a run-id list, a real-evaluation file, a top 2, an H1/H2 module file and the runner's ``inputs.json``.

Expected values come from the ledgers (never through the module's reader) and from plainer restatements here: a
hand-written loop over ``numpy.random.default_rng`` with the CRC-32 parts, per-replicate Python loops, a hand τ-b.
No runner code is used or compared; another session compares the two later.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import g3_rederive as gr
from analysis import h1h2_check as g2
from gates import evaluate as gev
from gates.scores import GateSettings
from harness import config, rules
from real import delta as rdelta

REPO = Path(__file__).resolve().parent.parent
RUN = "dry-g3-test"  # the runner's (and the H1/H2 module's) run id in the fixtures
B = 199  # A11's one B (15.1 item 2): the runner's, the members' (the smaller of B and 2,000) and both exports'
B_ROWS = B_MEM = B_SCM = B_REAL = B
HEADROOM = 0.0004  # the real loops' pinned δ headroom term
H1_POINTS_TEST = 41
DELTA = 0.0005
FULL = 1_000_000
NS = (200, 2000, 20000)
DRAWS = (0, 1)
LUNA = {"label": "luna-flex", "kind": "llm", "model": "gpt-6-luna"}


@pytest.fixture(autouse=True)
def _out_root_is_temporary(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "out_root", lambda: tmp_path / "g3-rederive")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return path


# ============================================================================================= the hand draws
def hand_mult(labels, B, parts) -> np.ndarray:
    """Interface 6.1-6.2 restated with plain loops."""
    g = np.random.default_rng(np.random.SeedSequence([20261016] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]))
    order = []
    for x in labels:
        if x not in order:
            order.append(x)
    members = {x: [j for j, y in enumerate(labels) if y == x] for x in order}
    W = [[0.0] * len(labels) for _ in range(B)]
    for b in range(B):
        picks = order if len(order) == 1 else [order[int(k)] for k in g.integers(0, len(order), len(order))]
        for x in picks:
            us = members[x]
            for k in g.integers(0, len(us), len(us)):
                W[b][us[int(k)]] += 1.0
    return np.array(W)


def hand_units(keys, insts):
    order, inst = [], []
    for k, i in zip(keys, insts):
        if k not in order:
            order.append(k)
            inst.append(i)
    return [order.index(k) for k in keys], inst


def hand_wmean(w, v) -> float:
    s = sum(w)
    return sum(a * b for a, b in zip(w, v)) / s if s > 0 else math.nan


# ================================================================================================ the ledgers
@dataclass
class Ledger:
    run: str
    spec: dict
    lid: str
    V: list
    T: list
    inc_after: list
    sigma0: float
    m: int
    done: bool  # exit "done" (else "truncated")
    recs: list
    finished: bool = True  # loop.json done

    @property
    def key(self) -> str:
        return f"{self.run}/{self.lid}"

    def at(self, K: int) -> dict:
        inc = self.inc_after[K] if K <= self.m else self.inc_after[self.m]
        s = self.spec
        return {"namespace": s["namespace"], "instance": s["instance_id"], "draw": s["draw"], "n": s["n_val"],
                "V0": self.V[0], "VK": self.V[inc], "T0": self.T[0], "TK": self.T[inc], "sigma0": self.sigma0,
                "truncated": K > self.m}


def derived(r: dict) -> SimpleNamespace:
    su = r["sigma0"] / math.sqrt(r["n"])
    vg, tg = r["V0"] - r["VK"], r["T0"] - r["TK"]
    return SimpleNamespace(**r, su=su, vgain=vg, tgain=tg, O=vg - tg, O_SU=(vg - tg) / su, tgain_SU=tg / su,
                           share=0.5 * vg / su - tg / su, cell=(r["namespace"], r["instance"], r["draw"]),
                           cell4=(r["namespace"], r["instance"], r["draw"], r["n"]))


def plain_rows(ledgers, K: int = 100, n: int | None = None) -> list:
    rows = [derived(lg.at(K)) for lg in ledgers if n is None or lg.spec["n_val"] == n]
    return sorted(rows, key=lambda r: (str(r.namespace), str(r.instance), int(r.draw), int(r.n)))


def _save(d: Path, a: int, v, err, tr) -> str:
    rel = f"a{a:04d}/arrays.npz"
    (d / rel).parent.mkdir(parents=True, exist_ok=True)
    np.savez(d / rel, v_ll=v, v_err=err, tr_ll=tr)
    return rel


def write_loop(raw: Path, run: str, spec: dict, rng, *, m: int, done: bool, index0_kind: str = "starter",
               arrays: bool = False, gate_reject: float = 0.0, resolved: bool = True, drop_dT_full: bool = False,
               scale: float = 0.002, sigma0: float = 0.6, finished: bool = True, real_pool: int | None = None
               ) -> Ledger:
    """``real_pool``: a fully scored real-data loop's test pool (its T rows), whose edits carry ``real.delta``'s δ
    fields on the loop's headroom term and the label they give."""
    n = spec["n_val"]
    rows_T = FULL if real_pool is None else real_pool
    lid = g2.loop_id(spec)
    d = raw / run / "loops" / lid
    d.mkdir(parents=True)
    of = 0.03 / math.sqrt(n)
    kind = (spec.get("proposer") or {}).get("kind", "llm")
    if arrays:
        v = 0.6 + 0.25 * rng.standard_normal(n)
        err = (rng.random(n) < 0.3).astype(np.float64)
        tr = 0.5 + 0.2 * rng.standard_normal(n)
        path0 = _save(d, 0, v, err, tr)
        V0, inc_arr = float(v.mean()), (v, err, tr)
    else:
        path0, V0, inc_arr = None, 0.6 + 0.01 * rng.random(), None
    T0 = 0.64 + 0.01 * rng.random()
    recs = [{"a": 0, "t": 0, "k": 0, "proposer_kind": index0_kind, "status": "valid", "accepted": True,
             "parent_attempt": None, "incumbent_after": 0, "loop_id": lid, "n_val": n, "V_ll": V0, "T_ll": T0,
             "T_rows": rows_T, "arrays_path": path0, "label": None, "label_status": None}]
    V, T, inc_after = [V0], [T0], [0]
    inc, incV, incT = 0, V0, T0
    for a in range(1, m + 1):
        target = scale * (rng.standard_normal() + 0.3)
        if arrays:
            pv, perr, ptr = inc_arr
            z = 0.05 * rng.standard_normal(n)
            cv = pv - (target + z - z.mean())
            flip = rng.random(n) < 0.05
            cerr = np.where(flip, 1.0 - perr, perr)
            ctr = ptr - (target + 0.003 + 0.01 * rng.standard_normal(n))
            path = _save(d, a, cv, cerr, ctr)
            dV, Va, sd = float((pv - cv).mean()), float(cv.mean()), float((pv - cv).std(ddof=1))
        else:
            path, dV, sd = None, float(target), 0.05
            Va = incV - dV
        dT = dV - abs(of * (1 + 0.5 * rng.standard_normal()))
        acc = bool(dV > 0 and not (rng.random() < gate_reject))
        Ta = incT - dT
        rec = {"a": a, "t": a, "k": a, "proposer_kind": kind, "status": "valid", "accepted": acc,
               "parent_attempt": inc, "incumbent_after": a if acc else inc, "loop_id": lid, "n_val": n, "V_ll": Va,
               "T_ll": Ta, "T_rows": rows_T, "dV": dV, "sd_dV": sd, "dT_ll": dT,
               "dT_full": None if (drop_dT_full and acc) else dT, "label": bool(dT > DELTA) if resolved else None,
               "label_status": "resolved" if resolved else "pending", "arrays_path": path}
        if real_pool is not None and resolved:  # PREREG §5.11's δ_real on the whole pool (a fully scored loop)
            se = 0.0002 + 0.0001 * float(rng.random())
            want = rdelta.delta_real(spec["delta_headroom"], se)
            rec.update({k: want[k] for k in ("delta_headroom", "delta_se", "delta", "delta_binding")},
                       se_dT_ll=se, label_rows=real_pool, label=rules.label(dT, want["delta"]),
                       near_delta=rules.near_delta(dT, want["delta"], se, rdelta.NEAR_DELTA_SE_MULT))
        recs.append(rec)
        if acc:
            inc, incV, incT = a, Va, Ta
            if arrays:
                inc_arr = (cv, cerr, ctr)
        V.append(Va)
        T.append(Ta)
        inc_after.append(inc)
    write_json(d / "spec.json", spec)
    (d / "proposals.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in recs).encode("utf-8"))
    if finished:
        write_json(d / "loop.json", {"loop_id": lid, "exit_reason": "done" if done else "truncated", "done": True,
                                     "truncated": not done, "K_reached": m, "attempts": m, "valid": m,
                                     "final_incumbent": inc, "sigma0_ll": sigma0, "T_0": T0})
    else:
        write_json(d / "loop.json", {"loop_id": lid, "exit_reason": "paused", "done": False, "truncated": False,
                                     "K_reached": m, "final_incumbent": inc, "sigma0_ll": sigma0, "T_0": T0})
    return Ledger(run, spec, lid, V, T, inc_after, sigma0, m, done, recs, finished)


def mini_spec(namespace, instance, draw, n, arm, K, proposer, full_scoring="all", **extra) -> dict:
    return {"namespace": namespace, "instance_id": instance, "draw": draw, "n_val": n, "arm": arm, "disclosure": "D1",
            "K": K, "proposer": dict(proposer), "truncated_K_rule": "carry_forward", "full_scoring": full_scoring,
            **extra}


def grid_specs() -> dict:
    cfg = config.parse_config(json.loads((REPO / "harness" / "configs" / "m2-f1-grid.json").read_text("utf-8")))
    return {(s.instance_id, s.draw, s.n_val): s.to_json() for s in cfg.loops}


def real_specs() -> dict:
    """The committed real greedy grid's specs on the fully scored datasets (pool = prefix rows), the pinned δ headroom
    term filled in."""
    cfg = config.parse_config(json.loads((REPO / "harness" / "configs" / "m3-real-greedy.json").read_text("utf-8")))
    return {(s.instance_id, s.draw, s.n_val): {**s.to_json(), "delta_headroom": HEADROOM} for s in cfg.loops
            if s.full_scoring == "all" and s.prefix_rows <= 200_000}


def selection(runs, *, namespace="main", arm="F1", K=100, proposer=None, n=(200,), expected, not_done=(),
              spec_fields=None, partner=None) -> dict:
    return {"runs": list(runs), "namespace": namespace, "arm": arm, "disclosure": "D1", "K": K,
            "proposer": proposer, "n": list(n), "instances": None, "draws": None, "spec_fields": spec_fields or {},
            "expected_loops": expected, "partner": partner, "not_done": list(not_done)}


# ================================================================================================ the world
@dataclass
class TheWorld:
    root: Path
    argv: list
    ledgers: dict  # selection name -> list[Ledger] (done loops only)
    w: object  # gr.World
    tests: dict
    members: dict
    rows: list
    member_rows: list
    paths: dict


def gate_rows(edits, gates, rng) -> list[dict]:
    out = []
    for g in gates:
        for lid, a, label in edits:
            score = float(label) * 0.6 + float(rng.random())
            out.append({"gate": g, "loop_id": lid, "a": int(a), "score": score, "accept": bool(score > 0.7),
                        "extra_fits": 3.0, "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": 1.0})
    return out


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))
    return path


def build_world(root: Path) -> TheWorld:
    rng = np.random.default_rng(20261125)
    raw = root / "raw"
    specs = grid_specs()
    insts = sorted({k[0] for k in specs})[:3]
    led: dict = {k: [] for k in ("luna", "tpe", "c2", "f0", "k300", "online_rank1", "online_rank2", "real_greedy",
                                 "real_online_rank1", "real_online_rank2")}
    for i in insts:
        for dr in DRAWS:
            for n in NS:
                led["luna"].append(write_loop(raw, "m2-f1-grid", specs[(i, dr, n)], rng, m=100 if n == 200 else 8,
                                              done=n == 200, arrays=True))
            led["tpe"].append(write_loop(raw, "m2-controls", mini_spec("main", i, dr, 200, "F1", 100,
                                                                       {"label": "c3-tpe", "kind": "c3-tpe"}),
                                         rng, m=12, done=False))
            led["c2"].append(write_loop(raw, "m2-controls", mini_spec("main", i, dr, 200, "F1", 100,
                                                                      {"label": "c2", "kind": "c2"}),
                                        rng, m=12, done=False, index0_kind="c2-base"))
            if (i, dr) != (insts[2], 1):  # F0 lacks one of F1's cells
                led["f0"].append(write_loop(raw, "m2-f0f3", mini_spec("main", i, dr, 200, "F0", 100, LUNA,
                                                                      accept_predict_headroom=0.8),
                                            rng, m=12, done=False))
    TPE, C2 = {"label": "c3-tpe", "kind": "c3-tpe"}, {"label": "c2", "kind": "c2"}
    pending = write_loop(raw, "m2-controls", mini_spec("main", insts[0], 2, 200, "F1", 100, TPE), rng, m=5,
                         done=False, finished=False)
    never_started = "m2-controls/" + g2.loop_id(mini_spec("main", insts[1], 3, 200, "F1", 100, TPE))
    excluded = write_loop(raw, "m2-controls", mini_spec("main", insts[1], 2, 200, "F1", 100, C2), rng, m=5,
                          done=False, index0_kind="c2-base")
    stray = write_loop(raw, "m2-controls", mini_spec("main", insts[2], 4, 200, "F1", 100, TPE), rng, m=5,
                       done=False)  # not in the run's partition.json: never read when the partition is there
    partition = sorted(lg.lid for lg in led["tpe"] + led["c2"] + [pending, excluded]) + \
        [never_started.split("/", 1)[1]]
    write_json(root / "committed" / "m2-controls" / "partition.json", {"config_sha256": "0" * 64,
                                                                     "loops": partition, "evaluator": "sandbox"})
    for i in insts[:2]:
        for dr in DRAWS:
            unusable = (i, dr) == (insts[1], 1)
            led["k300"].append(write_loop(raw, "m2-k300", mini_spec("main", i, dr, 200, "F1", 300, LUNA,
                                                                    full_scoring="near_delta" if unusable else "all"),
                                          rng, m=40, done=False, drop_dT_full=unusable))
            for n in (200, 2000):
                for sel, arm in (("online_rank1", "F1-fresh-seed"), ("online_rank2", "F1-train-cv")):
                    led[sel].append(write_loop(raw, "m3-online-confirmation", mini_spec("main", i, dr, n, arm, 100,
                                                                                        LUNA),
                                               rng, m=12, done=False, gate_reject=0.3,
                                               resolved=not (sel == "online_rank1" and (i, dr, n) ==
                                                             (insts[0], 0, 200))))
    rspecs = real_specs()
    datasets = sorted({k[0] for k in rspecs})[:2]
    for ds in datasets:
        for dr in DRAWS:
            for n in (200, 2000):
                spec = rspecs[(ds, dr, n)]
                led["real_greedy"].append(write_loop(raw, "m3-real-greedy", spec, rng, m=100 if n == 200 else 30,
                                                     done=n == 200, arrays=True, real_pool=spec["prefix_rows"]))
            for sel, arm in (("real_online_rank1", "F1-fresh-seed"), ("real_online_rank2", "F1-train-cv")):
                led[sel].append(write_loop(raw, "m3-real-online", mini_spec("real", ds, dr, 200, arm, 100, LUNA),
                                           rng, m=12, done=False, gate_reject=0.3))
    # the SCM side's gate result copies, then the SCM export from the grid's records
    edits = [(lg.lid, r["a"], r["label"]) for lg in led["luna"] for r in lg.recs if r["a"] > 0 and r["accepted"]]
    cp = root / "copies"
    copies = {"m2-judge/results.jsonl": write_jsonl(cp / "m2-judge" / "results.jsonl",
                                                    gate_rows(edits, ["llm_judge"], rng)),
              "m2-occam/results.jsonl": write_jsonl(cp / "m2-occam" / "results.jsonl",
                                                    gate_rows(edits, ["occam_B32", "fresh_agent_recovery"], rng)),
              "m2-occam/decisions.jsonl": write_jsonl(cp / "m2-occam" / "decisions.jsonl", [{"decision": 1}]),
              "m2-fresh-seed/results.jsonl": write_jsonl(cp / "m2-fresh-seed" / "results.jsonl",
                                                         gate_rows(edits, ["fresh_seed"], rng)),
              "m2-train-cv/results.jsonl": write_jsonl(cp / "m2-train-cv" / "results.jsonl",
                                                       gate_rows(edits, ["train_cv"], rng))}
    prereg = sha(REPO / "PREREG.md")
    assert prereg == gr.PREREG_AMENDED  # the checkout's PREREG.md is the amended version the rebuild names
    # 15.1 item 11: ordinary evaluator runs on records, the namespace's default settings with bootstrap and
    # primary_bootstrap = B, under the amended PREREG with the git check off
    scm_out, scm_rep = root / "eval-scm" / "out", root / "eval-scm" / "replicates"
    gev.run("m2-eval-scm", synthetic=False, input_runs=["m2-f1-grid"], prereg_version=prereg, raw_root=raw,
            gate_results=[copies[k] for k in copies if k.endswith("/results.jsonl")], out=scm_out, check_git=False,
            settings=gev.EvalSettings(bootstrap=B_SCM, primary_bootstrap=B_SCM, seed_namespace="scm"),
            replicates_dir=scm_rep)
    redits = [(lg.lid, r["a"], r["label"]) for lg in led["real_greedy"] for r in lg.recs
              if r["a"] > 0 and r["accepted"]]
    rjudge = write_jsonl(cp / "m3-real-judge" / "results.jsonl", gate_rows(redits, ["llm_judge"], rng))
    real_out, real_rep = root / "eval-real" / "out", root / "eval-real" / "replicates"
    gev.run("m3-eval-real", synthetic=False, input_runs=["m3-real-greedy"], prereg_version=prereg, raw_root=raw,
            gate_results=[rjudge], out=real_out, check_git=False,
            settings=gev.EvalSettings(bootstrap=B_REAL, primary_bootstrap=B_REAL, seed_namespace="real"),
            replicates_dir=real_rep)
    # the run-id list, the real-evaluation file, the top 2, the H1/H2 module file
    sels = {"luna": selection(["m2-f1-grid"], proposer=LUNA, n=NS, expected=18),
            "tpe": selection(["m2-controls"], proposer={"kind": "c3-tpe"}, expected=8,  # 6 done, 1 pending, 1 unstarted
                             not_done=[{"loop": pending.key, "state": "pending", "why": "fixture"},
                                       {"loop": never_started, "state": "pending", "why": "fixture"}]),
            "c2": selection(["m2-controls"], proposer={"kind": "c2"}, expected=6),
            "f0": selection(["m2-f0f3"], arm="F0", proposer=LUNA, expected=5,
                            spec_fields={"accept_predict_headroom": 0.8}),
            "k300": selection(["m2-k300"], K=300, proposer=LUNA, expected=4),
            "online_rank1": selection(["m3-online-confirmation"], arm="F1-fresh-seed", proposer=LUNA, n=(200, 2000),
                                      expected=8, partner="luna"),
            "online_rank2": selection(["m3-online-confirmation"], arm="F1-train-cv", proposer=LUNA, n=(200, 2000),
                                      expected=8, partner="luna"),
            "real_greedy": selection(["m3-real-greedy"], namespace="real", proposer=LUNA, n=(200, 2000), expected=8),
            "real_online_rank1": selection(["m3-real-online"], namespace="real", arm="F1-fresh-seed", proposer=LUNA,
                                           expected=4, partner="real_greedy"),
            "real_online_rank2": selection(["m3-real-online"], namespace="real", arm="F1-train-cv", proposer=LUNA,
                                           expected=4, partner="real_greedy")}
    runlist = {"format": gr.FORMAT_RUNLIST, "prereg_sha256": prereg,
               "b6": {"scm_evaluation_run_id": "m2-eval-scm", "input_runs": ["m2-f1-grid"],
                      "design_config": "harness/configs/m2-f1-grid.json", "loop_list_sha256": "0" * 64,
                      "gate_runs": {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed",
                                    "m2-train-cv": "train-cv"},
                      "copies": {k: sha(p) for k, p in copies.items()}},
               "selections": sels, "replacements": [], "excluded": [excluded.key], "vprime_real_exclusions": [],
               "gated_arms": ["F1-fresh-seed", "F1-train-cv"], "descriptive_runs": []}
    paths = {"runlist": write_json(root / "runlist.json", runlist)}
    paths["real_eval"] = write_json(root / "real_eval.json", {
        "format": gr.FORMAT_REAL_EVAL, "runlist_sha256": sha(paths["runlist"]), "run_id": "m3-eval-real",
        "input_runs": ["m3-real-greedy"], "design_config": "harness/configs/m3-real-greedy.json",
        "gate_results": "judge-only", "copies": {"m3-real-judge/results.jsonl": sha(rjudge)}, "not_complete": []})
    order = [{"gate": g, "rank": r} for g, r in (("fresh_seed", 1), ("llm_judge", 2), ("split_validation", 3),
                                                 ("train_cv", 4), ("thresholdout", 5), ("reuse_sign", 6),
                                                 ("bonferroni_mcnemar", 7), ("fresh_agent_recovery", 8),
                                                 ("occam_B32", None), ("effect_size_k1", None))]
    fingerprint = hashlib.sha256(json.dumps(json.loads((scm_rep / "replicates.json").read_text("utf-8")),
                                            sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                                 .encode("utf-8")).hexdigest()  # 15.1 item 10, restated
    paths["top2"] = write_json(root / "top2.json", {"order": order, "top2": ["fresh_seed", "llm_judge"],
                                                    "export": fingerprint, "run_id": "m2-eval-scm",
                                                    "prereg_sha256": prereg})
    # the ledgers draw every loop alike (no instance or draw effect), so the module file reports both SDs at their
    # boundary (15.1 item 13's names) and the reference model leaves both out (interface section 10)
    paths["h1h2"] = write_json(root / "h1h2_g3.json", {
        "format": gr.FORMAT_H1H2, "run_id": RUN, "synthetic": True, "B": B_ROWS,
        "readings": {"primary": {"tests": {
            "h1_slope": {"bootstrap": {"replicates": [0.0] * B_ROWS}, "mixed": {"status": "fitted", "diagnostics": {
                "a": 0.5, "b": -0.9, "sigma": [2.0], "sd_instance": 0.0, "sd_draw": 0.0,
                "at_boundary": ["log_sd_instance", "log_sd_draw"], "held_flat": []}}},
            "h2_share": {"bootstrap": {"replicates": [0.0] * B_ROWS}},
            "tpe_contrast": {"bootstrap": {"replicates": [0.0] * B_ROWS}}}}}})
    # provisional runner files (B only), the world, this program's own results, then the runner files from them
    paths["g3"] = write_json(root / "g3.json", {"format": gr.FORMAT_G3, "run_id": RUN})
    paths["inputs"] = write_json(root / "inputs.json", {"B": {"primary_tests": B_ROWS, "members_1_4_8_17": B_MEM}})
    argv = ["--run-id", "dry-rederive-1", "--runlist", str(paths["runlist"]), "--runlist-sha256", sha(paths["runlist"]),
            "--real-eval", str(paths["real_eval"]), "--real-eval-sha256", sha(paths["real_eval"]),
            "--top2", str(paths["top2"]), "--top2-sha256", sha(paths["top2"]),
            "--scm-eval-out", str(scm_out), "--scm-replicates", str(scm_rep), "--real-eval-out", str(real_out),
            "--real-replicates", str(real_rep), "--runner-output", str(paths["g3"]),
            "--runner-inputs", str(paths["inputs"]), "--h1h2-output", str(paths["h1h2"]), "--raw-root", str(raw),
            "--committed-root", str(root / "committed"), "--copies-root", str(cp)]
    w = gr.load_world(gr.parse_args(argv))
    tests = {n: gr.compute_test(w, n, h1_points=H1_POINTS_TEST) for n in gr.FAMILY}
    # the H1/H2 file's three primary replicate arrays are compared element by element (the review's point 3): the
    # module file carries this program's arrays; the world takes the rewritten file and its sha256, as load_world
    # reads them (a fresh load_world would drop the export tables the tests above built)
    h1h2 = json.loads(paths["h1h2"].read_text("utf-8"))
    for n in gr.H1H2_TESTS:
        h1h2["readings"]["primary"]["tests"][n]["bootstrap"]["replicates"] = [
            None if math.isnan(v) else float(v) for v in tests[n].boot.reps]
    write_json(paths["h1h2"], h1h2)
    w.h1h2, w.shas["h1h2"] = json.loads(paths["h1h2"].read_bytes().decode("utf-8")), sha(paths["h1h2"])
    members = {m: gr.compute_member(w, m) for m in gr.MEMBERS}
    rows, _, _ = gr.my_test_rows(tests)
    member_rows = gr.my_member_rows(members)
    write_json(paths["g3"], gr.runner_document(RUN, rows, member_rows))
    write_json(paths["inputs"], {"experiment": "g3", "run_id": RUN, "synthetic": True, **gr.inputs_view(w)})
    w.g3, w.inputs = (json.loads(paths[k].read_text("utf-8")) for k in ("g3", "inputs"))  # the final runner files
    wd = TheWorld(root, argv, led, w, tests, members, rows, member_rows, paths)
    wd.extra = {"stray": stray, "pending": pending, "never_started": never_started, "fingerprint": fingerprint}
    return wd


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> TheWorld:
    return build_world(tmp_path_factory.mktemp("g3world"))


def argv_with(wd: TheWorld, **over) -> list:
    a = list(wd.argv)
    for k, v in over.items():
        flag = "--" + k.replace("_", "-")
        a[a.index(flag) + 1] = str(v)
    return a


# ============================================================================================== draws
def test_multiplicities_equal_a_hand_loop_one_instance_by_loop():
    labels = ["i0"] * 5
    W = gr.multiplicities(labels, 50, gr.generator(("inference", "h2-share")))
    assert np.array_equal(W, hand_mult(labels, 50, ("inference", "h2-share")))
    assert (W.sum(axis=1) == 5).all()


def test_multiplicities_equal_a_hand_loop_several_instances_by_loop_and_by_cell():
    loops_inst = ["b", "b", "a", "c", "a", "a", "c"]
    parts = ("inference", "paired", "O_SU", 1.0, "h2-tpe")
    W = gr.multiplicities(loops_inst, 120, gr.generator(parts))
    assert np.array_equal(W, hand_mult(loops_inst, 120, parts))
    # by cell: rows map to their cell's unit, cells numbered in order of first appearance
    keys = [("main", "b", 0), ("main", "b", 0), ("main", "a", 1), ("main", "c", 0), ("main", "a", 1)]
    insts = [k[1] for k in keys]
    unit_of, unit_inst = gr.cell_units(keys, insts)
    h_of, h_inst = hand_units(keys, insts)
    assert list(unit_of) == h_of and unit_inst == h_inst
    Wc = gr.multiplicities(unit_inst, 80, gr.generator(("inference", "mean")))[:, unit_of]
    Hc = hand_mult(h_inst, 80, ("inference", "mean"))[:, h_of]
    assert np.array_equal(Wc, Hc)


def test_the_run_id_pattern_is_the_harnesss():
    from harness.runner import RUN_ID_RE

    assert gr.RUN_ID_RE.pattern == RUN_ID_RE.pattern
    assert gr.run_id_ok("dry-g3-1") and not gr.run_id_ok("-x") and not gr.run_id_ok("a/b")


def test_multiplicities_equal_the_evaluators_draw():
    labels = ["d1", "d1", "d2", "d3", "d3", "d3"]
    a = gr.multiplicities(labels, 64, gr.generator(("bootstrap", "real", "joint")))
    b = gev.cluster_multiplicities(labels, 64, gev.bootstrap_rng(gev.bootstrap_seed(gev.EvalSettings(
        seed_namespace="real"))))
    assert np.array_equal(a, b)
    assert gr.seed_string(("inference", "paired", "tgain", 0.7, "f0-f1")) == "20261016/inference/paired/tgain/0.7/f0-f1"


# ============================================================================================== evidence
def test_p_values_count_undefined_replicates_against_the_claim():
    ev = gr.Boot(1.0, [1.0, 2.0, 3.0, np.nan])
    assert gr.p_greater(ev, 2.0) == pytest.approx((1 + 2 + 1) / 5)
    assert gr.p_less(ev, 2.0) == pytest.approx((1 + 2 + 1) / 5)
    assert gr.p_greater(ev, 0.0) == pytest.approx((1 + 0 + 1) / 5)
    assert gr.p_single(ev, gr.at_least(0.0)) == pytest.approx(0.4)
    assert gr.p_single(ev, gr.at_most(5.0)) == pytest.approx(0.4)
    assert gr.p_single(ev, gr.band(0.0, 5.0)) == pytest.approx(0.4)
    assert gr.p_single(ev, gr.nonzero()) == pytest.approx(min(1, 2 * min(0.4, 1.0)))
    assert gr.p_single(ev, gr.nonzero(side="positive")) == pytest.approx(0.8)
    assert gr.p_value(gr.Boot(None, [1.0, 2.0]), gr.at_least(0.0)) == 1.0  # no point: p = 1


def test_quantiles_with_infinite_ends():
    ev = gr.Boot(1.0, [np.nan, 1.0, 2.0, 3.0])
    lo, hi = gr.interval(ev, 0.5)  # q = 0.25: low on [-inf, 1, 2, 3] (h = 0.75), high on [1, 2, 3, inf] (h = 2.25)
    assert lo == -math.inf and hi == math.inf
    assert gr.ends(lo, hi) == [None, None]
    lo, hi = gr.interval(gr.Boot(1.0, [1.0, 2.0, 3.0, 4.0]), 0.5)
    assert lo == pytest.approx(1.75) and hi == pytest.approx(3.25)
    # f = 0 takes s_i even beside an infinite s_{i+1}; equal infinite neighbours give themselves
    assert gr.quantile_sorted(np.array([1.0, 2.0, np.inf]), 0.5) == 2.0
    assert gr.quantile_sorted(np.array([-np.inf, -np.inf, 1.0]), 0.25) == -math.inf
    assert gr.quantile_sorted(np.array([1.0, 2.0, np.inf]), 0.75) == math.inf
    assert gr.quantile_sorted(np.array([-np.inf, 2.0, 3.0]), 0.25) == -math.inf
    assert gr.interval(gr.Boot(None, []), 0.9) == (-math.inf, math.inf)
    assert gr.interval(gr.MixedFailed("x"), 0.9) == (-math.inf, math.inf)


def test_interval_checks_are_strict_at_a_threshold_and_follow_each_claim_kind():
    flat = gr.Boot(0.05, [0.05] * 50)
    assert not gr.interval_check(flat, gr.at_least(0.05), 0.05)  # 0.05 < 0.05 is false
    assert gr.interval_check(flat, gr.at_least(0.0499), 0.05)
    assert not gr.interval_check(flat, gr.at_most(0.05), 0.05)
    assert gr.interval_check(flat, gr.at_most(0.0501), 0.05)
    assert gr.interval_check(flat, gr.band(0.04, 0.06), 0.05)
    assert not gr.interval_check(flat, gr.band(0.05, 0.06), 0.05)
    pos = gr.Boot(0.3, list(np.linspace(0.1, 0.5, 41)))
    assert gr.interval_check(pos, gr.nonzero(side="positive"), 0.05)
    assert gr.interval_check(gr.Boot(-0.3, list(np.linspace(-0.5, -0.1, 41))), gr.nonzero(), 0.05)
    assert not gr.interval_check(gr.Boot(-0.3, list(np.linspace(-0.5, -0.1, 41))), gr.nonzero(side="positive"), 0.05)
    assert not gr.interval_check(gr.Boot(None, [0.2] * 10), gr.at_least(0.0), 0.05)  # no point never rejects
    assert gr.check_level(gr.nonzero(), 0.05, 1) == pytest.approx(0.95)
    assert gr.check_level(gr.at_least(0), 0.05, 1) == pytest.approx(0.90)


def test_multiplicity_two_doubles_p_and_widens_the_check():
    reps = list(np.linspace(0.0, 1.0, 101))
    one, two = gr.Boot(0.5, reps), gr.Boot(0.5, reps, multiplicity=2)
    c = gr.at_least(0.02)
    assert gr.p_value(two, c) == pytest.approx(min(1, 2 * gr.p_single(one, c)))
    assert gr.check_level(c, 0.05, 2) == pytest.approx(0.95)  # 1 − 2α/2: the (1 − α) interval
    s = gr.summary(two, c)
    assert s["multiplicity"] == 2 and "p_single" in s and "multiplicity" not in gr.summary(one, c)


def test_wald_evidence():
    ev = gr.Wald(0.4, 0.1, 11)
    from scipy import stats
    assert gr.p_greater(ev, 0.0) == pytest.approx(1 - stats.t.cdf(4.0, 11))
    lo, hi = gr.interval(ev, 0.95)
    assert lo == pytest.approx(0.4 - stats.t.ppf(0.975, 11) * 0.1)
    assert hi == pytest.approx(0.4 + stats.t.ppf(0.975, 11) * 0.1)
    assert gr.point_ok(gr.Wald(0.1, 0.1, 5, condition_point=0.35), gr.nonzero(0.30, "positive"))
    assert not gr.point_ok(gr.Wald(0.4, 0.1, 5, condition_point=0.25), gr.nonzero(0.30, "positive"))


# ============================================================================================== Holm, BH, B4
def test_holm_ties_keep_the_familys_order_and_a_failure_stops_the_rest():
    c = gr.at_least(0.0)
    tie = [gr.Boot(0.5, [0.5] * 9) for _ in range(3)]
    rows = gr.holm(tie, [c] * 3)
    assert [r["rank"] for r in rows] == [0, 1, 2]
    # rank 0 fails its check (its interval reaches below 0), so ranks 1 and 2 are stopped though their checks pass
    weak = gr.Boot(0.5, [-1.0] + [0.5] * 999)  # p = 2/1001
    good = gr.Boot(0.5, [0.5] * 1000)  # p = 1/1001
    rows = gr.holm([weak, good, good], [c] * 3, alpha=0.05)
    order = sorted(range(3), key=lambda i: rows[i]["rank"])
    assert order == [1, 2, 0]
    assert all(rows[i]["rejected"] for i in (1, 2)) and not rows[0]["holm_stopped"]
    fails = gr.Boot(0.1, [-1.0] * 40 + [0.1] * 960)  # p = 41/1001; at α = 0.025 its interval reaches −1
    stop = gr.holm([fails, good, gr.NotTestable("x")], [c] * 3)
    assert stop[1]["rank"] == 0 and stop[1]["rejected"]
    assert stop[0]["rank"] == 1 and not stop[0]["interval_check"] and not stop[0]["rejected"]
    assert not stop[0]["holm_stopped"]
    assert stop[2]["rank"] == 2 and stop[2]["holm_stopped"] and not stop[2]["rejected"]
    ps = [gr.p_value(e, c) for e in (fails, good, gr.NotTestable("x"))]
    want, run = {}, 0.0
    for j, i in enumerate(sorted(range(3), key=lambda i: ps[i])):
        run = max(run, min(1.0, (3 - j) * ps[i]))
        want[i] = run
    assert [r["p_holm"] for r in stop] == [want[0], want[1], want[2]]
    assert stop[1]["step_alpha"] == pytest.approx(0.05 / 3) and stop[2]["step_alpha"] == pytest.approx(0.05)


def _row(passed, stopped=False, check=False, ok=False):
    return {"passed": passed, "holm_stopped": stopped, "interval_check": check, "point_ok": ok}


def test_each_status():
    b, w = gr.Boot(0.5, [0.5]), gr.Wald(0.5, 0.1, 5)
    assert gr.status(gr.Boot(None, [0.5]), w, _row(False), _row(True)) == "not supported (not testable)"
    assert gr.status(b, gr.NotTestable("x"), _row(True), _row(False)) == "not supported (not testable)"
    assert gr.status(b, None, _row(True), None) == "supported (bootstrap only)"
    assert gr.status(b, None, _row(False), None) == "not supported (bootstrap only)"
    assert gr.status(b, gr.MixedFailed("x"), _row(True), _row(False)) == "not supported (mixed model failed)"
    assert gr.status(b, w, _row(True), _row(True)) == "supported"
    assert gr.status(b, w, _row(True), _row(False, True, True, True)) == \
        "not supported (Holm stopped in the mixed-model run)"
    assert gr.status(b, w, _row(False, True, True, True), _row(True)) == \
        "not supported (Holm stopped in the bootstrap run)"
    assert gr.status(b, w, _row(True), _row(False, True, False, True)) == "not supported (methods disagree)"
    assert gr.status(b, w, _row(False), _row(False)) == "not supported"


def test_bh_against_a_hand_computation():
    out = gr.bh([0.01, 0.04, 0.03, 0.2], [True, True, False, True], q=0.1)
    assert [o["p_bh"] for o in out] == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert [o["rejected"] for o in out] == [True, True, True, False]
    assert [o["passed"] for o in out] == [True, True, False, False]
    tie = gr.bh([0.05, 0.05], [True, True], q=0.1)
    assert [o["p_bh"] for o in tie] == pytest.approx([0.05, 0.05])


class FakeRp:
    """A replicates export with only what the export readings use."""

    def __init__(self, strata: dict, B: int):
        self.index = {"B": B, "strata": {st: {"gates": {g: {"edit_set": "all", "point": {"matched_dfpr": p}}
                                                        for g, (p, _) in gs.items()}} for st, gs in strata.items()}}
        self.arrays = {(st, g): np.asarray(r, np.float64) for st, gs in strata.items() for g, (_, r) in gs.items()}

    def strata(self):
        return list(self.index["strata"])

    def gates(self, st):
        return list(self.index["strata"][st]["gates"])

    def point(self, st, g, m):
        return self.index["strata"][st]["gates"][g]["point"][m]

    def reps(self, st, g, m):
        return self.arrays[(st, g)]


def test_b4_rounding_makes_near_ties_ties_and_minus_zero_zero():
    rp = FakeRp({"n=200": {"split_validation": (-0.1 + 1e-13, [-0.1 + 1e-13, 0.0, np.nan]),
                           "fresh_seed": (-0.1, [-0.1, -2e-13, np.nan])}}, 3)
    ev, chosen, P = gr.h3_select(rp, "n=200", gr.H3_N200)
    assert chosen == "split_validation"  # within 1e-12: a tie, to the earlier candidate
    assert ev.point == pytest.approx(0.1)
    assert ev.reps[0] == pytest.approx(0.1)
    assert ev.reps[1] == 0.0 and math.copysign(1.0, ev.reps[1]) == 1.0  # round(−(−2e-13)) → 0.0, not −0.0
    assert math.isnan(ev.reps[2])  # every candidate undefined: undefined
    assert gr.r12(None) is None and math.isnan(gr.r12(math.nan))
    rp2 = FakeRp({"n=200": {"split_validation": (None, [np.nan]), "fresh_seed": (0.0, [0.0])}}, 1)
    ev2, chosen2, _ = gr.h3_select(rp2, "n=200", gr.H3_N200)
    assert chosen2 == "fresh_seed" and ev2.point == 0.0 and math.copysign(1.0, ev2.point) == 1.0
    with pytest.raises(gr.G3Error):
        gr.h3_select(FakeRp({"n=200": {"split_validation": (0.0, [0.0])}}, 1), "n=200", gr.H3_N200)


# ============================================================================================== the reader
def test_rows_follow_the_ledgers_and_the_carry_forward_read(world):
    rows = world.w.rows("luna")
    want = plain_rows(world.ledgers["luna"])
    assert len(rows) == 18
    for r, x in zip(rows, want):
        assert (r.namespace, r.instance, r.draw, r.n) == (x.namespace, x.instance, x.draw, x.n)
        assert (r.V0, r.VK, r.T0, r.TK, r.sigma0) == (x.V0, x.VK, x.T0, x.TK, x.sigma0)
        assert r.truncated == x.truncated == (r.n != 200)
        assert r.O_SU == pytest.approx(x.O_SU, abs=1e-12)


def test_selection_counting_rules(world):
    """15.1 item 14: partition.json, excluded, spec_fields, the count with never-started loops, not_done."""
    c2 = world.w.loops("c2")
    assert len(c2) == 6 and all(lp.recs[0]["proposer_kind"] == "c2-base" for lp in c2)
    # the pending and never-started loops are left out; the stray folder is not in the run's partition
    assert {lp.key for lp in world.w.loops("tpe")} == {lg.key for lg in world.ledgers["tpe"]}
    assert len(world.w.loops("f0")) == 5
    runlist = json.loads(world.paths["runlist"].read_text("utf-8"))
    raw, committed = world.root / "raw", world.root / "committed"

    def refused(change, name, root=committed):
        bad = copy.deepcopy(runlist)
        change(bad)
        with pytest.raises(gr.G3Error) as e:
            gr.read_selection(raw, root, bad, name)
        return str(e.value)

    assert gr.read_selection(raw, committed, runlist, "tpe")  # as given: fine
    assert "selection-count" in refused(lambda r: None, "tpe", root=None)  # without the partition the stray counts
    assert "unlisted-not-done" in refused(  # the started pending loop unlisted (it still counts: it has a spec)
        lambda r: r["selections"]["tpe"]["not_done"].pop(0), "tpe")
    assert "selection-count" in refused(lambda r: r["selections"]["tpe"]["not_done"].pop(1), "tpe")
    assert "not-done-list" in refused(lambda r: r["selections"]["tpe"]["not_done"].append(
        {"loop": world.ledgers["tpe"][0].key, "state": "pending", "why": "x"}), "tpe")  # a listed loop that is done
    assert "selection-count" in refused(lambda r: r.__setitem__("excluded", []), "c2")
    assert "selection-count" in refused(lambda r: r["selections"]["c2"].__setitem__("expected_loops", 5), "c2")
    assert "spec-fields" in refused(lambda r: r["selections"]["f0"].__setitem__(
        "spec_fields", {"accept_predict_headroom": 0.5}), "f0")


def test_spec_matching_rules():
    sel = {"namespace": "main", "arm": "F1", "disclosure": None, "K": 100, "n": [200, 2000], "instances": None,
           "draws": [0], "proposer": {"label": None, "kind": "llm", "model": "gpt-6-luna"},
           "spec_fields": {"accept_predict_headroom": 0.8}}
    spec = mini_spec("main", "i", 0, 200, "F1", 100, LUNA, accept_predict_headroom=0.8)
    assert gr.spec_matches(sel, spec)
    assert not gr.spec_matches(sel, {**spec, "draw": 1})
    assert not gr.spec_matches(sel, {**spec, "n_val": 20000})
    assert not gr.spec_matches(sel, {**spec, "K": 300})
    # spec_fields are not part of the match: a matched loop whose spec_fields differ is a stop (15.1 item 14 step 3)
    assert gr.spec_matches(sel, {**spec, "accept_predict_headroom": 0.5})
    assert gr.spec_fields_match(sel, spec) and not gr.spec_fields_match(sel, {**spec, "accept_predict_headroom": 0.5})
    assert not gr.spec_fields_match(sel, {k: v for k, v in spec.items() if k != "accept_predict_headroom"})
    assert not gr.spec_matches(sel, {**spec, "proposer": {**LUNA, "model": "gpt-6-luna-x"}})
    assert gr.spec_matches({**sel, "disclosure": "D1"}, spec) and not gr.spec_matches({**sel, "disclosure": "D2"},
                                                                                     spec)
    assert not gr.spec_matches({**sel, "K": True}, {**spec, "K": 1})  # never a bool for an int
    assert not gr.spec_matches(sel, {"proposer": 3})  # never raises


# ============================================================================================== the loop statistics
def plain_boot(values, keys, insts, B, parts):
    of, ui = hand_units(keys, insts)
    W = hand_mult(ui, B, parts)
    return (sum(values) / len(values) if values else None,
            np.array([hand_wmean([W[b][of[j]] for j in range(len(values))], values) for b in range(B)]))


def assert_boot(ev, point, reps):
    assert (ev.point is None) == (point is None)
    if point is not None:
        assert ev.point == pytest.approx(point, abs=1e-12)
    assert np.allclose(ev.reps, reps, rtol=0, atol=1e-12, equal_nan=True)


def test_h1_slope_against_a_plain_path(world):
    rows = plain_rows(world.ledgers["luna"])
    of, ui = hand_units([r.cell for r in rows], [r.instance for r in rows])
    W = hand_mult(ui, B_ROWS, ("inference", "h1-slope"))
    x = [math.log(n) for n in NS]
    xb = sum(x) / 3
    c = [(v - xb) / sum((u - xb) ** 2 for u in x) for v in x]
    M = [sum(r.O for r in rows if r.n == n) / sum(1 for r in rows if r.n == n) for n in NS]
    point = sum(ci * math.log(m) for ci, m in zip(c, M)) if all(m > 0 for m in M) else None
    reps = []
    for b in range(B_ROWS):
        Mb = [hand_wmean([W[b][of[j]] for j, r in enumerate(rows) if r.n == n], [r.O for r in rows if r.n == n])
              for n in NS]
        reps.append(math.nan if any(math.isnan(m) or m <= 0 for m in Mb) else
                    sum(ci * math.log(m) for ci, m in zip(c, Mb)))
    assert point is not None
    assert_boot(world.tests["h1_slope"].boot, point, np.array(reps))


def test_h2_share_and_the_paired_tests_against_a_plain_path(world):
    L = world.ledgers
    luna200 = plain_rows(L["luna"], n=200)
    p, r = plain_boot([x.share for x in luna200], list(range(len(luna200))), [x.instance for x in luna200], B_ROWS,
                      ("inference", "h2-share"))
    assert_boot(world.tests["h2_share"].boot, p, r)

    def pairs(a, b, val, coef, parts, B):
        bm = {x.cell4: x for x in b}
        pr = [(x, bm[x.cell4]) for x in a if x.cell4 in bm]
        return plain_boot([val(x) - coef * val(y) for x, y in pr], [x.cell for x, _ in pr],
                          [x.instance for x, _ in pr], B, parts), len(pr)

    (p, r), k = pairs(luna200, plain_rows(L["tpe"], n=200), lambda x: x.O_SU, 1.0,
                      ("inference", "paired", "O_SU", 1.0, "h2-tpe"), B_ROWS)
    assert k == 6
    assert_boot(world.tests["tpe_contrast"].boot, p, r)
    (p, r), k = pairs(plain_rows(L["f0"], n=200), luna200, lambda x: x.tgain, 0.7,
                      ("inference", "paired", "tgain", 0.7, "f0-f1"), B_ROWS)
    assert k == 5 and world.tests["f0_f1"].extra == {"n_pairs": 5, "only_a": 0, "only_b": 1, "instances": 3}
    assert_boot(world.tests["f0_f1"].boot, p, r)
    (p, r), _ = pairs(luna200, plain_rows(L["c2"], n=200), lambda x: x.O_SU, 1.0,
                      ("inference", "paired", "O_SU", 1.0), B_MEM)
    assert_boot(world.members["m03"].ev, p, r)
    (p, r), _ = pairs(luna200, plain_rows(L["tpe"], n=200), lambda x: x.tgain_SU, 1.0,
                      ("inference", "paired", "tgain_SU", 1.0, "g3-m04"), B_MEM)
    assert_boot(world.members["m04"].ev, p, r)
    (p, r), k = pairs(plain_rows(L["online_rank1"], n=2000), plain_rows(L["luna"], n=2000), lambda x: x.tgain_SU, 1.0,
                      ("inference", "paired", "tgain_SU", 1.0, "g3-m09"), B_MEM)
    assert k == 4 and world.members["m09"].counts == {"n_pairs": 4, "only_a": 0, "only_b": 2, "instances": 2}
    assert_boot(world.members["m09"].ev, p, r)
    allrows = plain_rows(L["luna"])
    p, r = plain_boot([x.O_SU for x in allrows], [x.cell for x in allrows], [x.instance for x in allrows], B_MEM,
                      ("inference", "mean"))
    assert_boot(world.members["m01"].ev, p, r)


def test_member2_leaves_out_a_loop_without_a_usable_read(world):
    lgs = [lg for lg in world.ledgers["k300"] if lg.spec["full_scoring"] == "all"]
    assert len(lgs) == 3
    x = [math.log(k) for k in gr.LOGK_KS]
    xb = sum(x) / 4
    c = [(v - xb) / sum((u - xb) ** 2 for u in x) for v in x]
    lgs = sorted(lgs, key=lambda lg: (lg.spec["instance_id"], lg.spec["draw"]))
    slopes = [sum(ci * derived(lg.at(K)).O_SU for ci, K in zip(c, gr.LOGK_KS)) for lg in lgs]
    p, r = plain_boot(slopes, [("main", lg.spec["instance_id"], lg.spec["draw"]) for lg in lgs],
                      [lg.spec["instance_id"] for lg in lgs], B_MEM, ("inference", "h1-logk"))
    assert_boot(world.members["m02"].ev, p, r)
    assert world.members["m02"].counts == {"n_loops": 3, "instances": 2, "status": "tested"}
    ev, counts = gr.h1_logk([], B_MEM)
    assert ev.method == "not_testable" and gr.p_value(ev, gr.at_least(0)) == 1.0
    assert counts == {"n_loops": 0, "instances": None, "status": "untested"}
    s = gr.summary(ev, gr.at_least(0))  # 15.2 item 21: no B, undefined or undefined_share on a NotTestable
    assert s["ci95"] == [None, None] and s["p"] == 1.0 and not {"B", "undefined", "undefined_share"} & set(s)


def plain_fpr(lg: Ledger, K=100):
    made = [r for r in lg.recs if r["k"] <= K] if K <= lg.m else lg.recs
    acc = [r for r in made if r["a"] > 0 and r["status"] == "valid" and r["accepted"]]
    res = [r for r in acc if r["label_status"] == "resolved" and isinstance(r["label"], bool)]
    return sum(1 for r in res if not r["label"]) / len(res) if res else None


def test_online_fpr_members_against_a_plain_path(world):
    L = world.ledgers
    for name, gated, greedy, ns, parts in (
            ("m12", L["online_rank1"], L["luna"], 200, ("inference", "online-fpr", "scm", "g3-m12")),
            ("m16", L["real_online_rank1"], L["real_greedy"], 200, ("inference", "online-fpr", "real", "g3-m16"))):
        g = {derived(lg.at(100)).cell4: plain_fpr(lg) for lg in gated if lg.spec["n_val"] == ns}
        r = {derived(lg.at(100)).cell4: plain_fpr(lg) for lg in greedy if lg.spec["n_val"] == ns}
        shared = sorted(set(g) & set(r), key=lambda c: (str(c[1]), str(c[0]), int(c[2])))
        use = [g[c] is not None and r[c] is not None for c in shared]
        d = [(g[c] - r[c]) if u else 0.0 for c, u in zip(shared, use)]
        W = hand_mult([c[1] for c in shared], B_MEM, parts)
        reps = []
        for b in range(B_MEM):
            den = sum(W[b][j] * u for j, u in enumerate(use))
            reps.append(sum(W[b][j] * u * d[j] for j, u in enumerate(use)) / den if den > 0 else math.nan)
        point = sum(x for x, u in zip(d, use) if u) / sum(use) if any(use) else None
        assert_boot(world.members[name].ev, point, np.array(reps))
        assert world.members[name].counts == {"shared_cells": len(shared), "usable_cells": sum(use),
                                              "instances": len({c[1] for c in shared}),
                                              "only_a": len(set(g) - set(r)), "only_b": len(set(r) - set(g))}
    assert world.members["m12"].counts["usable_cells"] == world.members["m12"].counts["shared_cells"] - 1
    assert world.members["m12"].counts["only_b"] == 2  # luna's n = 200 cells of the third instance


# interface section 16: members 12-17's point and replicates rounded before their p-values, on a hand-built fixture
FX_CELLS = (  # ((instance, draw), (gated (n_false, n_resolved) or None, greedy (n_false, n_resolved)))
    (("fxA", 0), ((2, 3), (0, 1))),  # d = +2/3, as 2/3 − 0
    (("fxA", 1), ((1, 3), (1, 1))),  # d = −2/3, as 1/3 − 1 (one ulp from −(2/3) in floating point)
    (("fxB", 0), ((1, 2), (0, 1))),  # d = +1/2
    (("fxB", 1), ((0, 1), (1, 2))),  # d = −1/2
    (("fxB", 2), ((1, 3), (2, 6))),  # d = 0
    (("fxB", 3), ((1, 1), (1, 3))),  # d = +2/3, as 1 − 1/3 (one ulp from 2/3); with fxE's third cell it makes p < 1
    (("fxD", 0), (None, (1, 2))),  # the gated loop has no resolved edit: a shared cell that is not usable
    (("fxE", 0), ((1, 1), (1, 3))),  # d = +2/3, as 1 − 1/3
    (("fxE", 1), ((0, 2), (2, 3))),  # d = −2/3, as 0 − 2/3
    (("fxE", 2), ((1, 1), (1, 3))),  # d = +2/3, as 1 − 1/3
)
FX_B = 2000
FX_MEMBERS = {"m12": ("scm", 200), "m13": ("scm", 2000), "m14": ("scm", 200), "m15": ("scm", 2000),
              "m16": ("real", 200), "m17": ("real", 200)}


def fx_loop(namespace, instance, draw, n, counts, side) -> gr.Loop:
    """A done loop's records with the given online counts by the read at K = 100 (None: one accepted edit, pending),
    and one rejected resolved edit, which counts nowhere."""
    recs = [{"a": 0, "k": 0, "status": "valid", "accepted": True, "label": None, "label_status": None}]
    if counts is None:
        recs.append({"a": 1, "k": 1, "status": "valid", "accepted": True, "label": None, "label_status": "pending"})
    else:
        n_false, n_resolved = counts
        recs += [{"a": j + 1, "k": j + 1, "status": "valid", "accepted": True, "label": j >= n_false,
                  "label_status": "resolved"} for j in range(n_resolved)]
    recs.append({"a": len(recs), "k": len(recs), "status": "valid", "accepted": False, "label": False,
                 "label_status": "resolved"})
    spec = {"namespace": namespace, "instance_id": instance, "draw": draw, "n_val": n}
    return gr.Loop("fx", Path(f"fx-{side}-{namespace}-{instance}-{draw}-{n}"), spec, {}, recs)


def fx_world() -> SimpleNamespace:
    """What ``compute_member`` reads for members 12-17: the selections' loops and the members' B."""
    def side(namespace, ns, k):
        return [fx_loop(namespace, i, dr, n, sides[k], "gated" if k == 0 else "greedy")
                for (i, dr), sides in FX_CELLS for n in ns]
    scm_g, scm_r = side("main", (200, 2000), 0), side("main", (200, 2000), 1)
    real_g, real_r = side("real", (200,), 0), side("real", (200,), 1)
    sels = {"online_rank1": scm_g, "online_rank2": scm_g, "luna": scm_r, "real_online_rank1": real_g,
            "real_online_rank2": real_g, "real_greedy": real_r}
    return SimpleNamespace(B_members=FX_B, loops=lambda name: sels[name])


def fx_exact(W: np.ndarray):
    """Interface 8's contrast and 6.4/6.6's two-sided p in exact rational arithmetic on the integer weights W (rows:
    replicates; columns: the shared cells in their sorted order). Returns the point, the replicates (None:
    undefined), p, U and the cells' d."""
    cells = sorted(FX_CELLS, key=lambda c: (str(c[0][0]), int(c[0][1])))
    use = [g is not None and r is not None for _, (g, r) in cells]
    d = [Fraction(*g) - Fraction(*r) if u else Fraction(0) for (_, (g, r)), u in zip(cells, use)]
    reps = []
    for row in W:
        w = [int(x) for x in row]
        assert [float(x) for x in w] == [float(x) for x in row]  # integer multiplicities
        den = sum(wi for wi, u in zip(w, use) if u)
        reps.append(None if den == 0 else sum(Fraction(wi) * di for wi, di, u in zip(w, d, use) if u) / den)
    U = sum(x is None for x in reps)
    pg = min(Fraction(1), Fraction(1 + sum(x <= 0 for x in reps if x is not None) + U, len(reps) + 1))
    pl = min(Fraction(1), Fraction(1 + sum(x >= 0 for x in reps if x is not None) + U, len(reps) + 1))
    point = sum(di for di, u in zip(d, use) if u) / sum(use)
    return point, reps, min(Fraction(1), 2 * min(pg, pl)), U, d


@pytest.mark.parametrize("name", sorted(FX_MEMBERS))
def test_online_fpr_members_p_is_the_exact_rational_p_in_either_memory_layout(name, monkeypatch):
    """Interface section 16: with d of ±2/3, ±1/2 and 0, many replicates are exactly 0 in exact arithmetic but off 0
    by an ulp in floating point, which moves the unrounded p. After the rounding the member's p equals the exact
    rational p from the same weights, and its evidence is bit-identical whether the weight matrix is Fortran- or
    C-ordered."""
    kind, _ = FX_MEMBERS[name]
    parts = ("inference", "online-fpr", kind, f"g3-{name}")
    insts = [c[0][0] for c in sorted(FX_CELLS, key=lambda c: (str(c[0][0]), int(c[0][1])))]
    W_hand = hand_mult(insts, FX_B, parts)
    world = fx_world()
    orig_mult, orig_fpr = gr.multiplicities, gr.online_fpr
    got = {}
    for layout, as_layout in (("F", np.asfortranarray), ("C", np.ascontiguousarray)):
        seen, raw = [], []

        def mult(unit_instances, B, gen, _as=as_layout, _seen=seen):
            W = orig_mult(unit_instances, B, gen)
            _seen.append((list(unit_instances), W.copy()))
            out = _as(W)
            assert out.flags["F_CONTIGUOUS" if _as is np.asfortranarray else "C_CONTIGUOUS"]
            return out

        def fpr(*a, _raw=raw, **k):
            ev, counts = orig_fpr(*a, **k)
            _raw.append(ev)
            return ev, counts

        monkeypatch.setattr(gr, "multiplicities", mult)
        monkeypatch.setattr(gr, "online_fpr", fpr)
        res = gr.compute_member(world, name)
        assert len(seen) == 1 and seen[0][0] == insts and np.array_equal(seen[0][1], W_hand)  # the same weights
        assert res.counts == {"shared_cells": 10, "usable_cells": 9, "instances": 4, "only_a": 0, "only_b": 0}
        got[layout] = (res, raw[0])
    monkeypatch.setattr(gr, "multiplicities", orig_mult)
    monkeypatch.setattr(gr, "online_fpr", orig_fpr)

    point, reps, p_exact, U, d = fx_exact(W_hand)
    assert {Fraction(2, 3), Fraction(-2, 3), Fraction(1, 2), Fraction(-1, 2), Fraction(0)} <= set(d)
    zero = np.asarray([x is not None and x == 0 for x in reps])
    assert zero.sum() > 0 and U > 0 and 0 < p_exact < 1  # exact ties at 0, undefined replicates, a p below 1
    unrounded_p = []
    for layout, (res, raw) in got.items():
        ev = res.ev
        # the fixture matters: unrounded, some replicate that is exactly 0 in rationals is off 0
        assert np.any(raw.reps[zero] != 0.0)
        unrounded_p.append(gr.p_value(raw, gr.nonzero()))
        # the member's evidence is the unrounded contrast's, rounded with numpy.round(x, 12) + 0.0
        assert np.array_equal(ev.reps, np.round(raw.reps, 12) + 0.0, equal_nan=True)
        assert ev.point == float(np.round(ev.point, 12)) and abs(ev.point - float(point)) <= 1e-12
        for x, v in zip(reps, ev.reps):
            if x is None:
                assert math.isnan(v)
            elif x == 0:
                assert v == 0.0 and math.copysign(1.0, v) == 1.0
            else:
                assert abs(v - float(x)) <= 1e-12 and (v > 0) == (x > 0)
        assert res.claim == gr.nonzero()
        p = gr.p_value(ev, res.claim)
        assert p == float(p_exact)
        s = gr.summary(ev, res.claim)
        assert s["p"] == p and s["undefined"] == U and s["undefined_share"] == U / FX_B
    assert any(q != float(p_exact) for q in unrounded_p)  # without the rounding p is not the rule's in some layout
    (rf, _), (rc, _) = got["F"], got["C"]
    assert np.array_equal(rf.ev.reps, rc.ev.reps, equal_nan=True)  # bit-identical in either layout
    assert gr.summary(rf.ev, rf.claim) == gr.summary(rc.ev, rc.claim)


def test_only_members_12_to_17_are_rounded(world):
    """Interface section 16 applies to members 12-17 only; every other loop-based member keeps its unrounded
    replicates."""
    for name in ("m12", "m13", "m14", "m15", "m16", "m17"):
        ev = world.members[name].ev
        r = ev.reps[~np.isnan(ev.reps)]
        assert np.array_equal(r, np.round(r, 12) + 0.0) and not np.signbit(r[r == 0.0]).any()
        assert ev.point is None or (ev.point == float(np.round(ev.point, 12))
                                    and (ev.point != 0.0 or math.copysign(1.0, ev.point) == 1.0))
    for name in ("m01", "m03", "m04", "m08", "m09", "m10", "m11"):
        ev = world.members[name].ev
        assert not np.array_equal(ev.reps, np.round(ev.reps, 12), equal_nan=True)


# ============================================================================================== the export readings
def hand_tau_b(x, y) -> float:
    n = len(x)
    C = D = t1 = t2 = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            t1 += dx == 0
            t2 += dy == 0
            C += dx * dy > 0
            D += dx * dy < 0
    n0 = n * (n - 1) / 2
    den = math.sqrt((n0 - t1) * (n0 - t2))
    return (C - D) / den if den > 0 else math.nan


def r12(v) -> float:
    """B4: numpy.round(x, 12) (Python's round may split a near-tie differently), then + 0.0."""
    return math.nan if v is None or math.isnan(v) else float(np.round(float(v), 12)) + 0.0


def plain_h3(rp, st, cands):
    P = [math.nan if rp.point(st, c, "matched_dfpr") is None else r12(rp.point(st, c, "matched_dfpr"))
         for c in cands]
    R = [[r12(v) for v in rp.reps(st, c, "matched_dfpr")] for c in cands]

    def pick(vals):
        best = None
        for i, v in enumerate(vals):
            if not math.isnan(v) and (best is None or v < vals[best]):
                best = i
        return best

    i = pick(P)
    point = None if i is None else r12(-P[i])
    reps = []
    for b in range(len(R[0])):
        j = pick([R[k][b] for k in range(len(cands))])
        reps.append(math.nan if j is None else r12(-R[j][b]))
    return point, np.array(reps), (None if i is None else cands[i])


def test_h3_and_members_5_to_7_against_a_plain_path(world):
    rp = world.w.scm.rp
    for name, st, cands, ev in (("h3_n200", "n=200", gr.H3_N200, world.tests["h3_n200"].boot),
                                ("h3_n2000plus", "n>=2000", gr.H3_POOLED, world.tests["h3_n2000plus"].boot),
                                ("m05", "n=2000", gr.H3_POOLED, world.members["m05"].ev),
                                ("m06", "n=20000", gr.H3_POOLED, world.members["m06"].ev)):
        point, reps, chosen = plain_h3(rp, st, cands)
        assert_boot(ev, point, reps)
        if name.startswith("h3"):
            assert world.tests[name].extra["chosen_at_point"] == chosen
    pair = "occam_B32&fresh_seed"
    a1, a2 = rp.pair_point("pooled", pair, "occam_B32", "auc"), rp.pair_point("pooled", pair, "fresh_seed", "auc")
    reps = rp.pair_reps("pooled", pair, "occam_B32", "auc") - rp.pair_reps("pooled", pair, "fresh_seed", "auc")
    assert_boot(world.members["m07"].ev, a1 - a2, reps)


def test_h3_mixed_side_reproduces_the_export_and_uses_multiplicity_two(world):
    t = world.tests["h3_n200"]
    assert t.checks == {"h3.edit_set": True, "h3.mean_matches_export": True}
    assert t.mixed.method == "wald" and t.mixed.multiplicity == 2 and t.mixed.df == 2
    t2 = world.tests["h3_n2000plus"]
    assert t2.checks == {"h3.edit_set": True, "h3.mean_matches_export": True} and t2.mixed.multiplicity == 1


def test_tau_against_a_hand_tau_b(world):
    scm, real = world.w.scm.rp, world.w.real.rp
    gates = list(gr.TAU_GATES)
    assert world.tests["tau"].extra["tau_gates"] == gates
    B = min(B_SCM, B_REAL)
    pts = {(k, st): [r12(side.point(st, g, "matched_dfpr")) for g in gates]
           for k, side in (("s", scm), ("r", real)) for st in ("n=200", "n=2000")}
    point = r12((hand_tau_b(pts["s", "n=200"], pts["r", "n=200"]) +
                 hand_tau_b(pts["s", "n=2000"], pts["r", "n=2000"])) / 2)
    R = {(k, st): np.round(np.vstack([side.reps(st, g, "matched_dfpr")[:B] for g in gates]), 12)
         for k, side in (("s", scm), ("r", real)) for st in ("n=200", "n=2000")}
    reps = []
    for b in range(B):
        v = []
        for st in ("n=200", "n=2000"):
            x, y = R["s", st][:, b], R["r", st][:, b]
            v.append(math.nan if np.isnan(x).any() or np.isnan(y).any() else hand_tau_b(list(x), list(y)))
        reps.append(math.nan if any(math.isnan(u) for u in v) else r12((v[0] + v[1]) / 2))
    ev = world.tests["tau"].boot
    assert ev.point == pytest.approx(point, abs=1e-11)
    assert np.allclose(ev.reps, reps, rtol=0, atol=1e-11, equal_nan=True)
    assert len(ev.reps) == B
    # fewer than six τ gates, or a gate in not_complete, is not testable
    assert gr.tau(scm, real, gates[:5]).method == "not_testable"
    assert gr.tau_gates(scm, real, ["llm_judge"]) == gates[:5]


def test_h4_against_a_plain_path(world):
    t = world.tests["h4_cut"]
    assert t.extra["gate"] == "llm_judge"  # the lowest rank among τ's gates (fresh_seed is ranked 1, not a τ gate)
    assert t.checks == {"h4.top2_export": True, "h4.edit_set": True, "h4.counts_match_export": True,
                        "h4.resamples_match_export": True}
    assert world.w.scm.fingerprint == world.extra["fingerprint"]
    real = world.w.real.rp
    g, r = real.reps("pooled", "llm_judge", "native_fpr"), real.reps("pooled", "greedy", "native_fpr")
    reps = [1 - a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else math.nan for a, b in zip(g, r)]
    fg, fr = real.point("pooled", "llm_judge", "native_fpr"), real.point("pooled", "greedy", "native_fpr")
    assert_boot(t.boot, 1 - fg / fr, np.array(reps))
    # the counts by plain loops over the per-edit points
    mp = gev.matched_points(world.w.real.table, world.w.real.masks["pooled"], "llm_judge", world.w.real.settings)
    A = sum(bool(x) for x in mp["accept_gate"])
    FPg = sum(bool(x) and not bool(y) for x, y in zip(mp["accept_gate"], mp["label"]))
    FPr = sum(not bool(y) for y in mp["label"])
    assert FPg / A == pytest.approx(fg, rel=1e-12) and FPr / len(mp["label"]) == pytest.approx(fr, rel=1e-12)
    # the joint draw by the hand loop reproduces the export's greedy FPR replicates
    idx = real.index
    W = hand_mult([c["instance"] for c in idx["cells"]], idx["B"], ("bootstrap", "real", "joint"))
    st = idx["strata"]["pooled"]
    per = {}
    for lid, y in zip(mp["loop"], mp["label"]):
        n_, f_ = per.get(str(lid), (0, 0))
        per[str(lid)] = (n_ + 1, f_ + (not bool(y)))
    rr = []
    for b in range(idx["B"]):
        num = sum(W[b][c] * per.get(lid, (0, 0))[1] for lid, c in zip(st["loops"], st["cells"]))
        den = sum(W[b][c] * per.get(lid, (0, 0))[0] for lid, c in zip(st["loops"], st["cells"]))
        rr.append(num / den if den > 0 else math.nan)
    assert np.allclose(rr, r, rtol=1e-9, atol=1e-12, equal_nan=True)
    # 15.2 item 20: the mixed side's condition point is the cut from the counts, df = datasets − 1 (2 here)
    assert t.mixed.method == "wald" and t.mixed.df == 1
    assert t.mixed.condition_point == pytest.approx(1 - (FPg / A) / (FPr / len(mp["label"])), rel=1e-12)
    assert t.mixed.condition_point == pytest.approx(t.boot.point, rel=1e-9)
    assert gr.h4_gate({"order": [{"gate": "fresh_seed", "rank": 1}]}, gr.TAU_GATES) is None


# ============================================================================================== reference fits
def test_linear_reference_fit_on_balanced_data():
    rng = np.random.default_rng(3)
    inst = [f"i{k}" for k in range(5) for _ in range(4)]
    y = np.array([0.2 + 0.1 * (k % 5) + 0.05 * rng.standard_normal() for k in range(20)])
    y = y + np.repeat(0.1 * rng.standard_normal(5), 4)
    beta, se, df = gr.lin_fit(y, inst, [("main", j) for j in range(20)])
    assert beta == pytest.approx(float(y.mean()), abs=1e-8)  # balanced: the GLS mean is the plain mean
    assert se > 0 and df == 4
    with pytest.raises(gr.G3Error):
        gr.lin_fit([0.1, 0.2], ["a", "a"], [("m", 0), ("m", 1)])  # one instance: no t reference


def loglink_rows(seed=11, insts=4, draws=3, a=-0.2, b=-0.5, s=0.3, sd_u=0.4, sd_w=0.25):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(insts):
        u = sd_u * rng.standard_normal()
        for d in range(draws):
            w = sd_w * rng.standard_normal()
            for n in NS:
                mu = math.exp(a + u + w + b * math.log(n))
                O = mu + s * 0.6 / math.sqrt(n) * rng.standard_normal()
                rows.append(gr.Row(loop=f"l{i}{d}{n}", run="r", namespace="main", instance=f"inst{i}", draw=d, n=n,
                                   V0=O, VK=0.0, T0=0.0, TK=0.0, sigma0=0.6, truncated=False))
    return rows


def h1_spreads(points_a: int, points_b: int) -> dict:
    """The H1 reference fit's spread under a change of start and of grid points (``points_a`` against ``points_b``), on
    6 instances × 2 draws × 3 n. The start spread is between two interior starts (a module optimum, here a point near
    the truth, and a second start well away from it): section 10's fixed start alone can stop at a boundary optimum
    (an SD collapsing to 0) several nats worse on such data, which the better-of-two rule then discards; the two-start
    rule's result must equal the module start's."""
    rows = loglink_rows(seed=11, insts=6, draws=2, sd_u=0.5, sd_w=0.3)
    diag = {"a": -0.25, "b": -0.45, "sigma": [0.35], "sd_instance": 0.45, "sd_draw": 0.25, "at_boundary": [],
            "held_flat": []}
    other = {**diag, "a": -0.05, "b": -0.6, "sigma": [0.5], "sd_instance": 0.25, "sd_draw": 0.45}
    module_only = gr.h1_fit(rows, diag, points=points_a, use_fixed=False)
    other_start = gr.h1_fit(rows, other, points=points_a, use_fixed=False)
    both = gr.h1_fit(rows, diag, points=points_a)  # section 10's rule: the module's and the fixed start, better kept
    finer = gr.h1_fit(rows, diag, points=points_b, use_fixed=False)
    se = module_only["se"]
    return {"b": module_only["b"], "se": se, "points": [points_a, points_b],
            "b_spread_start": abs(module_only["b"] - other_start["b"]),
            "se_spread_start_rel": abs(module_only["se"] - other_start["se"]) / se,
            "b_two_start_rule": abs(both["b"] - module_only["b"]),
            "se_two_start_rule_rel": abs(both["se"] - module_only["se"]) / se,
            "b_spread_grid": abs(module_only["b"] - finer["b"]),
            "se_spread_grid_rel": abs(module_only["se"] - finer["se"]) / se}


def test_h1_reference_fit_is_stable_under_start_and_grid_small_grid():
    sp = h1_spreads(41, 81)
    assert math.isfinite(sp["b"]) and sp["se"] > 0
    assert sp["b_spread_start"] < gr.H1_B_ABS / 10 and sp["se_spread_start_rel"] < gr.H1_SE_REL / 10
    assert sp["b_two_start_rule"] < gr.H1_B_ABS / 10 and sp["se_two_start_rule_rel"] < gr.H1_SE_REL / 10


@pytest.mark.slow
def test_h1_reference_fit_spreads_201_against_401_points(tmp_path):
    """The spreads the hand-over report gives (section 10's tolerances: |Δb| ≤ 1e-3, |Δse| ≤ 0.05·se)."""
    sp = h1_spreads(201, 401)
    write_json(tmp_path / "spreads.json", sp)
    print("H1 reference spreads:", json.dumps(sp, sort_keys=True))
    assert sp["b_spread_start"] < gr.H1_B_ABS / 10 and sp["se_spread_start_rel"] < gr.H1_SE_REL / 10
    assert sp["b_two_start_rule"] < gr.H1_B_ABS / 10 and sp["se_two_start_rule_rel"] < gr.H1_SE_REL / 10
    assert sp["b_spread_grid"] < gr.H1_B_ABS / 10 and sp["se_spread_grid_rel"] < gr.H1_SE_REL / 10


def test_h1_reference_leaves_out_an_sd_at_its_boundary():
    rows = loglink_rows(insts=4, draws=2, sd_u=0.5)
    fit = gr.h1_fit(rows, {"a": -0.2, "b": -0.5, "sigma": [0.3], "sd_instance": 0.5, "sd_draw": 0.0,
                           "at_boundary": ["log_sd_draw"], "held_flat": []}, points=21)
    assert fit["use_u"] and not fit["use_w"] and len(fit["x"]) == 4 and fit["starts"] == 2
    nodraw = gr.h1_fit(rows, {"a": -0.2, "b": -0.5, "sigma": [0.3], "sd_instance": 0.5, "sd_draw": None,
                              "at_boundary": [], "held_flat": []}, points=21)  # no draw term (own choice 3)
    assert nodraw["use_u"] and not nodraw["use_w"]
    assert gr.boundary_names(["log_sd_instance"]) == {"instance"} and gr.boundary_names([]) == set()
    with pytest.raises(gr.G3Error):
        gr.boundary_names(True)


def test_h1_reference_holds_a_flat_sd_and_conditions_bs_se_on_it():
    """The review's point 1 (own choice 7). On data with no draw effect, the module reports the draw SD in
    ``held_flat`` (not at its boundary). The SD stays in the model and the optimisation, b's SE comes from the Hessian
    without its row and column, and the H1 line's fit sub-check compares true against the fit without a draw term
    (the conditional SE's limit as that SD goes to 0). Not held, the same fit's Hessian is singular."""
    rows = loglink_rows(seed=1, insts=6, draws=2, sd_u=0.5, sd_w=0.0)
    base = {"a": -0.2, "b": -0.5, "sigma": [0.3], "sd_instance": 0.45}
    held = gr.h1_fit(rows, {**base, "sd_draw": 0.02, "at_boundary": [], "held_flat": ["log_sd_draw"]}, points=21)
    assert held["use_u"] and held["use_w"] and held["held"] == ["draw"] and len(held["x"]) == 5
    assert np.abs(held["hessian"][held["names"].index("draw")]).max() < gr.FLAT_CURV  # flat at the optimum
    nodraw = gr.h1_fit(rows, {**base, "sd_draw": 0.0, "at_boundary": ["log_sd_draw"], "held_flat": []}, points=21)
    with pytest.raises(gr.G3Error, match="not positive definite"):
        gr.h1_fit(rows, {**base, "sd_draw": 0.02, "at_boundary": [], "held_flat": []}, points=21)
    t = gr.TestResult("h1_slope", gr.CLAIMS["h1_slope"], gr.Boot(None, []), gr.Wald(held["b"], held["se"], held["df"]))
    ch = gr.Checks()
    ch.put("h1_slope", "mixed.fit", gr.agree_fit(t, {"point": nodraw["b"], "se": nodraw["se"], "df": nodraw["df"]}, {}))
    assert ch.by_line["h1_slope"]["mixed.fit"] == {"ok": True}
    # the report-only codes (own choice 11): which start was kept, and the fixed start's end on its plateau
    assert held["kept_start"] in ("module_start", "fixed_start")
    assert held["fixed_start"] == "fixed_start_sd_on_plateau"  # no draw effect: the fixed start's draw SD collapses
    assert gr.h1_fit(rows, {**base, "sd_draw": 0.0, "at_boundary": ["log_sd_draw"], "held_flat": []}, points=21,
                     use_fixed=False)["fixed_start"] == "fixed_start_not_run"


# ============================================================================================== comparisons
def fresh_checks() -> gr.Checks:
    return gr.Checks()


def test_own_rows_compare_true(world):
    ch = fresh_checks()
    for t, row in zip([world.tests[n] for n in gr.FAMILY], world.rows):
        gr.compare_test(ch, t, row, copy.deepcopy(row))
    for m, row in zip([world.members[n] for n in gr.MEMBERS], world.member_rows):
        gr.compare_member(ch, m, row, copy.deepcopy(row), {"seed_labels": dict(gr.SEED_LABELS)})
    for line in (*gr.FAMILY, *gr.MEMBERS, gr.LINE_HOLM_BOOT, gr.LINE_HOLM_MIXED, gr.LINE_BH):
        assert ch.ok(line), line


@pytest.mark.parametrize("change,line,sub,reason", [
    (lambda r: r["bootstrap"].__setitem__("point", r["bootstrap"]["point"] + 2e-9), "h2_share", "bootstrap.point",
     "differs"),
    (lambda r: r.__setitem__("status", r["status"] + " (changed)"), "h2_share", "status", "differs"),
    (lambda r: r["bootstrap"].__setitem__("rank", r["bootstrap"]["rank"] + 1), "holm bootstrap", "h2_share.rank",
     "differs"),
    (lambda r: r["bootstrap"].pop("undefined_share"), "h2_share", "bootstrap.undefined_share", "absent_in_runner"),
    (lambda r: r["bootstrap"].__setitem__("multiplicity", 2), "h2_share", "bootstrap.multiplicity",
     "absent_in_rederivation"),
    (lambda r: r["mixed"].__setitem__("point", r["mixed"]["point"] + 1e-3), "h2_share", "mixed.fit",
     "outside_tolerance"),
    (lambda r: r["claim"].__setitem__("lo", 0.1), "h2_share", "claim", "differs"),
    (lambda r: r.__setitem__("not_testable", ["mixed"]), "h2_share", "not_testable", "differs"),  # 15.1 item 5
    (lambda r: r["bootstrap"].__setitem__("interval", {"lo": 0.0, "hi": 1.0}), "holm bootstrap", "h2_share.interval",
     "differs"),
])
def test_one_field_changes_compare_false(world, change, line, sub, reason):
    i = gr.FAMILY.index("h2_share")
    t, mine = world.tests["h2_share"], world.rows[i]
    runner = copy.deepcopy(mine)
    change(runner)
    ch = fresh_checks()
    gr.compare_test(ch, t, mine, runner)
    assert ch.by_line[line][sub] == {"ok": False, "reason": reason}
    assert not ch.ok(line)


@pytest.mark.parametrize("name,shift,scale", [("h2_share", 5e-6, 1.0005), ("h1_slope", 5e-4, 1.02)])
def test_mixed_point_and_se_inside_section_10s_tolerances_compare_true(world, name, shift, scale):
    """The review's point 9: a linear model's point within 1e-5 + 1e-4·|β| and se within 1e-3·se, and H1's b within
    1e-3 and se within 0.05·se, compare true with no reason."""
    i = gr.FAMILY.index(name)
    t, mine = world.tests[name], world.rows[i]
    runner = copy.deepcopy(mine)
    runner["mixed"]["point"] += shift
    runner["mixed"]["se"] *= scale
    ch = fresh_checks()
    gr.compare_test(ch, t, mine, runner)
    assert ch.by_line[name]["mixed.fit"] == {"ok": True}
    assert ch.ok(name) and ch.ok(gr.LINE_HOLM_MIXED)


def test_replicate_arrays_compare_element_by_element():
    """The review's point 3: null is NaN, two NaNs agree, otherwise |a − b| ≤ 1e-9."""
    mine = np.array([0.5, np.nan, -1.25])
    assert gr.agree_replicates([0.5, None, -1.25], mine) == (True, None)
    assert gr.agree_replicates([0.5 + 9e-10, None, -1.25], mine) == (True, None)
    for bad in ([0.5 + 2e-9, None, -1.25], [0.5, 0.0, -1.25], [0.5, None], [0.5, None, -1.25, 1.0],
                [0.5, None, True], [0.5, None, "x"], [0.5, None, float("inf")], {"0": 0.5}):
        assert gr.agree_replicates(bad, mine) == (False, "differs"), bad
    assert gr.agree_replicates(gr.MISSING, mine) == (False, "absent_in_runner")


def wald_tests(f0_point=0.1) -> dict:
    """Eight tests with plain evidence; H2's share and F0 against F1 have equal mixed p-values (a tie in Holm)."""
    boot = gr.Boot(0.3, np.linspace(0.1, 0.5, 199))
    mixed = {"h1_slope": gr.Wald(-0.5, 0.02, 9), "h2_share": gr.Wald(0.1, 0.05, 10),
             "tpe_contrast": gr.Wald(0.0, 0.1, 10), "h3_n200": gr.Wald(0.2, 0.05, 9, multiplicity=2),
             "h3_n2000plus": gr.Wald(0.0, 0.01, 9), "f0_f1": gr.Wald(f0_point, 0.05, 10), "tau": None,
             "h4_cut": gr.Wald(0.5, 0.1, 5, condition_point=0.4)}
    extra = {"h3_n200": {"chosen_at_point": "split_validation", "mixed": {"chosen": "split_validation"}},
             "h3_n2000plus": {"chosen_at_point": "train_cv", "mixed": {"chosen": "train_cv"}},
             "tau": {"tau_gates": list(gr.TAU_GATES)}, "h4_cut": {"gate": "llm_judge"}}
    return {n: gr.TestResult(n, gr.CLAIMS[n], boot, mixed[n], copy.deepcopy(extra.get(n, {}))) for n in gr.FAMILY}


def test_a_holm_rank_swap_within_the_fit_tolerance_gets_its_own_reason():
    """The review's point 6 (report-only): two mixed p-values tie here; the runner's F0 point, 5e-6 higher (inside
    section 10's tolerance), puts F0 before H2 in its Holm run. The holm-mixed sub-checks stay false, with the
    reason ``differs_within_fit_tolerance``; a runner Holm field this file's Holm cannot reproduce keeps ``differs``."""
    mine_t, runner_t = wald_tests(), wald_tests(0.1 + 5e-6)
    mine_rows, _, _ = gr.my_test_rows(mine_t)
    runner_rows, _, _ = gr.my_test_rows(runner_t)
    by_name = {r["name"]: r for r in runner_rows}
    ch = fresh_checks()
    for t, mine in zip(mine_t.values(), mine_rows):
        gr.compare_test(ch, t, mine, by_name[t.name])
    assert ch.by_line["f0_f1"]["mixed.fit"] == {"ok": True}
    bad = {k for k, v in ch.by_line[gr.LINE_HOLM_MIXED].items() if not v["ok"]}
    assert {"h2_share.rank", "f0_f1.rank"} <= bad
    assert gr.runner_holm_reproduced(mine_t, by_name)
    gr.mark_within_fit(ch, mine_t, by_name)
    assert all(ch.by_line[gr.LINE_HOLM_MIXED][k] == {"ok": False, "reason": "differs_within_fit_tolerance"}
               for k in bad)
    assert not ch.ok(gr.LINE_HOLM_MIXED)  # the line's rule is unchanged
    wrong = copy.deepcopy(by_name)
    wrong["h1_slope"]["mixed"]["rank"] = 7
    ch = fresh_checks()
    for t, mine in zip(mine_t.values(), mine_rows):
        gr.compare_test(ch, t, mine, wrong[t.name])
    assert not gr.runner_holm_reproduced(mine_t, wrong)
    gr.mark_within_fit(ch, mine_t, wrong)
    assert ch.by_line[gr.LINE_HOLM_MIXED]["h1_slope.rank"] == {"ok": False, "reason": "differs"}


def test_member_field_changes_and_absent_on_both_sides(world):
    i = gr.MEMBERS.index("m03")
    m, mine = world.members["m03"], world.member_rows[i]
    for change, line, sub, reason in (
            (lambda r: r.__setitem__("p", r["p"] + 2e-9), "m03", "p", "differs"),
            (lambda r: r.__setitem__("p_bh", r["p_bh"] + 2e-9), "bh", "m03.p_bh", "differs"),
            (lambda r: r["extra"].__setitem__("n_pairs", 99), "m03", "extra.n_pairs", "differs"),
            (lambda r: r["extra"].pop("instances"), "m03", "extra.instances", "absent_in_runner"),  # 15.1 item 7
            (lambda r: r["evidence"].__setitem__("ci95", {"lo": r["evidence"]["ci95"][0],
                                                          "hi": r["evidence"]["ci95"][1]}),
             "m03", "evidence.ci95", "differs")):  # 15.1 item 9: never an object
        runner = copy.deepcopy(mine)
        change(runner)
        ch = fresh_checks()
        gr.compare_member(ch, m, mine, runner, {})
        assert ch.by_line[line][sub] == {"ok": False, "reason": reason}
    runner = copy.deepcopy(mine)
    runner["extra"].update(usable_cells=1, B=5)  # other keys of the runner's extra are not compared
    ch = fresh_checks()
    gr.compare_member(ch, m, mine, runner, {})
    assert ch.ok("m03") and "extra.usable_cells" not in ch.by_line["m03"]
    m2 = world.member_rows[gr.MEMBERS.index("m02")]
    runner = copy.deepcopy(m2)
    runner["extra"]["status"] = "untested"
    ch = fresh_checks()
    gr.compare_member(ch, world.members["m02"], m2, runner, {})
    assert ch.by_line["m02"]["extra.status"] == {"ok": False, "reason": "differs"}
    assert gr.agree_num(gr.MISSING, gr.MISSING) == (True, None)
    assert gr.agree_num(None, None) == (True, None)
    assert gr.agree_num(10 ** 400, 1.0) == (False, "differs")
    assert gr.agree_exact(1.0, 1) == (False, "differs") and gr.agree_exact(True, 1) == (False, "differs")


def test_claims_have_exactly_the_five_keys():
    """15.1 item 3."""
    assert gr.CLAIMS["h4_cut"].to_json() == {"kind": "nonzero", "lo": None, "hi": None, "point_at_least": 0.3,
                                             "side": "positive"}
    assert gr.MEMBER_CLAIMS["m08"].to_json() == {"kind": "nonzero", "lo": None, "hi": None, "point_at_least": None,
                                                 "side": None}
    assert gr.CLAIMS["h2_share"].to_json() == {"kind": "at_least", "lo": 0.0, "hi": None, "point_at_least": None,
                                               "side": None}
    assert gr.CLAIMS["h3_n2000plus"].to_json()["hi"] == 0.05 and gr.CLAIMS["h3_n2000plus"].to_json()["lo"] is None
    full = {"kind": "nonzero", "lo": None, "hi": None, "point_at_least": 0.3, "side": "positive"}
    assert gr.agree_claim(full, gr.nonzero(0.3, "positive")) == (True, None)
    assert gr.agree_claim({**full, "point_at_least": 0.3 + 2e-9}, gr.nonzero(0.3, "positive"))[0] is False
    assert gr.agree_claim({k: v for k, v in full.items() if k != "side"}, gr.nonzero(0.3, "positive"))[0] is False
    assert gr.agree_claim({**full, "extra": 1}, gr.nonzero(0.3, "positive"))[0] is False
    assert gr.agree_claim({**full, "side": "two-sided", "point_at_least": None}, gr.nonzero())[0] is False
    assert gr.agree_claim({**full, "kind": "at_most", "hi": 0.05, "point_at_least": None, "side": None},
                          gr.at_least(0.05))[0] is False


def test_b_values_refuse_a_non_standard_b_unless_dry():
    """15.1 item 2: B from inputs.json; a real run needs 20,000 / 2,000 and each export at 20,000."""
    def inputs(bp, bm):
        return {"B": {"primary_tests": bp, "members_1_4_8_17": bm}}

    def exp(B):
        return SimpleNamespace(rp=SimpleNamespace(index={"B": B}))

    std = (exp(20_000), exp(20_000))
    assert gr.b_values(inputs(20_000, 2_000), *std, False) == (20_000, 2_000)
    for args in ((inputs(199, 2_000), *std), (inputs(20_000, 157), *std),
                 (inputs(20_000, 2_000), exp(20_000), exp(40_000))):  # an export's B must be exactly 20,000
        with pytest.raises(gr.Refused) as e:
            gr.b_values(*args, False)
        assert e.value.code == "b_not_standard"
        assert gr.b_values(*args, True)  # a dry run takes it
    for bad in ({}, {"B": {"primary_tests": 199}}, inputs(199.0, 199), inputs(True, 199), inputs(0, 199)):
        with pytest.raises(gr.Refused) as e:
            gr.b_values(bad, *std, True)
        assert e.value.code == "b_unreadable"


def test_inputs_view_compares_15_1s_keys(world):
    ch = gr.Checks()
    gr.same_inputs(ch, world.w)
    assert ch.ok(gr.LINE_SAME), {k: v for k, v in ch.by_line[gr.LINE_SAME].items() if not v["ok"]}
    for change, sub in ((lambda d: d["exports"]["real"].__setitem__("B", 1), "exports.real.B"),
                        (lambda d: d["exports"]["scm"]["copies"].popitem(), "exports.scm.copies"),
                        (lambda d: d["top2"].__setitem__("sha256", "0" * 64), "top2.sha256"),
                        (lambda d: d["seed_labels"].__setitem__("m04", "g3-x"), "seed_labels"),
                        (lambda d: d["B"].__setitem__("tau", 1), "B"),
                        (lambda d: d["exports"]["scm"].pop("fingerprint"), "exports.scm.fingerprint")):
        w2 = copy.copy(world.w)
        w2.inputs = copy.deepcopy(world.w.inputs)
        change(w2.inputs)
        ch = gr.Checks()
        gr.same_inputs(ch, w2)
        assert not ch.by_line[gr.LINE_SAME][sub]["ok"], sub
    # a copy's path is not compared, nor are paths, raw_root, committed_root, current or b6_loop_list_sha256
    w2 = copy.copy(world.w)
    w2.inputs = copy.deepcopy(world.w.inputs)
    for v in w2.inputs["exports"]["scm"]["copies"].values():
        v["path"] = "elsewhere"
    w2.inputs.update(raw_root="x", committed_root="y", current={}, b6_loop_list_sha256="0" * 64)
    ch = gr.Checks()
    gr.same_inputs(ch, w2)
    assert ch.ok(gr.LINE_SAME)


# ============================================================================================== the command
EXPECTED_TRUE = [f"{line}: true" for line in gr.LINES]


def run_main(wd: TheWorld, capsys, argv=None) -> tuple[int, list[str], str]:
    code = gr.main(argv or wd.argv, h1_points=H1_POINTS_TEST)
    out = capsys.readouterr()
    return code, out.out.splitlines(), out.err


def test_the_command_agrees_with_its_own_results_and_prints_fixed_lines_only(world, capsys, tmp_path):
    code, lines, err = run_main(world, capsys)
    assert err == ""
    assert lines == EXPECTED_TRUE and code == 0
    folder = tmp_path / "g3-rederive" / "dry-rederive-1"
    report = json.loads((folder / "report.json").read_text("utf-8"))
    assert report["verdict"] is True and report["lines"][gr.LINE_ALL] is True
    assert (folder / "errors.txt").read_text("utf-8").startswith("g3_rederive: errors.txt")
    meta = json.loads((folder / "meta.json").read_text("utf-8"))
    assert meta["exit_reason"] == "done" and meta["tokens"] == 0 and meta["cost_usd"] == 0
    # the review's points 4 and 5: fixed codes and fixed strings only, no value
    codes = report["h1_reference"]
    assert set(codes) == {"kept_start", "fixed_start"} and codes["kept_start"] in ("module_start", "fixed_start")
    assert codes["fixed_start"] in ("fixed_start_sd_on_plateau", "fixed_start_no_sd_on_plateau",
                                    "fixed_start_not_run", "fixed_start_unknown")
    assert report["not_rederived"]["h1_reference"] == gr.H1_REFERENCE_TEXT
    assert report["not_rederived"]["always"] == list(gr.NOT_REDERIVED_ALWAYS)
    assert any("p_holm" in x for x in gr.NOT_REDERIVED_ALWAYS)
    assert any("tolerances" in x for x in gr.NOT_REDERIVED_ALWAYS)
    h1_checks = report["checks"]["h1_slope"]
    assert all(v["ok"] for v in h1_checks.values()) and "h1h2.replicates" in h1_checks
    # an existing output folder is refused: every line false, nothing rewritten
    before = (folder / "report.json").read_bytes()
    code, lines, err = run_main(world, capsys)
    assert code == 3 and lines == [f"{line}: false" for line in gr.LINES] and err == ""
    assert (folder / "report.json").read_bytes() == before


def test_a_changed_runner_point_makes_its_line_false(world, capsys, tmp_path):
    doc = json.loads(world.paths["g3"].read_text("utf-8"))
    for r in doc["primary"]["tests"]:
        if r["name"] == "tpe_contrast":
            r["bootstrap"]["point"] += 2e-9
    changed = write_json(tmp_path / "g3-changed.json", doc)
    code, lines, err = run_main(world, capsys, argv_with(world, runner_output=changed, run_id="dry-rederive-2"))
    assert code == 3 and err == ""
    want = [f"{line}: {'false' if line in ('tpe_contrast', gr.LINE_ALL) else 'true'}" for line in gr.LINES]
    assert lines == want
    report = json.loads((tmp_path / "g3-rederive" / "dry-rederive-2" / "report.json").read_text("utf-8"))
    assert report["checks"]["tpe_contrast"]["bootstrap.point"] == {"ok": False, "reason": "differs"}


def test_refusals_print_every_line_false(world, capsys, tmp_path):
    allfalse = [f"{line}: false" for line in gr.LINES]
    code, lines, err = run_main(world, capsys, argv_with(world, run_id="g3-rederive-real"))
    assert code == 3 and lines == allfalse and err == ""
    report = json.loads((tmp_path / "g3-rederive" / "g3-rederive-real" / "report.json").read_text("utf-8"))
    assert report["reasons"] == ["b_not_standard"]
    code, lines, _ = run_main(world, capsys, argv_with(world, runlist_sha256="0" * 64, run_id="dry-rederive-3"))
    assert code == 3 and lines == allfalse
    report = json.loads((tmp_path / "g3-rederive" / "dry-rederive-3" / "report.json").read_text("utf-8"))
    assert report["reasons"] == ["runlist_sha256"]
    code, lines, _ = run_main(world, capsys, ["--run-id", "dry-x"])  # missing arguments: nothing written
    assert code == 3 and lines == allfalse and not (tmp_path / "g3-rederive" / "dry-x").exists()


def test_a_runner_reported_fit_failure_is_not_rederived(world, capsys, tmp_path):
    doc = json.loads(world.paths["g3"].read_text("utf-8"))
    i = gr.FAMILY.index("f0_f1")
    row = doc["primary"]["tests"][i]
    row["mixed"] = {**{k: v for k, v in row["mixed"].items() if k not in ("se", "df")}, "point": None,
                    "failed": "did not converge"}
    # the runner's mixed Holm run with this test at p = 1, and its status, as this program computes them
    tests = dict(world.tests)
    tests["f0_f1"] = gr.TestResult("f0_f1", tests["f0_f1"].claim, tests["f0_f1"].boot,
                                   gr.MixedFailed("x"), dict(tests["f0_f1"].extra), {}, True)
    rows, _, _ = gr.my_test_rows(tests)
    for r_new, r_doc in zip(rows, doc["primary"]["tests"]):
        r_doc["status"] = r_new["status"]
        if r_doc["mixed"] is not None:
            r_doc["mixed"].update({k: r_new["mixed"][k] for k in gr.HOLM_MIXED_FIELDS})
    doc["primary"]["tests"][i]["mixed"].update({k: rows[i]["mixed"][k] for k in ("p", "p_holm", "interval")})
    changed = write_json(tmp_path / "g3-failed.json", doc)
    code, lines, _ = run_main(world, capsys, argv_with(world, runner_output=changed, run_id="dry-rederive-4"))
    assert "f0_f1: true (mixed not re-derived)" in lines and code == 0
    report = json.loads((tmp_path / "g3-rederive" / "dry-rederive-4" / "report.json").read_text("utf-8"))
    assert report["not_rederived"]["mixed"] == {"f0_f1": "not supported (mixed model failed)"}


def test_a_mixed_side_failure_leaves_the_bootstrap_holm_run_compared(world, capsys, tmp_path, monkeypatch):
    """The review's point 2 (own choice 10): H1's reference fit raises. Only H1's mixed side is not computed: the
    bootstrap Holm run is made and compared in full, ``holm mixed`` is false, every test's status is a false
    ``not_computed`` sub-check (it needs both Holm runs), and ``not_testable`` is still compared."""
    def boom(*a, **k):
        raise gr.G3Error("a reference fit that raises")

    monkeypatch.setattr(gr, "h1_fit", boom)
    code, lines, err = run_main(world, capsys, argv_with(world, run_id="dry-rederive-5"))
    assert code == 3 and err == ""
    want = {**{line: "true" for line in gr.LINES},
            **{line: "false" for line in (*gr.FAMILY, gr.LINE_HOLM_MIXED, gr.LINE_ALL)}}
    assert lines == [f"{line}: {want[line]}" for line in gr.LINES]
    report = json.loads((tmp_path / "g3-rederive" / "dry-rederive-5" / "report.json").read_text("utf-8"))
    ck = report["checks"]
    assert ck["h1_slope"]["mixed"] == {"ok": False, "reason": "not_computed"}
    assert ck["h1_slope"]["not_testable"] == {"ok": False, "reason": "not_computed"}
    assert ck[gr.LINE_HOLM_MIXED]["computed"] == {"ok": False, "reason": "not_computed"}
    assert ck[gr.LINE_HOLM_MIXED]["h1_slope.mixed"] == {"ok": False, "reason": "not_computed"}
    for name in gr.FAMILY:
        assert ck[name]["status"] == {"ok": False, "reason": "not_computed"}, name
        assert ck[name]["bootstrap.interval_check"]["ok"], name
        assert {k: v for k, v in ck[name].items() if not v["ok"]}.keys() <= {"status", "mixed", "not_testable"}, name
        if name != "h1_slope":
            assert ck[name]["not_testable"] == {"ok": True}, name
    assert all(v["ok"] for v in ck[gr.LINE_HOLM_BOOT].values()) and "h4_cut.passed" in ck[gr.LINE_HOLM_BOOT]
    assert report["h1_reference"] == {"kept_start": "not_computed"}


def test_a_changed_h1h2_replicate_makes_its_line_false(world, capsys, tmp_path):
    """The review's point 3: one element of the H1/H2 file's H2-share array 2e-9 off (with ``inputs.json``'s sha256
    of the file updated, so that "same inputs" stays true)."""
    doc = json.loads(world.paths["h1h2"].read_text("utf-8"))
    reps = doc["readings"]["primary"]["tests"]["h2_share"]["bootstrap"]["replicates"]
    j = next(k for k, v in enumerate(reps) if v is not None)
    reps[j] += 2e-9
    changed = write_json(tmp_path / "h1h2-changed.json", doc)
    inputs = json.loads(world.paths["inputs"].read_text("utf-8"))
    inputs["h1h2"]["sha256"] = sha(changed)
    inputs_path = write_json(tmp_path / "inputs-changed.json", inputs)
    code, lines, err = run_main(world, capsys, argv_with(world, h1h2_output=changed, runner_inputs=inputs_path,
                                                         run_id="dry-rederive-6"))
    assert code == 3 and err == ""
    assert lines == [f"{line}: {'false' if line in ('h2_share', gr.LINE_ALL) else 'true'}" for line in gr.LINES]
    report = json.loads((tmp_path / "g3-rederive" / "dry-rederive-6" / "report.json").read_text("utf-8"))
    assert report["checks"]["h2_share"]["h1h2.replicates"] == {"ok": False, "reason": "differs"}
    assert report["checks"]["h1_slope"]["h1h2.replicates"] == {"ok": True}

