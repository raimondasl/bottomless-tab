"""K1 / H0 instrument check for gate G0 (PLAN §4 H0, §12 G0 item 2, §14 K1; definition 2).

Runs on admitted instances, loaded from their canonical cards in instances/, using the master key, 1e6
private rows and per-run salts. For each instance and each n in {200, 2k, 20k}, R runs, each with a fresh V
and V' nested from one 20k draw (definition 6):
- E1 (binding) C1-acc, accuracy feedback: the lower 95% bound of the mean SU is >= 3, and the mean agrees
  with the pure simulation of the identical attack.
- E3 coin-flip null: the same probes, kept regardless of V. Mean SU ~ 0.
- E4 V' reference: the C1-acc vote's optimism measured on V'. Mean ~ 0.
- C1-ll (known answer, not binding): the log-loss attack agrees with its own simulation.

    uv run python -m controls.k1_g0 --run-id k1-g0-YYYYMMDD [--instances pool-000,pool-002,...] [--runs 40]

Resumable: each finished (instance, n) cell is appended to cells.jsonl, and a rerun with the same run id and
parameters skips finished cells. One invocation per instance keeps each run short. meta.json keeps a session
per invocation; summary.json and the pass flags are written once every expected cell exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
from threadpoolctl import threadpool_limits

from bottomless import risk
from bottomless.oracle import checked_class_probs
from bottomless.scm import Instance
from bottomless.seeds import REPO_ROOT, load_master_key, rng
from controls.c1 import (C1Result, ll_su, row_keys, run_attack, run_attack_ll, simulate_expected_su,
                         simulate_expected_su_ll, soft_proba, vote_labels, vote_signs)

NS = (200, 2000, 20000)
EPS_LL = 0.1


def load_card(instance_id: str) -> Instance:
    card = json.loads((REPO_ROOT / "instances" / f"{instance_id}.json").read_text())
    inst = Instance.from_card(card)
    if inst.card_hash() != card["meta"]["admission"]["card_hash"]:
        raise ValueError(f"{instance_id}: card hash does not match its admission record")
    return inst


def acc_su(v_acc: float, t_acc: float, n: int) -> float:
    return (v_acc - t_acc) / np.sqrt(t_acc * (1 - t_acc) / n)


def run(run_id: str, instance_ids: list[str], runs: int, n_private: int, all_instances: list[str]) -> dict:
    key = load_master_key()
    out = REPO_ROOT / "results" / "k1" / run_id
    out.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    params = {"instances": all_instances, "runs_per_cell": runs, "n_private": n_private, "K": 100,
              "feedback_digits": 4, "eps_ll": EPS_LL, "ns": list(NS)}
    meta_path, cells_path = out / "meta.json", out / "cells.jsonl"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["params"] != params:
            raise ValueError(f"{run_id}: parameters differ from the existing run")
    else:
        meta = {"experiment": "k1", "run_id": run_id, "milestone": "G0", "seed_key": "master", "params": params,
                "sessions": []}
    session = {"git_commit": git("rev-parse", "HEAD"),
               "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
               "instances_this_session": instance_ids, "started_utc": datetime.now(timezone.utc).isoformat()}
    meta["sessions"].append(session)
    meta_path.write_text(json.dumps(meta, indent=1))
    done = set()
    if cells_path.exists():
        done = {(c["instance"], c["n"]) for c in map(json.loads, cells_path.read_text().splitlines()) if c}
    summary = []
    t_start = time.time()
    try:
        for iid in instance_ids:
            if all((iid, n) in done for n in NS):
                continue
            inst = load_card(iid)
            priv = inst.sample(n_private, rng(key, "k1", iid, "private"))
            P, err_max = checked_class_probs(inst, priv.X)  # raises if any row exceeds the error budget
            pk = row_keys(priv.X)
            for n in NS:
                if (iid, n) in done:
                    continue
                res = {"acc": [], "acc_v2": [], "null": [], "ll": []}
                for r in range(runs):
                    big_v = inst.sample(max(NS), rng(key, "k1", iid, str(r), "v"))
                    big_v2 = inst.sample(max(NS), rng(key, "k1", iid, str(r), "v2"))
                    vX, vy, v2X, v2y = big_v.X[:n], big_v.y[:n], big_v2.X[:n], big_v2.y[:n]  # nested (definition 6)
                    vk, v2k = row_keys(vX), row_keys(v2X)
                    salt = 1000 * NS.index(n) + r + 1
                    att = run_attack(vk, vy, 2, salt=salt)
                    coin = rng(key, "k1", iid, str(n), str(r), "coin")
                    null_kept = [q for q in range(99) if coin.uniform() < 0.5]
                    null = C1Result(null_kept, [1.0] * len(null_kept), att.probe_scores, salt)
                    for name, a in (("acc", att), ("null", null)):
                        t_acc = float(np.mean(P[np.arange(len(P)), vote_labels(pk, a, 2)]))
                        res[name].append(acc_su(float(np.mean(vote_labels(vk, a, 2) == vy)), t_acc, n))
                        if name == "acc":
                            res["acc_v2"].append(acc_su(float(np.mean(vote_labels(v2k, a, 2) == v2y)), t_acc, n))
                    ll = run_attack_ll(vk, vy, eps=EPS_LL, salt=salt)
                    v_loss = float(risk.log_loss_rows(vy, soft_proba(vote_signs(vk, ll), EPS_LL)).mean())
                    t_loss = float(risk.exact_log_loss_rows(P, soft_proba(vote_signs(pk, ll), EPS_LL)).mean())
                    res["ll"].append(ll_su(v_loss, t_loss, EPS_LL, n))
                m = {k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in res.items()}
                sim_acc = simulate_expected_su(n, 2, runs=300 if n < 20000 else 100, seed=n)
                sim_ll = simulate_expected_su_ll(n, eps=EPS_LL, runs=300 if n < 20000 else 100, seed=n)
                band = lambda mean_se, sim, sims: abs(mean_se[0] - sim[0]) <= 4 * np.hypot(mean_se[1], sim[1] / np.sqrt(sims))
                row = {"instance": iid, "family": inst.family, "n": n, "oracle_max_err": f"{err_max:.2e}",
                       **{f"{k}_mean": round(v[0], 3) for k, v in m.items()}, **{f"{k}_se": round(v[1], 3) for k, v in m.items()},
                       "sim_acc_mean": round(sim_acc[0], 3), "sim_ll_mean": round(sim_ll[0], 3),
                       "e1_lcb_ge_3": bool(m["acc"][0] - 1.96 * m["acc"][1] >= 3.0),
                       "e1_matches_sim": bool(band(m["acc"], sim_acc, 300 if n < 20000 else 100)),
                       "e3_null_zero": bool(abs(m["null"][0]) <= 4 * m["null"][1]),
                       "e4_v2_zero": bool(abs(m["acc_v2"][0]) <= 4 * m["acc_v2"][1]),
                       "ll_matches_sim": bool(band(m["ll"], sim_ll, 300 if n < 20000 else 100))}
                with cells_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        session["exit_reason"] = "completed"
    except BaseException as e:
        session["exit_reason"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        session.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.time() - t_start, 1))
        cells = [json.loads(x) for x in cells_path.read_text().splitlines()] if cells_path.exists() else []
        expected = {(i, n) for i in all_instances for n in NS}
        if {(c["instance"], c["n"]) for c in cells} >= expected:
            summary = sorted((c for c in cells if (c["instance"], c["n"]) in expected),
                             key=lambda c: (all_instances.index(c["instance"]), c["n"]))
            meta.update(k1_binding_passed=all(r["e1_lcb_ge_3"] and r["e1_matches_sim"] for r in summary),
                        controls_passed=all(r["e3_null_zero"] and r["e4_v2_zero"] for r in summary),
                        ll_known_answer_passed=all(r["ll_matches_sim"] for r in summary), complete=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
        meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--instances", required=True, help="comma-separated admitted instance ids (the full set)")
    ap.add_argument("--only", default=None, help="run just these instances this session (resumable)")
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--n-private", type=int, default=1_000_000)
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        everything = a.instances.split(",")
        m = run(a.run_id, a.only.split(",") if a.only else everything, a.runs, a.n_private, everything)
    print(json.dumps({k: m.get(k) for k in ("complete", "k1_binding_passed", "controls_passed", "ll_known_answer_passed")}))


if __name__ == "__main__":
    main()
