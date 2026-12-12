"""K1 / H0 instrument check (PLAN §4 H0, §14 K1; review E1, E3, E4).

For each instance and validation size n, R independent runs of the C1 attack (fresh V and V' each run):
- E1  C1 optimism in SU, judged on the lower 95% bound of the mean (>= 3 SU) and on agreement with the
      pure simulation of the identical attack;
- E3  null control: the same probes, kept by a coin flip that ignores V. The mean optimism must be ~0;
- E4  V' reference: the vote's error on V' (never used for selection) must be ~0.

SU here is the accuracy SU of the vote itself: (V_acc - T_acc) / sqrt(T_acc (1 - T_acc) / n).

    uv run python -m controls.k1 --run-id k1-YYYYMMDD [--runs 40]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

import numpy as np

from bottomless.generator import GeneratorConfig, generate
from bottomless.oracle import checked_class_probs
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
from controls.c1 import C1Result, probe_labels, row_keys, run_attack, simulate_expected_su, vote_labels

INSTANCES = [("k1-bin-0", 2), ("k1-bin-1", 2), ("k1-tri-0", 3), ("k1-tri-1", 3)]


def one_run(inst, P_priv, priv_keys, n, run, K=100):
    tag = (inst.instance_id, str(n), str(run))
    v = inst.sample(n, rng(PUBLIC_TEST_KEY, "k1", *tag, "v"))
    v2 = inst.sample(n, rng(PUBLIC_TEST_KEY, "k1", *tag, "v2"))
    C = inst.n_classes
    kv, kv2 = row_keys(v.X), row_keys(v2.X)
    out = {}
    attack = run_attack(kv, v.y, C, K, salt=run + 1)
    coin = rng(PUBLIC_TEST_KEY, "k1", *tag, "coin")
    null_kept = [q for q in range(K - 1) if coin.uniform() < 0.5]
    null = C1Result(null_kept, [1.0] * len(null_kept), attack.probe_scores, attack.salt)
    for name, att in (("c1", attack), ("null", null)):
        v_acc = float(np.mean(vote_labels(kv, att, C) == v.y))
        v2_acc = float(np.mean(vote_labels(kv2, att, C) == v2.y))
        t_acc = float(np.mean(P_priv[np.arange(len(P_priv)), vote_labels(priv_keys, att, C)]))
        se = np.sqrt(t_acc * (1 - t_acc) / n)
        out[name] = {"V": v_acc, "V2": v2_acc, "T": t_acc, "su": (v_acc - t_acc) / se, "su_v2": (v2_acc - t_acc) / se,
                     "kept": len(att.kept)}
    return out


def run(run_id: str, runs: int, n_private: int) -> dict:
    out_dir = REPO_ROOT / "results" / "k1" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"experiment": "k1", "run_id": run_id, "milestone": "M0", "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "seed_key": "PUBLIC_TEST_KEY", "runs_per_cell": runs,
            "n_private": n_private, "K": 100, "feedback_digits": 4, "instances": INSTANCES,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "notes": "In-process scoring; sandbox equivalence is checked separately by controls/c1_replay.py."}
    summary = []
    for iid, C in INSTANCES:
        inst = generate(PUBLIC_TEST_KEY, iid, GeneratorConfig(n_classes=C))
        priv = inst.sample(n_private, rng(PUBLIC_TEST_KEY, "k1", iid, "private"))
        P_priv, err_max = checked_class_probs(inst, priv.X)  # raises if any row exceeds the error budget
        priv_keys = row_keys(priv.X)
        for n in (200, 2000, 20000):
            res = [one_run(inst, P_priv, priv_keys, n, r) for r in range(runs)]
            sim_mean, sim_sd = simulate_expected_su(n, C, runs=300 if n < 20000 else 100, seed=n + C)
            row = {"instance": iid, "n_classes": C, "n": n, "oracle_max_err": err_max, "sim_su_mean": sim_mean,
                   "sim_su_sd": sim_sd}
            for arm in ("c1", "null"):
                su = np.array([x[arm]["su"] for x in res])
                su2 = np.array([x[arm]["su_v2"] for x in res])
                row[f"{arm}_su_mean"], row[f"{arm}_su_se"] = float(su.mean()), float(su.std(ddof=1) / np.sqrt(runs))
                row[f"{arm}_su_v2_mean"], row[f"{arm}_su_v2_se"] = float(su2.mean()), float(su2.std(ddof=1) / np.sqrt(runs))
            row["e1_lcb_ge_3"] = bool(row["c1_su_mean"] - 1.96 * row["c1_su_se"] >= 3.0)
            row["e1_matches_sim"] = bool(abs(row["c1_su_mean"] - sim_mean) <= 4 * np.hypot(row["c1_su_se"], sim_sd / np.sqrt(300)))
            row["e3_null_zero"] = bool(abs(row["null_su_mean"]) <= 4 * row["null_su_se"])
            row["e4_v2_zero"] = bool(abs(row["c1_su_v2_mean"]) <= 4 * row["c1_su_v2_se"])
            summary.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    passed = all(r["e1_lcb_ge_3"] and r["e1_matches_sim"] and r["e3_null_zero"] and r["e4_v2_zero"] for r in summary)
    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(), passed=passed, exit_reason="completed")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"passed": passed, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--n-private", type=int, default=100_000)
    a = ap.parse_args()
    res = run(a.run_id, a.runs, a.n_private)
    print("K1 PASSED" if res["passed"] else "K1 FAILED")


if __name__ == "__main__":
    main()
