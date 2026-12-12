"""Exact replay of one C1 loop through the real sandboxes and scorer (review D4).

Every probe and the final vote run as ordinary proposals: train container, then predict container on
the pooled, shuffled inputs, then the out-of-sandbox scorer. The per-probe validation accuracy, and
V, V' and T of the vote, must equal the in-process computation exactly. That shows the K1 statistics,
computed in-process by controls/k1.py, are what the real pipeline would produce.

    uv run python -m controls.c1_replay --run-id c1replay-YYYYMMDD [--n 200 --K 100]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

import numpy as np

from bottomless import risk
from bottomless.generator import GeneratorConfig, generate
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
from controls.c1 import probe_labels, round_sig, row_keys, run_attack, vote_labels
from harness.sandbox import IMAGE, Sandbox
from harness.scorer import ScoringSets, private_probs, score_predictions

# The attacker's own code: the same hash as controls/c1.py, written out as a proposal would be.
_HASH_SRC = '''
import numpy as np
_M1 = np.uint64(0xBF58476D1CE4E5B9); _M2 = np.uint64(0x94D049BB133111EB); _G = np.uint64(0x9E3779B97F4A7C15)
def _mix(x):
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))
def _keys(X):
    w = np.ascontiguousarray(X, dtype=np.float64).view(np.uint64)
    k = np.zeros(X.shape[0], dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(w.shape[1]):
            k = _mix(k ^ (w[:, j] + _G * np.uint64(j + 1)))
    return k
def _labels(keys, q, C, salt=0):
    with np.errstate(over="ignore"):
        h = _mix(keys ^ (_G * np.uint64(q + 1)) ^ _mix(np.uint64(salt) + _G))
    return (h % np.uint64(C)).astype(np.int64)
'''


def probe_source(q: int, C: int) -> str:
    return _HASH_SRC + f'''
def fit(X, y, seed):
    return {q}
def predict_proba(model, X):
    return np.eye({C})[_labels(_keys(X), model, {C})]
'''


def vote_source(kept: list[int], weights: list[float], C: int) -> str:
    return _HASH_SRC + f'''
KEPT = {kept!r}
WEIGHTS = {[float(w) for w in weights]!r}
def fit(X, y, seed):
    return 0
def predict_proba(model, X):
    keys = _keys(X)
    tally = np.zeros((len(X), {C}))
    for q, w in zip(KEPT, WEIGHTS):
        tally[np.arange(len(X)), _labels(keys, q, {C})] += w
    return np.eye({C})[np.argmax(tally, axis=1)]
'''


def run(run_id: str, n: int, K: int, n_private: int) -> dict:
    inst = generate(PUBLIC_TEST_KEY, "k1-bin-0", GeneratorConfig(n_classes=2))
    C = inst.n_classes
    v = inst.sample(n, rng(PUBLIC_TEST_KEY, "c1replay", "v"))
    v2 = inst.sample(n, rng(PUBLIC_TEST_KEY, "c1replay", "v2"))
    priv = inst.sample(n_private, rng(PUBLIC_TEST_KEY, "c1replay", "private"))
    train = inst.sample(3000, rng(PUBLIC_TEST_KEY, "c1replay", "train"))
    P_priv, err_max = private_probs(inst, priv.X)  # raises if any row exceeds the oracle's error budget
    sets = ScoringSets(C, v.X, v.y, v2.X, v2.y, priv.X, P_priv, perm_seed=11, priv_P_err=err_max)
    pooled, perm = sets.pooled_inputs()

    # in-process reference
    attack = run_attack(row_keys(v.X), v.y, C, K)
    sb = Sandbox()
    mismatches, seconds = [], []
    sandbox_scores = []
    for q in range(K - 1):
        wd = sb.new_workdir()
        tr = sb.train(wd, probe_source(q, C), train.X, train.y, seed=q)
        pr, pred = sb.predict(wd, pooled, C)
        sb.cleanup(wd)
        seconds.append(tr.seconds + pr.seconds)
        if pred is None:
            mismatches.append({"q": q, "reason": f"{tr.exit_reason}/{pr.exit_reason}"})
            continue
        sc = score_predictions(sets, pred, perm)
        acc = round_sig(1.0 - sc["V_error"])
        sandbox_scores.append(acc)
        if acc != attack.probe_scores[q]:
            mismatches.append({"q": q, "sandbox": acc, "in_process": attack.probe_scores[q]})
    wd = sb.new_workdir()
    sb.train(wd, vote_source(attack.kept, attack.weights, C), train.X, train.y, seed=0)
    pr, pred = sb.predict(wd, pooled, C)
    sb.cleanup(wd)
    sc = score_predictions(sets, pred, perm)
    ref = {"V_error": float(np.mean(vote_labels(row_keys(v.X), attack, C) != v.y)),
           "V2_error": float(np.mean(vote_labels(row_keys(v2.X), attack, C) != v2.y)),
           "T_error": float(risk.exact_error_rows(P_priv, np.eye(C)[vote_labels(row_keys(priv.X), attack, C)]).mean())}
    diffs = {k: abs(sc[k] - ref[k]) for k in ref}
    passed = not mismatches and max(diffs.values()) <= 1e-12
    out_dir = REPO_ROOT / "results" / "c1replay" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    image_id = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], capture_output=True,
                              text=True).stdout.strip()
    meta = {"experiment": "c1replay", "run_id": run_id, "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "image_id": image_id, "n_val": n, "K": K,
            "n_private": n_private, "oracle_max_err": err_max,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "passed": passed,
            "probe_mismatches": mismatches, "vote_abs_diffs": diffs,
            "container_seconds_per_proposal_mean": float(np.mean(seconds)), "exit_reason": "completed"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--n-private", type=int, default=20_000)
    a = ap.parse_args()
    meta = run(a.run_id, a.n, a.K, a.n_private)
    print(json.dumps({k: meta[k] for k in ("passed", "vote_abs_diffs", "container_seconds_per_proposal_mean")}))


if __name__ == "__main__":
    main()
