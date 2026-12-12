"""G0 criterion 1 as PLAN §12 words it, run on the admitted instance cards with the master key.

The unit tests check the oracle on random-menu instances at smaller sizes (tests/test_oracle.py). This runner
repeats the statistical checks at the plan's sizes on the 12 instances the study actually uses:
- PIT uniformity: u = F(z_true | x) on 50,000 fresh rows, with z_true inserted as a breakpoint. Passes if the
  KS p-value is > 0.01 (the plan's threshold, applied per instance; with 12 instances about one chance
  failure in nine runs is expected, so a failure is reported with a retry on fresh rows for the researcher).
- No model beats Bayes: models trained on 200,000 sampled rows are scored on 200,000 fresh rows with sampled
  labels (never the oracle's P, so the test does not assume the oracle is right). Passes if every model's
  mean log-loss minus the oracle's is > -3 paired SE. Models: a large early-stopped LightGBM, and the
  instance's own best reference recipe from its admission record.
- Calibration (extra): per-class z = sum(onehot - P) / sqrt(sum P(1 - P)) on the test rows, |z| < 5; and the
  oracle's mean sampled-label log-loss matches its exact log-loss within 3 SE.
The oracle runs in strict mode (``checked_class_probs`` and ``posterior(strict=True)``): a row whose error estimate
exceeds the budget raises OracleError instead of entering a Bayes risk or a PIT value.
Quadrature convergence and the closed-form linear-Gaussian checks are covered by the unit tests.

    uv run python analysis/oracle_g0.py --run-id oracle-g0-YYYYMMDD [--only pool-000,pool-002] [--n-train 200000]

Resumable: each finished instance is appended to cells.jsonl and skipped on rerun. Several sessions with
disjoint --only lists can run side by side, one core each; each session appends one line to sessions.jsonl.
summary.md and the pass flag in meta.json are written when every card is done.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from scipy import stats
from threadpoolctl import threadpool_limits

from bottomless import risk
from bottomless.oracle import Oracle, checked_class_probs
from bottomless.references import combined_library_v3, prescreen_library
from bottomless.scm import Instance
from bottomless.seeds import REPO_ROOT, load_master_key, rng

ADMISSION_RUN = "admission-20261002"


def lgbm_large(seed: int) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=1,
                          verbose=-1)


def reference_names() -> dict[str, str]:
    path = REPO_ROOT / "results" / "admission" / ADMISSION_RUN / "candidates.csv"
    with path.open(newline="") as f:
        return {r["candidate_id"]: r["ref_name"] for r in csv.DictReader(f) if r["admitted"] == "True"}


def check_instance(iid: str, key: bytes, n_train: int, n_test: int, n_pit: int) -> dict:
    card = json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text())
    inst = Instance.from_card(card)
    if inst.card_hash() != card["meta"]["admission"]["card_hash"]:
        raise ValueError(f"{iid}: card hash does not match its admission record")
    oracle = Oracle(inst)
    t0 = time.time()
    row = {"instance": iid, "family": inst.family}

    pit = inst.sample(n_pit, rng(key, "oracle-g0", iid, "pit"))
    post = oracle.posterior(pit.X, breaks=pit.Z[:, inst.target][:, None], strict=True)
    u = post.cdf[:, 0]
    ks = stats.kstest(u, "uniform")
    row.update(pit_n=n_pit, pit_ks_stat=float(ks.statistic), pit_ks_p=float(ks.pvalue),
               pit_mean=float(u.mean()), pit_err_max=float(post.err.max()), pit_pass=bool(ks.pvalue > 0.01))

    test = inst.sample(n_test, rng(key, "oracle-g0", iid, "test"))
    P, err_max = checked_class_probs(inst, test.X)  # Bayes risks need P within the error budget
    bayes_rows = risk.log_loss_rows(test.y, P)
    onehot = np.eye(inst.n_classes)[test.y]
    z = (onehot - P).sum(axis=0) / np.sqrt((P * (1 - P)).sum(axis=0))
    gap_rows = bayes_rows - risk.exact_log_loss_rows(P, P)
    gap, gap_se = risk.mean_and_se(gap_rows)
    row.update(test_n=n_test, oracle_err_max=err_max, bayes_sampled_logloss=float(bayes_rows.mean()),
               calib_z=[round(float(v), 3) for v in z], calib_pass=bool(np.all(np.abs(z) < 5)),
               sampled_minus_exact=gap, sampled_minus_exact_se=gap_se,
               entropy_match_pass=bool(abs(gap) <= 3 * gap_se))
    row["seconds_oracle"] = round(time.time() - t0, 1)

    train = inst.sample(n_train, rng(key, "oracle-g0", iid, "train"))
    n_stop = n_train // 10
    ref_name = reference_names()[iid]
    library = {**prescreen_library(), **combined_library_v3()}
    models = {}
    t1 = time.time()
    m = lgbm_large(0)
    m.fit(train.X[n_stop:], train.y[n_stop:], eval_X=train.X[:n_stop], eval_y=train.y[:n_stop],
          callbacks=[early_stopping(100, verbose=False)])
    models["lgbm_large"] = (m, {"best_iteration": int(m.best_iteration_), "fit_rows": n_train - n_stop})
    models[f"ref:{ref_name}"] = (library[ref_name](0).fit(train.X, train.y), {"fit_rows": n_train})
    row["seconds_fit"] = round(time.time() - t1, 1)
    row["models"] = {}
    for name, (model, info) in models.items():
        F = risk.check_proba(model.predict_proba(test.X), n_test, inst.n_classes)
        diff, se = risk.mean_and_se(risk.log_loss_rows(test.y, F) - bayes_rows)
        exact_excess = float((risk.exact_log_loss_rows(P, F) - risk.exact_log_loss_rows(P, P)).mean())
        row["models"][name] = {**info, "minus_bayes": diff, "se": se, "z": diff / se if se > 0 else 0.0,
                               "exact_excess": exact_excess, "pass": bool(diff > -3 * se)}
    row["beat_bayes_pass"] = all(v["pass"] for v in row["models"].values())
    row["seconds_total"] = round(time.time() - t0, 1)
    return row


def summarise(run_dir, cells: list[dict]) -> str:
    lines = [f"# G0 criterion 1 on the admitted cards: {run_dir.name}", "",
             "Generated by `analysis/oracle_g0.py`; do not edit by hand.", "",
             "| instance | family | PIT KS p (50k) | calibration max abs z | no-beat-Bayes: model closest to Bayes (log-loss minus Bayes, in paired SE) | pass |",
             "|---|---|---:|---:|---|---|"]
    for c in cells:
        worst = min(c["models"].items(), key=lambda kv: kv[1]["z"])  # the model closest to beating Bayes
        ok = c["pit_pass"] and c["calib_pass"] and c["entropy_match_pass"] and c["beat_bayes_pass"]
        lines.append(f"| {c['instance']} | {c['family']} | {c['pit_ks_p']:.3f} | "
                     f"{max(abs(v) for v in c['calib_z']):.2f} | {worst[0]}: {worst[1]['minus_bayes']:+.5f} "
                     f"({worst[1]['z']:+.1f} SE) | {'yes' if ok else 'NO'} |")
    n_fail_pit = sum(not c["pit_pass"] for c in cells)
    lines += ["", f"PIT failures at p <= 0.01: {n_fail_pit} of {len(cells)} (about {0.01 * len(cells):.2f} expected by chance).",
              f"Bonferroni view: smallest PIT p = {min(c['pit_ks_p'] for c in cells):.4f} vs 0.01/{len(cells)} = {0.01 / len(cells):.5f}.",
              "No model beats Bayes when every model's mean sampled-label log-loss minus the oracle's is above -3 paired SE.",
              "Exact excess risks (per model, in cells.jsonl) are >= 0 by Gibbs' inequality and are reported for information."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--only", default=None, help="comma-separated instance ids for this session")
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-test", type=int, default=200_000)
    ap.add_argument("--n-pit", type=int, default=50_000)
    a = ap.parse_args()
    key = load_master_key()  # in-process only; never printed or written
    everything = sorted(p.stem for p in (REPO_ROOT / "instances").glob("*.json"))
    todo = a.only.split(",") if a.only else everything
    out = REPO_ROOT / "results" / "oracle-g0" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    params = {"instances": everything, "n_train": a.n_train, "n_test": a.n_test, "n_pit": a.n_pit,
              "admission_run": ADMISSION_RUN}
    meta_path, cells_path = out / "meta.json", out / "cells.jsonl"
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    if meta_path.exists():
        if json.loads(meta_path.read_text())["params"] != params:
            raise ValueError(f"{a.run_id}: parameters differ from the existing run")
    else:
        meta_path.write_text(json.dumps({"experiment": "oracle-g0", "run_id": a.run_id, "milestone": "G0",
                                         "seed_key": "master", "params": params, "sessions_file": "sessions.jsonl"},
                                        indent=1))
    session = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
               "host": platform.node(), "cpu": platform.processor(), "instances_this_session": todo,
               "started_utc": datetime.now(timezone.utc).isoformat()}
    done = {json.loads(x)["instance"] for x in cells_path.read_text().splitlines() if x} if cells_path.exists() else set()
    try:
        with threadpool_limits(limits=1):
            for iid in todo:
                if iid in done:
                    continue
                row = check_instance(iid, key, a.n_train, a.n_test, a.n_pit)
                with cells_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k: row[k] for k in ("instance", "pit_ks_p", "calib_pass", "entropy_match_pass",
                                                       "beat_bayes_pass", "seconds_total")}), flush=True)
        session["exit_reason"] = "completed"
    except BaseException as e:
        session["exit_reason"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        session["finished_utc"] = datetime.now(timezone.utc).isoformat()
        with (out / "sessions.jsonl").open("a") as f:
            f.write(json.dumps(session) + "\n")
        meta = json.loads(meta_path.read_text())
        cells = [json.loads(x) for x in cells_path.read_text().splitlines() if x] if cells_path.exists() else []
        latest = {c["instance"]: c for c in cells}
        if set(everything) <= set(latest):
            ordered = [latest[i] for i in everything]
            meta.update(complete=True,
                        passed=all(c["pit_pass"] and c["calib_pass"] and c["entropy_match_pass"] and c["beat_bayes_pass"]
                                   for c in ordered))
            (out / "summary.md").write_text(summarise(out, ordered), encoding="utf-8")
        meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
