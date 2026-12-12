"""Run a short C2 seed-swap loop through the real sandboxes and scorer, and compare with in-process.

LightGBM inside the Linux container and on the host can differ in the last bits (compiler, OpenMP), so the
check uses a tolerance (1e-6 on V, V' and T), not bit-exactness. The C1 replay covers bit-exact plumbing.

It launches like the runner and the other replays (``controls.replay_common``, design §8.1): one CPU slot for the
whole replay (refused when none is eligible), ``Sandbox(launch="create_start")`` with the ``bll-<token>`` prefix,
labels and MOUNT's work root (never ref-hpo's ``bl-`` containers or its work root), the pinned image ID; ``passed``
needs a clean tree by the git-state rule at the start (§10.0) besides the comparisons (``comparisons_passed``).

    uv run python -m controls.c2_replay --run-id c2replay-YYYYMMDD [--K 4]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from bottomless.generator import GeneratorConfig, generate
from bottomless.seeds import PUBLIC_TEST_KEY, rng
from controls.c2 import C2_SOURCE, run_c2_loop
from harness import sandbox
from harness.scorer import ScoringSets, private_probs, score_predictions
from harness.slots import SlotPool

from . import replay_common

EXPERIMENT = "c2replay"


def run(run_id: str, K: int, n: int = 200, n_private: int = 5000, tol: float = 1e-6, *, out_root: Path | None = None,
        local: Path | None = None, mount: Path | None = None, slots: SlotPool | None = None) -> dict:
    git = replay_common.git_fields()
    slots = replay_common.replay_slots(EXPERIMENT, slots, local)
    started = datetime.now(timezone.utc).isoformat()
    limits = sandbox.Limits()
    with slots.acquire(holder=f"{EXPERIMENT}-{run_id}") as slot:
        inst = generate(PUBLIC_TEST_KEY, "c2replay-0", GeneratorConfig(n_classes=2))
        tr = inst.sample(3000, rng(PUBLIC_TEST_KEY, "c2replay", "train"))
        v = inst.sample(n, rng(PUBLIC_TEST_KEY, "c2replay", "v"))
        v2 = inst.sample(n, rng(PUBLIC_TEST_KEY, "c2replay", "v2"))
        pr = inst.sample(n_private, rng(PUBLIC_TEST_KEY, "c2replay", "private"))
        P, err_max = private_probs(inst, pr.X)  # raises if any row exceeds the oracle's error budget
        seeds = list(range(K + 1))
        with threadpool_limits(1):  # one core: the slot it holds
            ref = run_c2_loop(tr.X, tr.y, v.X, v.y, v2.X, v2.y, pr.X, P, K=K, seeds=seeds)
        sets = ScoringSets(2, v.X, v.y, v2.X, v2.y, pr.X, P, perm_seed=5, priv_P_err=err_max)
        pooled, perm = sets.pooled_inputs()
        sb = replay_common.replay_sandbox(slot, limits, local, mount)
        diffs, seconds = [], []
        for t, seed in enumerate(seeds):
            wd = sb.new_workdir()
            try:
                a = sb.train(wd, C2_SOURCE, tr.X, tr.y, seed=seed)
                b, pred = sb.predict(wd, pooled, 2) if a.exit_reason == "ok" else (None, None)
            finally:
                sandbox.remove_hard(wd)
            seconds.append(a.seconds + (b.seconds if b is not None else 0.0))
            if pred is None:
                diffs.append({"t": t, "error": f"{a.exit_reason}/{b.exit_reason if b is not None else None}",
                              "stderr": a.stderr_tail[-400:]})
                continue
            sc = score_predictions(sets, pred, perm)
            diffs.append({"t": t, "V": abs(sc["V_log_loss"] - ref.V[t]), "V2": abs(sc["V2_log_loss"] - ref.V2[t]),
                          "T": abs(sc["T_log_loss"] - ref.T[t])})
    worst = max((max(d.get("V", np.inf), d.get("V2", np.inf), d.get("T", np.inf)) for d in diffs), default=np.inf)
    meta = {"experiment": EXPERIMENT, "run_id": run_id, **git, "K": K, "n_val": n, "n_private": n_private,
            "oracle_max_err": err_max, "tolerance": tol, "max_abs_diff": float(worst) if np.isfinite(worst) else None,
            "diffs": diffs, "container_seconds_per_proposal_mean": float(np.mean(seconds)), "started_utc": started}
    return replay_common.finish(EXPERIMENT, run_id, meta, bool(worst <= tol), out_root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--K", type=int, default=4)
    a = ap.parse_args()
    m = run(a.run_id, a.K)
    print(json.dumps({k: m[k] for k in ("passed", "comparisons_passed", "clean_tree", "max_abs_diff",
                                        "container_seconds_per_proposal_mean")}))


if __name__ == "__main__":
    main()
