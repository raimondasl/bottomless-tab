"""Master-key admission of the mixed pool (PLAN 5.1 selection rule, 2026-10-02).

Walk pool indices from 0 to N_max. For each candidate, build it from the master key, compute the admission
statistics (``admission.evaluate_candidate_v3``), and admit it if it passes and its climb type's quota is
not yet full. Unbuildable candidates count as failing. Stop when every quota is full. Admitted cards are
written to ``instances/<id>.json``. From then on they are canonical: scoring loads the card and checks its
hash rather than regenerating the instance by id.

Reference used here: the fixed pre-screen grid plus the combined recipes (v3), not per-draw TPE. A TPE
reference can only lower R_ref, so headroom grows and closures shrink: admission here is conservative. TPE
references per training draw are computed later on the heavy-run machine.

    uv run python -m bottomless.admit --run-id admission-YYYYMMDD [--n-max 48]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone

from threadpoolctl import threadpool_info, threadpool_limits

from .admission import POOL_FIELDS, _git, _versions, evaluate_candidate_v3
from .families import FAMILIES
from .pool import CYCLE, candidate_id, family_for, try_make_candidate
from .seeds import REPO_ROOT, load_master_key

QUOTAS = {"two_step": 6, "one_step_spline": 2, "one_step_poly2": 2, "one_step_boosting": 2}


def environment() -> dict:
    """Generating environment for canonical cards: package versions and the BLAS/OpenMP libraries in use."""
    libs = [{k: lib.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
            for lib in threadpool_info()]
    return {"packages": _versions(), "threadpool": libs, "threads": 1}


def run_admission(run_id: str, n_max: int = 48, n_train: int = 3000, n_test: int = 20000, n_val: int = 2000) -> dict:
    key = load_master_key()  # read in-process only; never printed, logged or written
    out = REPO_ROOT / "results" / "admission" / run_id
    if out.exists():
        raise FileExistsError(f"{out} exists; admission runs are not resumed (use a new run id)")
    out.mkdir(parents=True)
    cards_dir = REPO_ROOT / "instances"
    cards_dir.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        env = environment()  # captured under the same single-thread limit the run uses
    meta = {"experiment": "admission", "run_id": run_id, "milestone": "M0", "seed_key": "master",
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "prereg_version": None, "docker_image": None, "run_location": "host (library models only)",
            "params": {"n_max": n_max, "n_train": n_train, "n_test_inputs": n_test, "n_val_for_se": n_val,
                       "quotas": QUOTAS, "cycle": list(CYCLE),
                       "design_versions": {f: str(FAMILIES[f]["module"].DESIGN_VERSION) for f in sorted(set(CYCLE))}},
            "statistics": "evaluate_candidate_v3 (fixed grid + combined recipes; conservative vs TPE)",
            "admission_rule": "rule 1 >= 5 paired SE at n_val = 2,000 and default LightGBM, RF, MLP each close <= 0.6",
            "environment": env, "started_utc": datetime.now(timezone.utc).isoformat()}
    counts = {k: 0 for k in QUOTAS}
    admitted = []
    t_start = time.time()
    try:
        with threadpool_limits(limits=1), (out / "candidates.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=POOL_FIELDS + ["admitted"], restval="")
            w.writeheader()
            for i in range(n_max):
                if all(counts[c] >= q for c, q in QUOTAS.items()):
                    break
                fam = family_for(i)
                climb = FAMILIES[fam]["climb"]
                cid = candidate_id(i)
                if counts[climb] >= QUOTAS[climb]:
                    continue  # this type is full: later candidates of it are not evaluated
                t0 = time.time()
                inst, status = try_make_candidate(key, i)
                rec = {"candidate_id": cid, "family": fam, "climb_type": climb,
                       "design_version": str(FAMILIES[fam]["module"].DESIGN_VERSION), "status": status,
                       "pass_plan": False, "key_kind": "master", "admitted": False}
                if inst is not None:
                    r = evaluate_candidate_v3(inst, n_train, n_test, n_val, ("admission", cid), key=key,
                                              key_kind="master")
                    rec.update(n_nodes=inst.d, card_hash=inst.card_hash(), attempt=inst.meta.get("attempt"))
                    rec.update({k: r[k] for k in POOL_FIELDS if k in r})
                    rec.update({f"fam_{k}": v for k, v in r["family_closure"].items()})
                    rec["closures_json"] = json.dumps(r["closures"], sort_keys=True)
                    rec["nonfinite_fits"] = ";".join(r["nonfinite_fits"])
                    rec["oracle_max_err"] = f"{r['oracle_max_err']:.3e}"
                    if r["pass_plan"]:
                        counts[climb] += 1
                        rec["admitted"] = True
                        card = json.loads(inst.card_json())
                        card["meta"]["admission"] = {
                            "run_id": run_id, "card_hash": inst.card_hash(), "seed_label": inst.meta.get("seed_label"),
                            "attempt": inst.meta.get("attempt"), "environment": env,
                            "h_over_se_paired": r["h_over_se_paired"], "max_closure_plan": r["max_closure_plan"],
                            "max_single_family_closure": r["max_single_family_closure"],
                            "measured_climb": "two_step" if r["max_single_family_closure"] <= 0.8 else "one_step"}
                        (cards_dir / f"{cid}.json").write_text(json.dumps(card, sort_keys=True, indent=1))
                        admitted.append({"id": cid, "family": fam, "climb_type": climb, "card_hash": inst.card_hash(),
                                         "measured_climb": card["meta"]["admission"]["measured_climb"]})
                rec["seconds"] = round(time.time() - t0, 1)
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()})
                f.flush()
                print(f"{cid} {fam} {status} pass={rec['pass_plan']} admitted={rec['admitted']} {rec['seconds']} s",
                      flush=True)
        meta["exit_reason"] = "completed"
    except BaseException as e:
        meta["exit_reason"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        meta.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.time() - t_start, 1),
                    counts=counts, quotas_met=all(counts[c] >= q for c, q in QUOTAS.items()), admitted=admitted)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--n-max", type=int, default=48)
    a = ap.parse_args()
    meta = run_admission(a.run_id, a.n_max)
    print(json.dumps({k: meta[k] for k in ("counts", "quotas_met", "exit_reason")}))


if __name__ == "__main__":
    main()
