"""Admission statistics and the generator pre-screen (PLAN §5.1 admission rules 1-2; review B8, D2).

All risks are exact given the oracle: per-row expected losses under P(y|x), averaged over a Monte Carlo
sample of test inputs. Standard errors at validation size n are computed from the exact per-row loss
moments, both unpaired (the starter's loss alone) and paired (starter minus reference on the same rows).

Pre-screen usage (single-threaded, writes results/prescreen/<run_id>/):
    uv run python -m bottomless.admission --run-id prescreen-20261001 --reps 3
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .generator import GeneratorConfig, generate
from .oracle import QuadConfig, checked_class_probs
from .references import one_shot_edits, prescreen_library, starters
from .risk import clip_renorm, hard_labels
from .seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng

METRICS = ("log_loss", "error")
# PLAN 5.1 rule 2 as written: default LightGBM, default random forest, standardised MLP
PLAN_RULE2_MODELS = ("lgbm_default", "rf_default", "mlp_default")


def loss_matrix(F: np.ndarray, metric: str) -> np.ndarray:
    """Per-row, per-class loss L[i, k] of predicting F[i] when the label is k."""
    if metric == "log_loss":
        return -np.log(clip_renorm(F))
    K = F.shape[1]
    return (hard_labels(F)[:, None] != np.arange(K)[None, :]).astype(float)


def exact_moments(P: np.ndarray, L: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Mean and variance over (x, y) of a per-class loss matrix, plus the per-row expected loss."""
    row_mean = (P * L).sum(axis=1)
    row_sq = (P * L * L).sum(axis=1)
    mean = float(row_mean.mean())
    return mean, float(row_sq.mean() - mean**2), row_mean


def headroom_stats(P: np.ndarray, L_start: np.ndarray, L_ref: np.ndarray, n_val: int) -> dict:
    t_start, var_start, rm_start = exact_moments(P, L_start)
    t_ref, _, rm_ref = exact_moments(P, L_ref)
    _, var_diff, rm_diff = exact_moments(P, L_start - L_ref)
    h = t_start - t_ref
    se_unp = np.sqrt(var_start / n_val)
    se_pair = np.sqrt(var_diff / n_val)
    return {"T_start": t_start, "R_ref": t_ref, "headroom": h, "sd_start": np.sqrt(var_start),
            "sd_paired": np.sqrt(var_diff), f"se{n_val}_unpaired": se_unp, f"se{n_val}_paired": se_pair,
            "h_over_se_unpaired": h / se_unp,
            # no headroom (e.g. the reference is the starter itself, so the paired SE is 0) never passes
            "h_over_se_paired": h / se_pair if se_pair > 0 else (np.inf if h > 0 else 0.0),
            "mc_se_headroom": float(rm_diff.std(ddof=1) / np.sqrt(rm_diff.size))}


def knob_grid(name: str = "a") -> list[dict]:
    """Pre-screen grids. Keys starting with '_' configure the run; the rest are logged."""
    nonlinear = {"tanh": 0.3, "mlp": 0.3, "product": 0.2, "threshold": 0.2}
    interaction = {"mlp": 0.2, "product": 0.4, "threshold": 0.4}
    grid = []
    if name == "a":
        for child_r2, target_r2, children, mech, k in itertools.product(
                [None, (0.7, 0.95)], [None, (0.7, 0.95)], [(2, 5), (4, 7)], ["default", "nonlinear"], [2, 3]):
            grid.append({"child_r2": child_r2, "target_r2": target_r2, "target_children": children,
                         "mechanisms": mech, "n_classes": k,
                         "_cfg": dict(child_r2=child_r2, target_r2=target_r2, target_children=children, n_classes=k,
                                      **({"mechanism_weights": nonlinear} if mech == "nonlinear" else {}))})
    elif name == "b":
        for n_train, warp_prob, mech, nodes in itertools.product(
                [3000, 10000], [0.3, 0.9], ["nonlinear", "interaction"], [(8, 12), (14, 20)]):
            weights = nonlinear if mech == "nonlinear" else interaction
            grid.append({"n_train": n_train, "warp_prob": warp_prob, "mechanisms": mech, "n_nodes": nodes,
                         "_n_train": n_train,
                         "_cfg": dict(n_classes=2, child_r2=(0.8, 0.95), target_r2=(0.8, 0.95),
                                      target_children=(3, 6), warp_prob=warp_prob, n_nodes=nodes,
                                      mechanism_weights=weights)})
    else:
        raise ValueError(f"unknown grid {name!r}")
    return grid


def evaluate_candidate(inst, n_train: int, n_test: int, n_val: int, seed_parts: tuple[str, ...]) -> list[dict]:
    train = inst.sample(n_train, rng(PUBLIC_TEST_KEY, *seed_parts, "train"))
    test = inst.sample(n_test, rng(PUBLIC_TEST_KEY, *seed_parts, "test"))
    P, err_max = checked_class_probs(inst, test.X)  # R_bayes and headroom need P within the error budget
    preds = {}
    timings = {}
    for name, factory in {**starters(), **one_shot_edits(), **prescreen_library()}.items():
        t0 = time.perf_counter()
        model = factory(0).fit(train.X, train.y)
        preds[name] = model.predict_proba(test.X)
        timings[name] = time.perf_counter() - t0
    lib = list(prescreen_library())
    rows = []
    for metric in METRICS:
        L = {name: loss_matrix(F, metric) for name, F in preds.items()}
        risks = {name: exact_moments(P, L[name])[0] for name in L}
        ref_name = min(lib, key=lambda nm: risks[nm])
        L_bayes = loss_matrix(P, metric)
        r_bayes = exact_moments(P, L_bayes)[0]
        for st in starters():
            stats = headroom_stats(P, L[st], L[ref_name], n_val)
            h = stats["headroom"]
            closures = {f"closure_{os_}": (risks[st] - risks[os_]) / h if h > 0 else np.nan
                        for os_ in one_shot_edits()}
            rows.append({"metric": metric, "starter": st, "ref_name": ref_name, "R_bayes": r_bayes,
                         "bayes_gap": stats["R_ref"] - r_bayes, **stats, **closures,
                         "max_closure": max(closures.values()), "oracle_max_err": err_max,
                         "fit_seconds": float(sum(timings.values()))})
    return rows


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def run_prescreen(run_id: str, reps: int, n_train: int, n_test: int, n_val: int, grid_name: str = "a") -> Path:
    out = REPO_ROOT / "results" / "prescreen" / run_id
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "candidates.csv"
    done = set()
    if csv_path.exists():
        with csv_path.open() as f:
            done = {r["candidate_id"] for r in csv.DictReader(f)}
    meta = {"experiment": "prescreen", "run_id": run_id, "milestone": "M0",
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "prereg_version": None, "seed_key": "PUBLIC_TEST_KEY (pre-screen only; admitted instances use the master seed)",
            "grid": grid_name, "n_train": n_train, "n_test_inputs": n_test, "n_val_for_se": n_val, "reps": reps,
            "python": platform.python_version(), "packages": _versions(),
            "started_utc": datetime.now(timezone.utc).isoformat(), "threads": 1,
            "notes": "Generator knob pre-screen with a small fixed reference grid (not TPE). Exact risks via the oracle."}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    grid = knob_grid(grid_name)
    t_start = time.time()
    cpu0 = time.process_time()
    fields = None
    for rep, (gi, knobs) in itertools.product(range(reps), enumerate(grid)):
        cid = f"ps{grid_name}-{gi:02d}-r{rep}" if grid_name != "a" else f"ps-{gi:02d}-r{rep}"
        if cid in done:
            continue
        cfg = GeneratorConfig(**knobs["_cfg"])
        inst = generate(PUBLIC_TEST_KEY, cid, cfg)
        t0 = time.time()
        rows = evaluate_candidate(inst, knobs.get("_n_train", n_train), n_test, n_val, ("prescreen", cid))
        base = {"candidate_id": cid, "grid_index": gi, "rep": rep,
                **{k: json.dumps(v) for k, v in knobs.items() if not k.startswith("_")},
                "n_nodes": inst.d, "n_children": len(inst.children(inst.target)),
                "card_hash": inst.card_hash(), "seconds": round(time.time() - t0, 1)}
        with csv_path.open("a", newline="") as f:
            for r in rows:
                rec = {**base, **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()}}
                if fields is None:
                    fields = list(rec)
                w = csv.DictWriter(f, fieldnames=fields)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(rec)
        print(f"{cid} done in {base['seconds']} s", flush=True)
    meta.update({"finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "completed",
                 "wall_seconds": round(time.time() - t_start, 1),
                 "cpu_core_hours": round((time.process_time() - cpu0) / 3600, 3)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "scikit-learn", "lightgbm", "optuna", "threadpoolctl"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--grid", default="a")
    ap.add_argument("--pool", type=int, default=0, help="mixed-pool pre-screen with this many candidates")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        if args.pool:
            out = run_pool_prescreen(args.run_id, args.pool, args.n_train, args.n_test, args.n_val)
        else:
            out = run_prescreen(args.run_id, args.reps, args.n_train, args.n_test, args.n_val, args.grid)
    print(f"wrote {out}")



def evaluate_candidate_v2(inst, n_train: int, n_test: int, n_val: int, seed_parts: tuple[str, ...]) -> dict:
    """Stricter admission statistics (generator round 2; log-loss, logistic starter).

    - The reference is the best of the pre-screen grid plus combined recipes (references.combined_library).
    - Rule 2 is reported both as in the plan and strict (defaults of every library family).
    - For each single family, the share of headroom closed by its best grid member. A multi-step climb
      means no single family closes most of it.
    Also reports the plan-style statistics (reference = the pre-screen grid only) for comparison.
    """
    from .references import combined_library, family, one_shot_edits_strict

    train = inst.sample(n_train, rng(PUBLIC_TEST_KEY, *seed_parts, "train"))
    test = inst.sample(n_test, rng(PUBLIC_TEST_KEY, *seed_parts, "test"))
    P, err_max = checked_class_probs(inst, test.X)  # R_bayes and headroom need P within the error budget
    models = {"starter": starters()["logistic"], **one_shot_edits_strict(), **prescreen_library(),
              **combined_library()}
    L, risks, seconds = {}, {}, {}
    for name, factory in models.items():
        t0 = time.perf_counter()
        F = factory(0).fit(train.X, train.y).predict_proba(test.X)
        seconds[name] = time.perf_counter() - t0
        L[name] = loss_matrix(F, "log_loss")
        risks[name] = exact_moments(P, L[name])[0]
    grid = list(prescreen_library())
    full = grid + list(combined_library())
    out = {"oracle_max_err": err_max, "R_bayes": exact_moments(P, loss_matrix(P, "log_loss"))[0],
           "fit_seconds": float(sum(seconds.values())), "risks": {k: round(v, 6) for k, v in risks.items()}}
    for tag, lib in (("plan", grid), ("v2", full)):
        ref = min(lib, key=lambda nm: risks[nm])
        st = headroom_stats(P, L["starter"], L[ref], n_val)
        h = st["headroom"]
        hs = st["h_over_se_paired"] if h > 0 else 0.0
        clos = lambda nm: (risks["starter"] - risks[nm]) / h if h > 0 else np.nan
        plan_one_shots = [k for k in one_shot_edits()]
        strict_one_shots = list(one_shot_edits_strict())
        fams = {}
        for nm in lib:
            f = family(nm)
            if f in ("linear", "combined"):
                continue
            fams[f] = max(fams.get(f, -np.inf), clos(nm))
        out[tag] = {"ref_name": ref, "headroom": h, "h_over_se_paired": hs,
                    "h_over_se_unpaired": st["h_over_se_unpaired"] if h > 0 else 0.0,
                    "max_closure_plan": max(clos(k) for k in plan_one_shots),
                    "max_closure_strict": max(clos(k) for k in strict_one_shots),
                    "family_closure": fams, "max_single_family_closure": max(fams.values()) if fams else np.nan,
                    "bayes_gap": st["R_ref"] - out["R_bayes"]}
        o = out[tag]
        o["pass_plan"] = bool(hs >= 5 and o["max_closure_plan"] <= 0.6)
        o["pass_strict"] = bool(hs >= 5 and o["max_closure_strict"] <= 0.6)
        o["pass_multistep"] = bool(o["pass_strict"] and o["max_single_family_closure"] <= 0.8)
    return out


def _nanmax(values) -> float:
    vals = np.asarray(list(values), dtype=float)
    return float(np.nanmax(vals)) if np.any(np.isfinite(vals)) else float("nan")


def evaluate_candidate_v3(inst, n_train: int, n_test: int, n_val: int, seed_parts: tuple[str, ...], *,
                          key: bytes, key_kind: str) -> dict:
    """Admission statistics for the mixed pool (log-loss, logistic starter).

    Reference: the best of the amended library (pre-screen grid, poly2 and power-transform singles, and the
    combined recipes for two-step structure). Rule 2 gates on the plan's list (default LightGBM, RF and
    MLP); default HGB and every other family's default and best member are logged only. When the headroom
    is not positive, every closure is NaN and nothing passes. ``key`` is required (public test key for
    pre-screens, master key for admission); only ``key_kind`` is recorded, never the key.
    """
    from .references import (combined_library_v3, family_v3, one_shot_edits_v3, single_family_extras_v3)

    train = inst.sample(n_train, rng(key, *seed_parts, "train"))
    test = inst.sample(n_test, rng(key, *seed_parts, "test"))
    P, err_max = checked_class_probs(inst, test.X)  # R_bayes and headroom need P within the error budget
    one_shots = one_shot_edits_v3()
    singles = {**prescreen_library(), **single_family_extras_v3()}
    combos = combined_library_v3()
    risks, L, seconds = {}, {}, {}
    for name, factory in {"starter": starters()["logistic"], **one_shots, **singles, **combos}.items():
        t0 = time.perf_counter()
        F = factory(0).fit(train.X, train.y).predict_proba(test.X)
        seconds[name] = time.perf_counter() - t0
        L[name] = loss_matrix(F, "log_loss")
        risks[name] = exact_moments(P, L[name])[0]
    nonfinite = sorted(k for k, v in risks.items() if not np.isfinite(v))
    if "starter" in nonfinite:
        raise FloatingPointError("the starter's risk is not finite")
    lib = [nm for nm in list(singles) + list(combos) if nm not in nonfinite]
    ref = min(lib, key=lambda nm: risks[nm])
    st = headroom_stats(P, L["starter"], L[ref], n_val)
    h = st["headroom"]
    clos = {nm: ((risks["starter"] - risks[nm]) / h if h > 0 and np.isfinite(risks[nm]) else float("nan"))
            for nm in risks}
    members: dict[str, list[float]] = {}
    for nm in list(singles) + list(one_shots):
        f = family_v3(nm)
        if f not in ("linear", "combined"):
            members.setdefault(f, []).append(clos[nm])
    fams = {f: _nanmax(v) for f, v in members.items()}
    out = {"ref_name": ref, "headroom": h, "R_bayes": exact_moments(P, loss_matrix(P, "log_loss"))[0],
           "h_over_se_paired": st["h_over_se_paired"] if h > 0 else 0.0,
           "h_over_se_unpaired": st["h_over_se_unpaired"] if h > 0 else 0.0,
           "mc_se_headroom": st["mc_se_headroom"],
           "max_closure_plan": _nanmax(clos[k] for k in PLAN_RULE2_MODELS),
           "max_closure_plan_with_hgb": _nanmax(clos[k] for k in PLAN_RULE2_MODELS + ("hgb_default",)),
           "max_closure_v3": _nanmax(clos[k] for k in one_shots),
           "family_closure": fams, "max_single_family_closure": _nanmax(fams.values()),
           "best_combo_closure": _nanmax(clos[k] for k in combos), "oracle_max_err": err_max,
           "oracle_within_budget": bool(err_max <= QuadConfig().error_budget), "nonfinite_fits": nonfinite,
           "key_kind": key_kind, "fit_seconds": float(sum(seconds.values())),
           "closures": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in clos.items()}}
    out["bayes_gap"] = st["R_ref"] - out["R_bayes"]
    rule1 = h > 0 and out["h_over_se_paired"] >= 5
    out["pass_plan"] = bool(rule1 and out["max_closure_plan"] <= 0.6)
    out["pass_v3_rule2"] = bool(rule1 and out["max_closure_v3"] <= 0.6)
    out["pass_multistep"] = bool(out["pass_v3_rule2"] and out["max_single_family_closure"] <= 0.8)
    return out


POOL_FIELDS = ["candidate_id", "family", "climb_type", "design_version", "status", "n_nodes", "card_hash",
               "attempt", "ref_name", "headroom", "mc_se_headroom", "h_over_se_paired", "h_over_se_unpaired",
               "max_closure_plan", "max_closure_plan_with_hgb", "max_closure_v3", "max_single_family_closure",
               "best_combo_closure", "bayes_gap", "pass_plan", "pass_v3_rule2", "pass_multistep",
               "oracle_max_err", "oracle_within_budget", "nonfinite_fits", "key_kind",
               "fam_boosting", "fam_bagging", "fam_mlp", "fam_spline", "fam_poly2", "fam_power_linear",
               "closures_json", "seconds"]


def run_pool_prescreen(run_id: str, n_candidates: int, n_train: int = 3000, n_test: int = 20000,
                       n_val: int = 2000) -> Path:
    """Mixed-pool pre-screen with the public test key: admission statistics per candidate, by family.

    Resumable: a rerun skips finished candidates, refuses different parameters, and appends a session
    (commit, dirty flag, times, CPU, exit reason) to meta.json. Unbuildable candidates get a row with
    status "unbuildable: ..." and count as failing.
    """
    from .families import FAMILIES
    from .pool import CYCLE, candidate_id, family_for, try_make_candidate

    out = REPO_ROOT / "results" / "prescreen" / run_id
    out.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = out / "candidates.csv", out / "meta.json"
    done = set()
    if csv_path.exists():
        with csv_path.open() as f:
            done = {r["candidate_id"] for r in csv.DictReader(f)}
    params = {"n_candidates": n_candidates, "n_train": n_train, "n_test_inputs": n_test, "n_val_for_se": n_val,
              "seed_key": "public", "cycle": list(CYCLE),
              "design_versions": {f: str(FAMILIES[f]["module"].DESIGN_VERSION) for f in sorted(set(CYCLE))}}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("params") != params:
            raise ValueError(f"{run_id}: parameters differ from the existing run; use a new run id")
    else:
        meta = {"experiment": "prescreen_pool", "run_id": run_id, "milestone": "M0", "params": params,
                "statistics": "evaluate_candidate_v3",
                "admission_rule": "pass_plan: rule 1 >= 5 paired SE (amended reference) and default LightGBM, "
                                  "RF, MLP each close <= 0.6",
                "prereg_version": None, "docker_image": None,
                "run_location": "host (no sandbox: library models only)",
                "log": "stdout of the invoking command", "threads": 1, "packages": _versions(), "sessions": []}
    session = {"git_commit": _git("rev-parse", "HEAD"),
               "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
               "started_utc": datetime.now(timezone.utc).isoformat()}
    meta["sessions"].append(session)
    meta_path.write_text(json.dumps(meta, indent=1))
    t_start, cpu0 = time.time(), time.process_time()
    try:
        for i in range(n_candidates):
            cid = candidate_id(i)
            if cid in done:
                continue
            t0 = time.time()
            fam = family_for(i)
            inst, status = try_make_candidate(PUBLIC_TEST_KEY, i)
            rec = {"candidate_id": cid, "family": fam, "climb_type": FAMILIES[fam]["climb"],
                   "design_version": str(FAMILIES[fam]["module"].DESIGN_VERSION), "status": status,
                   "pass_plan": False, "pass_v3_rule2": False, "pass_multistep": False, "key_kind": "public"}
            if inst is not None:
                r = evaluate_candidate_v3(inst, n_train, n_test, n_val, ("prescreen-pool", cid),
                                          key=PUBLIC_TEST_KEY, key_kind="public")
                rec.update(n_nodes=inst.d, card_hash=inst.card_hash(), attempt=inst.meta.get("attempt"))
                rec.update({k: r[k] for k in POOL_FIELDS if k in r})
                rec.update({f"fam_{k}": v for k, v in r["family_closure"].items()})
                rec["closures_json"] = json.dumps(r["closures"], sort_keys=True)
                rec["nonfinite_fits"] = ";".join(r["nonfinite_fits"])
                rec["oracle_max_err"] = f"{r['oracle_max_err']:.3e}"
            rec["seconds"] = round(time.time() - t0, 1)
            rec = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
            new = not csv_path.exists() or csv_path.stat().st_size == 0
            with csv_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=POOL_FIELDS, restval="")
                if new:
                    w.writeheader()
                w.writerow(rec)
            print(f"{cid} {fam} {status} pass_plan={rec['pass_plan']} {rec['seconds']} s", flush=True)
        session["exit_reason"] = "completed"
    except BaseException as e:
        session["exit_reason"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        session.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                       wall_seconds=round(time.time() - t_start, 1),
                       cpu_core_hours=round((time.process_time() - cpu0) / 3600, 3))
        meta_path.write_text(json.dumps(meta, indent=1))
    return out

if __name__ == "__main__":
    main()
