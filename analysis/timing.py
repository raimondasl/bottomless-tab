"""Per-step timing on this machine (M0 item: the N100 timing table).

On one admitted card per climb type (four cards), times single-threaded (median of --repeats):
- fitting on 3,000 training rows: the logistic starter, default LightGBM, default MLP, and the card's own
  reference recipe;
- predict_proba on prefixes of a 10^6-row sample (definition 10: 1e5 rows for most proposals, 1e6 for the
  F1 per-edit labels);
- the scorer (``harness.scorer.score_predictions``) on n_val = 2,000, V' and a private prefix, with R = 30
  shadow sets; P(y|x) for the prefix is the 1e5 oracle rows tiled, which leaves the cost unchanged;
- the checked oracle (``checked_class_probs``, the path every T uses) on 1e5 rows. It runs once per instance
  and private set, not per proposal.

With --sandbox it instead runs the starter and default LightGBM through the Docker train and predict
containers (``harness.sandbox``) on the first card. It records the whole call (host file I/O included), the
``docker run`` time, and the compute time the entry point reports inside the container; the gap is the
per-container overhead. It needs the sandbox image built on this machine.

With --imports IMAGE,IMAGE it times a bare container start and the imports a proposal typically needs (numpy,
scikit-learn, LightGBM) under the sandbox's docker flags, alternating the images. This compares the sandbox
image with a variant whose only change is ``--compile-bytecode`` on the ``uv pip install`` line: the read-only
root filesystem means the sandbox can never cache bytecode itself.

    uv run python analysis/timing.py --run-id timing-YYYYMMDD [--cards pool-000,pool-003] [--repeats 3]
    uv run python analysis/timing.py --run-id timing-YYYYMMDD --sandbox
    uv run python analysis/timing.py --run-id timing-YYYYMMDD --imports bottomless-sandbox:dev,bottomless-sandbox:bytecode-test --repeats 5
    uv run python analysis/timing.py --run-id timing-YYYYMMDD --tpe all --cards pool-000 [--trials 12] [--eval-rows 20000]

--tpe times oracle-scored TPE trials per reference recipe (``bottomless.tuning``) on the first card: the unit in
which PLAN §5.1 sets the reference-HPO budget "at M0 by timing". The first 10 trials of a TPE study sample the
search space at random, so a short study gives the average trial cost over the space.
    uv run python analysis/timing.py --run-id timing-YYYYMMDD --summarise

Each finished unit is appended to results/timing/<run_id>/units-<card|sandbox>.jsonl, and a rerun skips
finished units. Separate processes may time disjoint --cards at once: the N100 runs 3 workers, so timing under
that load is the realistic case. --summarise writes timing.csv, summary.md and meta.json from the units.
Core-hour projections are made from these files by analysis/compute_projection.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
from threadpoolctl import threadpool_limits

from bottomless.oracle import checked_class_probs
from bottomless.references import combined_library_v3, prescreen_library, starters
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng

ADMISSION_RUN = "admission-20261002"
N_TRAIN = 3000
ROWS = (100_000, 1_000_000)
SCORE_N_VAL, SCORE_SHADOW_R = 2000, 30
PACKAGES = ("numpy", "scipy", "scikit-learn", "lightgbm")

SANDBOX_MODELS = {
    "starter_logistic": """
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
""",
    "lgbm_default": """
from lightgbm import LGBMClassifier


def fit(X, y, seed):
    return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
""",
}


def models(ref_name: str) -> dict:
    from lightgbm import LGBMClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lib = {**prescreen_library(), **combined_library_v3()}
    return {"starter_logistic": starters()["logistic"],
            "lgbm_default": lambda s: LGBMClassifier(random_state=s, n_jobs=1, verbose=-1),
            "mlp_default": lambda s: make_pipeline(StandardScaler(), MLPClassifier(random_state=s, max_iter=500)),
            f"ref:{ref_name}": lib[ref_name]}


def pick_cards() -> list[tuple[str, str, str]]:
    with (REPO_ROOT / "results" / "admission" / ADMISSION_RUN / "candidates.csv").open(newline="") as f:
        admitted = [r for r in csv.DictReader(f) if r["admitted"] == "True"]
    seen, out = set(), []
    for r in admitted:
        if r["climb_type"] not in seen:
            seen.add(r["climb_type"])
            out.append((r["candidate_id"], r["climb_type"], r["ref_name"]))
    return out


def timed(fn, repeats: int) -> tuple[list[float], object]:
    times, result = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t)
    return times, result


def rec(iid: str, climb: str, model: str, step: str, times: list[float], **extra) -> dict:
    return {"instance": iid, "climb": climb, "model": model, "step": step, "seconds": statistics.median(times),
            "all_seconds": [round(t, 4) for t in times], **extra}


def load_units(out) -> dict[str, list[dict]]:
    units = {}
    for path in sorted(out.glob("units-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                u = json.loads(line)
                units[u["unit"]] = u["records"]
    return units


def append_unit(path, unit: str, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"unit": unit, "finished_utc": datetime.now(timezone.utc).isoformat(), "records": records}) + "\n")
    print(json.dumps({"unit": unit, "seconds": {r["step"]: round(r["seconds"], 3) for r in records}}), flush=True)


def load_card(iid: str) -> Instance:
    return Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))


def time_card(out, iid: str, climb: str, ref_name: str, repeats: int) -> None:
    from harness.scorer import ScoringSets, score_predictions
    path, done = out / f"units-{iid}.jsonl", load_units(out)
    inst = load_card(iid)
    train = inst.sample(N_TRAIN, rng(PUBLIC_TEST_KEY, "timing", iid, "train"))
    big = inst.sample(max(ROWS), rng(PUBLIC_TEST_KEY, "timing", iid, "private"))
    val = inst.sample(2 * SCORE_N_VAL, rng(PUBLIC_TEST_KEY, "timing", iid, "val"))
    P = err = None
    if f"{iid}|oracle" not in done or f"{iid}|scorer" not in done:
        times, (P, err) = timed(lambda: checked_class_probs(inst, big.X[: ROWS[0]]), repeats)
        if f"{iid}|oracle" not in done:
            append_unit(path, f"{iid}|oracle", [rec(iid, climb, "oracle", f"oracle_{ROWS[0]}", times, oracle_max_err=err)])
    for name, factory in models(ref_name).items():
        unit = f"{iid}|{name}"
        if unit in done and (name != "starter_logistic" or f"{iid}|scorer" in done):
            continue
        times, model = timed(lambda: factory(0).fit(train.X, train.y), repeats)
        records = [rec(iid, climb, name, f"fit_{N_TRAIN}", times)]
        for n in ROWS:
            times, F = timed(lambda: model.predict_proba(big.X[:n]), repeats)
            records.append(rec(iid, climb, name, f"predict_{n}", times))
        if unit not in done:
            append_unit(path, unit, records)
        if name == "starter_logistic" and f"{iid}|scorer" not in done:
            score_records = []
            for n in ROWS:
                reps = -(-n // P.shape[0])
                sets = ScoringSets(n_classes=inst.n_classes, val_X=val.X[:SCORE_N_VAL], val_y=val.y[:SCORE_N_VAL],
                                   val2_X=val.X[SCORE_N_VAL:], val2_y=val.y[SCORE_N_VAL:], priv_X=big.X[:n],
                                   priv_P=np.tile(P, (reps, 1))[:n], priv_P_err=err,
                                   shadow_y=rng(PUBLIC_TEST_KEY, "timing", iid, "shadow").integers(0, inst.n_classes, n))
                X_pooled, perm = sets.pooled_inputs()
                pred = model.predict_proba(X_pooled)
                R = min(SCORE_SHADOW_R, n // SCORE_N_VAL)
                times, _ = timed(lambda: score_predictions(sets, pred, perm, shadow_n=SCORE_N_VAL, shadow_R=R), repeats)
                score_records.append(rec(iid, climb, "scorer", f"score_{n}", times))
            append_unit(path, f"{iid}|scorer", score_records)


def time_sandbox(out, iid: str, climb: str, repeats: int, image: str | None = None) -> None:
    from harness.sandbox import Sandbox
    path, done = out / "units-sandbox.jsonl", load_units(out)
    inst = load_card(iid)
    train = inst.sample(N_TRAIN, rng(PUBLIC_TEST_KEY, "timing", iid, "train"))
    big = inst.sample(max(ROWS), rng(PUBLIC_TEST_KEY, "timing", iid, "private"))
    sb = Sandbox(image=image) if image else Sandbox()

    def inner(stderr: str, key: str) -> float:
        m = re.search(rf"\[harness\] {key}=([0-9.]+)", stderr)
        return float(m.group(1)) if m else float("nan")

    for name, train_py in SANDBOX_MODELS.items():
        unit = f"sandbox|{name}"
        if unit in done:
            continue
        rows = {"train": []} | {f"predict_{n}": [] for n in ROWS}
        for r in range(repeats):
            wd = sb.new_workdir()
            try:
                t = time.perf_counter()
                res = sb.train(wd, train_py, train.X, train.y, seed=r)
                call = time.perf_counter() - t
                if res.exit_reason != "ok":
                    raise RuntimeError(f"sandbox train failed: {res.exit_reason} {res.stderr_tail[-2000:]}")
                rows["train"].append((call, res.seconds, inner(res.stderr_tail, "fit_seconds")))
                for n in ROWS:
                    t = time.perf_counter()
                    res, pred = sb.predict(wd, big.X[:n], inst.n_classes)
                    call = time.perf_counter() - t
                    if res.exit_reason != "ok" or pred is None:
                        raise RuntimeError(f"sandbox predict failed: {res.exit_reason} {res.stderr_tail[-2000:]}")
                    rows[f"predict_{n}"].append((call, res.seconds, inner(res.stderr_tail, "predict_seconds")))
            finally:
                sb.cleanup(wd)
        records = []
        for step, triples in rows.items():
            calls, dockers, inners = zip(*triples)
            records.append(rec(iid, climb, f"sandbox:{name}", f"sandbox_{step}", list(calls),
                               docker_seconds=statistics.median(dockers), inner_seconds=statistics.median(inners),
                               overhead_seconds=statistics.median(c - i for c, i in zip(calls, inners))))
        append_unit(path, unit, records)


def time_tpe(out, iid: str, climb: str, recipes: list[str], trials: int, eval_rows: int) -> None:
    """Oracle-scored TPE trials per reference recipe (bottomless.tuning), the unit the reference HPO budget is set in."""
    from bottomless.tuning import FIXED_RECIPES, tune_recipe
    path, done = out / f"units-tpe-{iid}-{os.getpid()}.jsonl", load_units(out)
    todo = [r for r in recipes if f"tpe|{iid}|{r}" not in done]
    if not todo:
        return
    inst = load_card(iid)
    train = inst.sample(N_TRAIN, rng(PUBLIC_TEST_KEY, "timing", iid, "train"))
    X_eval = inst.sample(eval_rows, rng(PUBLIC_TEST_KEY, "timing", iid, "tpe-eval")).X
    P_eval, _ = checked_class_probs(inst, X_eval)
    for recipe in todo:
        n = 1 if recipe in FIXED_RECIPES else trials
        res = tune_recipe(recipe, train.X, train.y, X_eval, P_eval, n_trials=n, seed=0)
        append_unit(path, f"tpe|{iid}|{recipe}", [rec(iid, climb, f"tpe:{recipe}", f"tpe_trial_{eval_rows}",
                                                      [res.seconds / res.n_trials], n_trials=res.n_trials,
                                                      total_seconds=res.seconds)])


IMPORT_SNIPPETS = {"start": "pass", "numpy": "import numpy",
                   "sklearn": "import sklearn.linear_model, sklearn.pipeline, sklearn.preprocessing",
                   "lightgbm": "import lightgbm"}


def time_imports(out, images: list[str], repeats: int) -> None:
    """Container start-up plus library imports, under the sandbox's own docker flags, alternating images."""
    from harness.sandbox import Limits
    lim = Limits()
    flags = ["--rm", "--network", "none", "--cpus", str(lim.cpus), "--memory", lim.memory, "--memory-swap", lim.memory,
             "--pids-limit", str(lim.pids), "--read-only", "--tmpfs", f"/tmp:rw,size={lim.tmpfs}", "--user", "65534:65534",
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-e", "PYTHONDONTWRITEBYTECODE=1",
             "--entrypoint", "python"]
    path, done = out / "units-imports.jsonl", load_units(out)
    for key, code in IMPORT_SNIPPETS.items():
        times = {img: [] for img in images}
        for _ in range(repeats):
            for img in images:
                t = time.perf_counter()
                p = subprocess.run(["docker", "run", *flags, img, "-c", code], capture_output=True)
                times[img].append(time.perf_counter() - t)
                if p.returncode != 0:
                    raise RuntimeError(f"{img}: {code!r} failed: {p.stderr.decode(errors='replace')[-500:]}")
        for img in images:
            unit = f"imports|{img}|{key}"
            if unit not in done:
                append_unit(path, unit, [rec("-", "-", f"image:{img}", f"container_{key}", times[img],
                                             image_id=image_digest(img))])


def image_digest(image: str | None = None) -> str | None:
    from harness.sandbox import IMAGE
    p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image or IMAGE], capture_output=True, text=True)
    return p.stdout.strip() or None


def summarise(out, run_id: str) -> None:
    units = load_units(out)
    records = [r for recs in units.values() for r in recs]
    with (out / "timing.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["instance", "climb", "model", "step", "seconds", "all_seconds", "docker_seconds", "inner_seconds",
                "overhead_seconds", "oracle_max_err"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: (round(v, 4) if isinstance(v, float) and k != "oracle_max_err" else v) for k, v in r.items()})
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    sessions = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] \
        if (out / "sessions.jsonl").exists() else []
    lines = [f"# Timing on {meta.get('host', platform.node())}: {run_id}", "",
             "Generated by `analysis/timing.py --summarise`; do not edit by hand.",
             f"CPU: {meta.get('cpu', platform.processor())}. Single-threaded workers; median of the repeats in "
             "`timing.csv`; public test key. Sessions, concurrent workers and commits are in `sessions.jsonl`.", "",
             "| instance | climb | model | step | seconds (median) | sandbox overhead (s) |",
             "|---|---|---|---|---:|---:|"]
    for r in records:
        ov = f"{r['overhead_seconds']:.2f}" if "overhead_seconds" in r else ""
        lines.append(f"| {r['instance']} | {r['climb']} | {r['model']} | {r['step']} | {r['seconds']:.3f} | {ov} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta.update(summarised_utc=datetime.now(timezone.utc).isoformat(), n_units=len(units), sessions=sessions)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cards", default="", help="comma-separated card ids (default: one per climb type)")
    ap.add_argument("--sandbox", action="store_true", help="time the Docker train/predict containers instead")
    ap.add_argument("--image", default="", help="sandbox image for --sandbox (default: harness.sandbox.IMAGE)")
    ap.add_argument("--imports", default="", help="comma-separated images: time container start-up and imports")
    ap.add_argument("--tpe", default="", help="comma-separated reference recipes (or 'all'): time oracle-scored TPE trials")
    ap.add_argument("--trials", type=int, default=12, help="TPE trials per recipe for --tpe")
    ap.add_argument("--eval-rows", type=int, default=20_000, help="evaluation rows per TPE trial for --tpe")
    ap.add_argument("--workers", type=int, default=1, help="timing processes running at once (recorded only)")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    out = REPO_ROOT / "results" / "timing" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    if a.summarise:
        summarise(out, a.run_id)
        return
    cards = pick_cards()
    if a.cards:
        wanted = a.cards.split(",")
        cards = [c for c in cards if c[0] in wanted]
        if len(cards) != len(wanted):
            raise SystemExit(f"--cards must be among {[c[0] for c in pick_cards()]}")
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    if not (out / "meta.json").exists():  # static part; concurrent sessions would write identical content
        meta = {"experiment": "timing", "run_id": a.run_id, "milestone": "M0", "seed_key": "public-test",
                "host": platform.node(), "cpu": platform.processor(), "machine": platform.machine(),
                "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
                "params": {"rows": list(ROWS), "n_train": N_TRAIN, "threads": 1, "score_n_val": SCORE_N_VAL,
                           "score_shadow_R": SCORE_SHADOW_R},
                "instances": {iid: {"climb": climb, "ref_name": ref, "card_hash": load_card(iid).card_hash()}
                              for iid, climb, ref in pick_cards()}}
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    session = {"session": f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{os.getpid()}", "event": "start",
               "utc": datetime.now(timezone.utc).isoformat(), "git_commit": git("rev-parse", "HEAD"),
               "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
               "cards": [c[0] for c in cards], "sandbox": a.sandbox, "workers": a.workers, "repeats": a.repeats}
    if a.sandbox:
        session.update(image=a.image or None, image_id=image_digest(a.image or None))
    if a.imports:
        session["images"] = {img: image_digest(img) for img in a.imports.split(",")}
    if a.tpe:
        session.update(tpe=a.tpe, trials=a.trials, eval_rows=a.eval_rows)
    log_session(out, session)
    with threadpool_limits(limits=1):
        if a.tpe:
            from bottomless.tuning import RECIPES
            recipes = list(RECIPES) if a.tpe == "all" else a.tpe.split(",")
            time_tpe(out, cards[0][0], cards[0][1], recipes, a.trials, a.eval_rows)
        elif a.imports:
            time_imports(out, a.imports.split(","), a.repeats)
        elif a.sandbox:
            time_sandbox(out, cards[0][0], cards[0][1], a.repeats, a.image or None)
        else:
            for iid, climb, ref_name in cards:
                time_card(out, iid, climb, ref_name, a.repeats)
    log_session(out, {"session": session["session"], "event": "finish", "utc": datetime.now(timezone.utc).isoformat(),
                      "exit_reason": "ok"})


def log_session(out, record: dict) -> None:
    with (out / "sessions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
