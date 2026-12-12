"""Exploratory, not pre-registered: how well calibrated is H4's mixed-model evidence (open-items item 6 (c);
``analysis/mixed_model.py``'s ``h4_fpr_cut``) under its two candidate per-loop values and two reference
distributions? Written for the researcher's decision on them (flagged in the review of 2026-10-15); it decides nothing.
The researcher decided on 2026-10-15 (docs/prereg-open-items-2.md item 2): the delta method's per-loop value with a t
reference on datasets − 1 df, the figures of ``results/h4-mixed-sim/h4-mixed-sim-20261015`` being this simulation's.
Each simulated loop is its own (dataset, draw) cell (draw j of dataset d), so the draw-within-dataset intercept that
item 1 added to H4's model drops out here (``lmm``'s ``draw_term`` False) and the fits are those of that run.

    uv run python analysis/h4_mixed_sim.py --run-id h4-mixed-sim-<date> [--reps 300]
    uv run python analysis/h4_mixed_sim.py --run-id <an existing run> --render-only

Synthetic data only: no loop record, no gate score, no key, no master seed. Each replicate is one H4-shaped data set:
6 datasets x 20 real-data greedy loops, each loop with U{5, ..., 29} accepted edits; an edit's label is 1 with
probability 0.3; the gate accepts a label-1 edit with probability 0.8 and a label-0 edit with probability
f_d = clip(0.3 + N(0, sd²), 0.02, 0.98), drawn once per dataset (sd, the dataset effect, in ``SD_DS``). That is
``tests/test_mixed_model.py``'s ``_real_counts``. Greedy accepts every edit. The target is the pooled FPR difference
of the superpopulation, FPR_gate − FPR_greedy = 0.7 E[f] / (0.24 + 0.7 E[f]) − 0.7 (about −0.233, a cut of about
1/3), with E[f] the clipped normal's mean in closed form (``truth``).

Per replicate, ``mixed_model.h4_fpr_cut`` with each per-loop value (``"fixed"``: N / A fixed from the full sample;
``"delta"``: the ratio estimators' linearisation), intercept only with random dataset intercepts. The two give the
same point (balanced datasets) and differ in the SE. Reported per dataset SD and per-loop value: the mean estimate's
bias, the SD of the estimates over replicates (the true spread), the mean Wald SE and its ratio to that spread, and
the coverage of the target by the two-sided Wald interval at 95% (Holm's last step for H4's nonzero claim,
α = 0.05) and at 99.375% (its first step, α = 0.05 / 8), with the normal reference and with a t reference on
datasets − 1 = 5 df. Each replicate is appended to ``reps.jsonl`` as it finishes and skipped on a restart;
``summary.md`` and ``meta.json`` are written from the file at the end (``--render-only`` rewrites them without
fitting). One generator stream per replicate: seed 20261016, the setting's index and the replicate index.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from analysis import inference as inf
from analysis import mixed_model as mm
from analysis.loop_summary import git_info
from bottomless.seeds import REPO_ROOT

OUT_ROOT = REPO_ROOT / "results" / "h4-mixed-sim"
SEED = 20261016
DATASETS, LOOPS, EDITS = 6, 20, (5, 30)  # edits per loop: rng.integers(5, 30), i.e. 5 to 29
P_POS, TPR, FA, CLIP = 0.3, 0.8, 0.3, (0.02, 0.98)
SD_DS = (0.0, 0.05, 0.10)
PER_LOOP = mm.H4_PER_LOOP_OPTIONS  # ("fixed", "delta")
LEVELS = (0.95, 1.0 - inf.ALPHA / 8)  # H4's nonzero claim: the (1 − α) interval, α from 0.05 / 8 to 0.05
LF = chr(10)


def clipped_normal_mean(mu: float, sd: float, lo: float, hi: float) -> float:
    """E[clip(X, lo, hi)] for X ~ N(mu, sd²) (sd = 0: clip(mu))."""
    if sd == 0:
        return min(max(mu, lo), hi)
    a, b = (lo - mu) / sd, (hi - mu) / sd
    return float(lo * stats.norm.cdf(a) + hi * stats.norm.sf(b) + mu * (stats.norm.cdf(b) - stats.norm.cdf(a))
                 + sd * (stats.norm.pdf(a) - stats.norm.pdf(b)))


def truth(sd: float) -> dict:
    """The superpopulation's pooled FPRs: greedy's is P(label 0); the gate's is E[accepted label-0] / E[accepted]."""
    ef = clipped_normal_mean(FA, sd, *CLIP)
    neg = 1.0 - P_POS
    fg = neg * ef / (P_POS * TPR + neg * ef)
    return {"E_f": ef, "fpr_gate": fg, "fpr_greedy": neg, "diff": fg - neg, "cut": 1.0 - fg / neg}


def dataset(k: int, rep: int) -> dict:
    """One replicate's per-loop counts (``inference.h4_loop_counts``) at dataset SD ``SD_DS[k]``."""
    rng = np.random.default_rng([SEED, k, rep])
    sd = SD_DS[k]
    loop, ds, lab, acc, draw = [], [], [], [], []
    for d in range(DATASETS):
        f = float(np.clip(FA + rng.normal(0, sd), *CLIP))
        for j in range(LOOPS):
            m = int(rng.integers(*EDITS))
            y = rng.random(m) < P_POS
            a = np.where(y, rng.random(m) < TPR, rng.random(m) < f)
            loop += [f"ds{d}-l{j}"] * m
            ds += [f"ds{d}"] * m
            draw += [j] * m  # one loop per (dataset, draw) cell: no draw term (module docstring)
            lab += y.tolist()
            acc += a.tolist()
    return inf.h4_loop_counts(loop, ds, np.array(lab), np.array(acc), draw=draw)


def one(k: int, rep: int) -> dict:
    c = dataset(k, rep)
    out = {"setting": k, "sd_ds": SD_DS[k], "rep": rep, "N": c["N"], "A": c["A"], "fpr_gate": c["fpr_gate"],
           "fpr_greedy": c["fpr_greedy"], "cut": c["cut"]}
    for per_loop in PER_LOOP:
        t = time.time()
        r = mm.h4_fpr_cut(c, per_loop=per_loop, reference="normal")
        f = r["fit"]
        if f is None:  # the fit stopped on an error of its own (FitError): no estimate to record
            raise RuntimeError(f"setting {k} replicate {rep} ({per_loop}): {r['why'] or r['undefined']}")
        w = f.wald([1.0])  # the fit's own estimate, whether or not the failure rule fires (``failed``; exploratory)
        out[per_loop] = {"beta": w.point, "se": w.se, "sd_dataset": f.sd_instance, "sd_resid": f.sd_resid,
                         "converged": f.converged, "failed": r["why"], "seconds": round(time.time() - t, 3)}
    return out


def _cover(b: np.ndarray, se: np.ndarray, target: float, level: float, df: float | None) -> float:
    q = stats.norm.ppf(1 - (1 - level) / 2) if df is None else stats.t.ppf(1 - (1 - level) / 2, df)
    return float(np.mean(np.abs(b - target) <= q * se))


def summarise(reps: list[dict]) -> dict:
    """Per dataset SD with replicates (in ``SD_DS`` order) and per-loop value."""
    out: dict = {"reps": len(reps), "settings": []}
    for k, sd in enumerate(SD_DS):
        rs = [r for r in reps if r["setting"] == k]
        if not rs:
            continue
        tr = truth(sd)
        s = {"sd_ds": sd, "reps": len(rs), "truth": tr,
             "mean_fpr_gate": float(np.mean([r["fpr_gate"] for r in rs])),
             "mean_cut": float(np.mean([r["cut"] for r in rs]))}
        for p in PER_LOOP:
            b = np.array([r[p]["beta"] for r in rs])
            se = np.array([r[p]["se"] for r in rs])
            sd_b = float(b.std(ddof=1))
            s[p] = {"mean_beta": float(b.mean()), "bias": float(b.mean() - tr["diff"]),
                    "bias_se": sd_b / math.sqrt(b.size), "sd_beta": sd_b, "mean_se": float(se.mean()),
                    "se_ratio": float(se.mean() / sd_b),
                    "coverage": {f"{ref}_{lv:.5f}": _cover(b, se, tr["diff"], lv, None if ref == "normal" else
                                                           float(DATASETS - 1))
                                 for ref in ("normal", "t5") for lv in LEVELS},
                    "not_converged": int(sum(not r[p]["converged"] for r in rs)),
                    "zero_dataset_sd": int(sum(r[p]["sd_dataset"] < 1e-8 for r in rs))}
        s["se_fixed_over_delta"] = float(np.mean([r["fixed"]["se"] / r["delta"]["se"] for r in rs]))
        out["settings"].append(s)
    return out


def render(s: dict, run_id: str, meta: dict) -> str:
    git = meta["git"]
    rendered = meta.get("rendered")
    lv95, lv_first = (f"{lv:.5f}" for lv in LEVELS)
    L = [f"# H4's mixed-model evidence: the per-loop value's calibration: {run_id}", "",
         "Generated by `analysis/h4_mixed_sim.py`; do not edit by hand. **Exploratory, not pre-registered**; synthetic "
         "data only (no loop record, no gate score). Written for the researcher's decision on H4's per-loop value and "
         "reference distribution (open-items item 6 (c); flagged in the review of 2026-10-15), decided on 2026-10-15 "
         "(docs/prereg-open-items-2.md item 2: `delta` with a t reference on datasets − 1 df). It decides nothing.",
         "",
         f"- Git: {git.get('commit', '')[:12]}{' (dirty)' if git.get('dirty_tracked') else ''}"
         + (f"; rendered from reps.jsonl at {rendered['git'].get('commit', '')[:12]}"
            f"{' (dirty)' if rendered['git'].get('dirty_tracked') else ''}, without refitting" if rendered else "")
         + f"; {DATASETS} datasets x {LOOPS} loops per replicate, U{{{EDITS[0]}, ..., {EDITS[1] - 1}}} edits per "
         f"loop; label 1 with probability {P_POS}; the gate accepts label 1 with {TPR} and label 0 with "
         f"clip({FA} + N(0, sd²), {CLIP[0]}, {CLIP[1]}) per dataset; greedy accepts every edit.",
         "- Target: the superpopulation's pooled FPR_gate − FPR_greedy (closed form). 'SE / spread': the mean Wald SE "
         "over the SD of the estimates across replicates. Coverage: the share of replicates whose two-sided Wald "
         f"interval holds the target, at 95% (H4's level at Holm's last step) and {100 * LEVELS[1]:.3f}% (its first "
         f"step, α = 0.05 / 8), with the normal reference and a t reference on {DATASETS - 1} df.",
         "- `fixed`: d_l = (FP_gate,l N / A − FP_greedy,l) L / N, N / A fixed from the full sample. `delta`: the "
         "linearisation, FPR_gate − FPR_greedy + L [(FP_gate,l − FPR_gate A_l) / A − (FP_greedy,l − FPR_greedy N_l) / N]. "
         "Both: intercept only, random dataset intercepts (`mixed_model.h4_fpr_cut`). They give the same point.", "",
         "| dataset SD | per-loop value | reps | bias (± SE) | SD of estimates | mean SE | SE / spread | "
         f"cover 95% normal | cover 95% t{DATASETS - 1} | cover {100 * LEVELS[1]:.3f}% normal | "
         f"cover {100 * LEVELS[1]:.3f}% t{DATASETS - 1} | not converged |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for st in s["settings"]:
        for p in PER_LOOP:
            m = st[p]
            cv = m["coverage"]
            L.append(f"| {st['sd_ds']:.2f} | {p} | {st['reps']} | {m['bias']:+.4f} ± {m['bias_se']:.4f} | "
                     f"{m['sd_beta']:.4f} | {m['mean_se']:.4f} | {m['se_ratio']:.2f} | {cv['normal_' + lv95]:.3f} | "
                     f"{cv['t5_' + lv95]:.3f} | {cv['normal_' + lv_first]:.3f} | {cv['t5_' + lv_first]:.3f} | "
                     f"{m['not_converged']} |")
    L += ["", "Per dataset SD: the target and the fixed value's SE over the linearisation's (mean of the per-replicate "
          "ratio).", "", "| dataset SD | target FPR_gate − FPR_greedy | target cut | mean cut | SE fixed / SE delta |",
          "|---:|---:|---:|---:|---:|"]
    for st in s["settings"]:
        L.append(f"| {st['sd_ds']:.2f} | {st['truth']['diff']:+.4f} | {st['truth']['cut']:.4f} | {st['mean_cut']:.4f} "
                 f"| {st['se_fixed_over_delta']:.2f} |")
    n = max((st["reps"] for st in s["settings"]), default=0)
    L += ["", "## What this does not show", "",
          "- One data-generating process, with balanced datasets (20 loops each), one gate and edits independent within "
          "a loop. Real H4 data have unbalanced datasets and loops whose two n share a draw (training rows and the "
          "validation prefix), which this process does not have: H4's decided model adds a draw-within-dataset "
          "intercept for them (docs/prereg-open-items-2.md item 1), which drops out here (one loop per cell).",
          f"- {n} replicates per setting: a coverage share near 0.95 carries a binomial error of about "
          f"±{2 * math.sqrt(0.95 * 0.05 / max(n, 1)):.3f} (2 SE), and one near 0.994 about "
          f"±{2 * math.sqrt(0.99375 * 0.00625 / max(n, 1)):.3f}.",
          "- Coverage is of the target at the superpopulation's pooled ratio, so it includes the ratio estimator's "
          "small-sample bias (the 'bias' column).",
          "- The bootstrap side (`inference.h4_cut_boot`) and H4's 30% point condition are not simulated here.",
          "- It decides nothing: H4's per-loop value and its reference distribution were the researcher's decision "
          "(item 2).", ""]
    return LF.join(L)


def _write(out: Path, s: dict, meta: dict, run_id: str) -> None:
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, run_id, meta), encoding="utf-8", newline=LF)
    print(out / "summary.md")


def _read(path: Path) -> list[dict]:
    return sorted((json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()),
                  key=lambda r: (r["setting"], r["rep"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=300, help="replicates per dataset SD")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or OUT_ROOT / a.run_id
    path = out / "reps.jsonl"
    if a.render_only:  # the run's own meta stays; only the summary, and when and where it was rendered, change
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        s = summarise(_read(path))
        meta.update(summary=s, rendered={"utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
                                         "command": f"uv run python analysis/h4_mixed_sim.py --run-id {a.run_id} "
                                                    "--render-only"})
        _write(out, s, meta, a.run_id)
        return
    out.mkdir(parents=True, exist_ok=True)
    done = {(r["setting"], r["rep"]) for r in _read(path)} if path.is_file() else set()
    started = datetime.now(timezone.utc).isoformat()
    for k in range(len(SD_DS)):
        for rep in range(a.reps):
            if (k, rep) in done:
                continue
            r = one(k, rep)
            with path.open("a", encoding="utf-8", newline=LF) as f:
                f.write(json.dumps(r) + LF)
            if rep % 50 == 0:
                print(k, rep, r["fixed"]["se"], r["delta"]["se"], flush=True)
    reps = [r for r in _read(path) if r["rep"] < a.reps]
    s = summarise(reps)
    meta = {"experiment": "h4-mixed-sim", "run_id": a.run_id, "generated_by": "analysis/h4_mixed_sim.py",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
            "prereg_version": None, "exploratory": True, "seed": SEED,
            "design": {"datasets": DATASETS, "loops_per_dataset": LOOPS, "edits_per_loop": [EDITS[0], EDITS[1] - 1],
                       "p_pos": P_POS, "tpr": TPR, "false_accept": FA, "clip": list(CLIP), "sd_ds": list(SD_DS),
                       "per_loop": list(PER_LOOP), "levels": list(LEVELS), "t_df": DATASETS - 1},
            "lmm_settings": {"starts": [list(x) for x in mm.STARTS], "log_ratio": list(mm.LOG_RATIO), "reml": True},
            "summary": s, "command": f"uv run python analysis/h4_mixed_sim.py --run-id {a.run_id} --reps {a.reps}"}
    _write(out, s, meta, a.run_id)


if __name__ == "__main__":
    main()
