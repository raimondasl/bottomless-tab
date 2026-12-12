"""Exploratory, not pre-registered: does H1's log-link mixed model (``docs/prereg-freeze-list.md`` row 49 (1);
``analysis/mixed_model.py``) recover the slope b when optimism's spread is about one SU at every n?

    uv run python analysis/loglink_sim.py --run-id loglink-sim-<date> [--reps 40] [--models common,per_n,su]
    uv run python analysis/loglink_sim.py --run-id <an existing run> --render-only

Synthetic data only: no loop record, no gate, no key, no master seed. Each replicate is one grid-shaped data set:
12 instances x 5 draws x n in {200, 2000, 20000}; per draw σ0 ~ U(0.3, 0.6); optimism in SU 1.5 exp(u + w) + N(0, 1),
with u ~ N(0, 0.3²) per instance and w ~ N(0, 0.2²) per draw; O = SU x σ0 / √n in metric units. The mean in SU does
not change with n, so the true b is −0.5, and the noise is one SU at every n (so it shrinks as n^-1/2 in metric
units), as the pilot's loop SDs are. In metric units log E[O] = log 1.5 + u + w + log σ0 − 0.5 log n, so σ0 enters
the draw term: its effective SD is √(0.2² + Var log U(0.3, 0.6)), about 0.28 (``EFFECTIVE_SD_DRAW``). Fitted per
replicate, each with the draw-within-instance term (``MODELS``; ``--models`` picks some):
- ``residual="common"``: one σ for every n, row 49 as written;
- ``residual="per_n"``: one σ per n, the alternative that was not chosen;
- ``residual="su"``: one SD in SU, Var(O) = φ σ0² / n, chosen by the researcher on 2026-10-15 (open-items item 5)
  after this simulation's run ``loglink-sim-20261015b``, and ``mixed_model.loglink``'s default since (the runs' texts
  were first rendered before the decision; a re-render with ``--render-only`` states it, ``DECISION``);
- beside them, row 85's per-n-means slope (``inference.h1_slope``, point only), the bootstrap side's estimator. In
  this process it is unbiased by symmetry (log n equally spaced; given the cell effects the noise is exchangeable
  across n), so a model's bias is read from its mean difference from that slope on the same data sets, which has far
  less Monte Carlo error than its mean b̂ alone.

Reported per fit: mean b̂, its mean difference from the per-n-means slope and their correlation, SD of b̂, mean Wald
SE, the Wald 95% interval's coverage of −0.5, the share of replicates whose 90% Wald interval lies inside −0.5 ± 0.15
(H1's band at α = 0.05), and the mean fitted SDs. Each replicate is appended to ``reps.jsonl`` as it finishes and
skipped on a restart; ``summary.md`` and ``meta.json`` are written from the file at the end. ``--render-only``
rewrites them from an existing run's files without fitting, keeping the run's own meta and adding when and at which
commit it was rendered. One generator stream per replicate (seed 20261016 and the replicate index).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import inference as inf
from analysis import mixed_model as mm
from analysis.loop_summary import git_info
from bottomless.seeds import REPO_ROOT

OUT_ROOT = REPO_ROOT / "results" / "loglink-sim"
SEED, I, D, NS = 20261016, 12, 5, (200, 2000, 20000)
MU_SU, SD_U, SD_W, NOISE_SU, SIGMA0 = 1.5, 0.3, 0.2, 1.0, (0.3, 0.6)
B_TRUE = -0.5
MODELS = {"common": "one σ (row 49 as written)", "per_n": "one σ per n (the alternative, not chosen)",
          "su": "one SD in SU, φ σ0²/n (chosen 2026-10-15)"}
DECISION = ("The researcher chose the SU residual on 2026-10-15 (open-items item 5; `results/decisions.md`, "
            "2026-10-15 (evening)), after run loglink-sim-20261015b; the texts of these runs rendered before then said "
            "the choice was still open.")
LF = chr(10)


def _var_log_uniform(lo: float, hi: float) -> float:
    """Var(log U) for U ~ U(lo, hi), from E[log U] and E[log² U] in closed form."""
    def m1(x):
        return x * math.log(x) - x

    def m2(x):
        return x * (math.log(x) ** 2 - 2 * math.log(x) + 2)

    e1, e2 = (m1(hi) - m1(lo)) / (hi - lo), (m2(hi) - m2(lo)) / (hi - lo)
    return e2 - e1 * e1


EFFECTIVE_SD_DRAW = math.sqrt(SD_W ** 2 + _var_log_uniform(*SIGMA0))  # σ0 enters the draw term (module docstring)


def dataset(rep: int) -> list[dict]:
    rng = np.random.default_rng([SEED, rep])
    rows = []
    for i in range(I):
        u = rng.normal(0, SD_U)
        for d in range(D):
            s0, w = rng.uniform(*SIGMA0), rng.normal(0, SD_W)
            for n in NS:
                su = s0 / math.sqrt(n)
                o_su = MU_SU * math.exp(u + w) + rng.normal(0, NOISE_SU)
                rows.append({"namespace": "sim", "instance_id": f"i{i}", "draw": d, "n_val": n, "K": 100, "arm": "F1",
                             "proposer_label": "sim", "sigma0": s0, "O": o_su * su, "O_SU": o_su})
    return rows


def one(rep: int, models: tuple[str, ...] = tuple(MODELS)) -> dict:
    rs = dataset(rep)
    out = {"rep": rep, "per_n_means_b": inf.h1_slope(rs, B=0)["slope"].point}
    for residual in models:
        t = time.time()
        f = mm.loglink_rows(rs, residual=residual)
        out[residual] = {"b": f.b, "se_b": f.se_b, "sigma": f.sigma, "sd_instance": f.sd_instance,
                         "sd_draw": f.sd_draw, "converged": f.converged, "nodes": f.nodes,
                         "quadrature_check": f.quadrature_check, "held_flat": f.held_flat,
                         "at_boundary": f.at_boundary, "seconds": round(time.time() - t, 1)}
    return out


def summarise(reps: list[dict]) -> dict:
    """Per model fitted in every replicate (in ``MODELS``' order), and the per-n-means slope."""
    band = inf.band(*inf.H1_BAND)
    pnm = np.array([r["per_n_means_b"] if r["per_n_means_b"] is not None else np.nan for r in reps])
    out = {"reps": len(reps), "models": [k for k in MODELS if all(k in r for r in reps)]}
    for k in out["models"]:
        b = np.array([r[k]["b"] for r in reps])
        se = np.array([r[k]["se_b"] if r[k]["se_b"] is not None else np.nan for r in reps])
        ok, both = np.isfinite(se), np.isfinite(pnm)
        out[k] = {"mean_b": float(b.mean()), "sd_b": float(b.std(ddof=1)), "mean_se": float(np.nanmean(se)),
                  "mean_diff_per_n_means": float(np.mean(b[both] - pnm[both])),
                  "se_diff_per_n_means": float(np.std(b[both] - pnm[both], ddof=1) / math.sqrt(both.sum())),
                  "corr_per_n_means": float(np.corrcoef(b[both], pnm[both])[0, 1]),
                  "coverage95": float(np.mean(np.abs(b[ok] - B_TRUE) <= 1.959963984540054 * se[ok])),
                  "band_met_share": float(np.mean([inf.Wald(float(x), float(s)).passes(band, inf.ALPHA)
                                                   for x, s in zip(b[ok], se[ok])])),
                  "se_missing": int((~ok).sum()), "not_converged": sum(not r[k]["converged"] for r in reps),
                  "mean_sd_instance": float(np.mean([r[k]["sd_instance"] for r in reps])),
                  "mean_sd_draw": float(np.mean([r[k]["sd_draw"] for r in reps])),
                  "max_quadrature_check": float(max(r[k]["quadrature_check"] for r in reps)),
                  "nodes": sorted({r[k]["nodes"] for r in reps})}
    pb = pnm[np.isfinite(pnm)]
    out["per_n_means"] = {"mean_b": float(pb.mean()), "sd_b": float(pb.std(ddof=1)), "undefined": len(reps) - pb.size}
    return out


def render(s: dict, run_id: str, meta: dict) -> str:
    m = s["per_n_means"]
    row = ("| {name} | {mean_b:+.3f} | {mean_diff_per_n_means:+.3f} ± {se_diff_per_n_means:.3f} | "
           "{corr_per_n_means:.2f} | {sd_b:.3f} | {mean_se:.3f} | {coverage95:.2f} | {band_met_share:.2f} | "
           "{mean_sd_instance:.2f} | {mean_sd_draw:.2f} | {not_converged} | {max_quadrature_check:.1e} |")
    git = meta["git"]
    rendered = meta.get("rendered")
    L = [f"# H1's log-link mixed model under SU-scale noise: {run_id}", "",
         "Generated by `analysis/loglink_sim.py`; do not edit by hand. **Exploratory, not pre-registered**; synthetic "
         "data only (no loop record, no gate).", "",
         f"- Git: {git.get('commit', '')[:12]}{' (dirty)' if git.get('dirty_tracked') else ''}"
         + (f"; rendered from reps.jsonl at {rendered['git'].get('commit', '')[:12]}"
            f"{' (dirty)' if rendered['git'].get('dirty_tracked') else ''}, without refitting" if rendered else "")
         + f"; {s['reps']} replicates of {I} instances x {D} draws x n in {list(NS)}; true b = {B_TRUE}; optimism "
         f"{MU_SU} SU x exp(u + w), u SD {SD_U}, w SD {SD_W}, loop noise {NOISE_SU} SU at every n; σ0 ~ U{SIGMA0}.",
         "- Every model has the instance and draw-within-instance intercepts. σ0, drawn once per draw, multiplies the "
         f"mean, so it enters the draw term: the draw SD to compare with is {EFFECTIVE_SD_DRAW:.2f} (√({SD_W}² + "
         f"Var log U{SIGMA0})), not {SD_W}.",
         "- 'vs per-n means': the mean over replicates of b̂ minus row 85's per-n-means slope on the same data set "
         "(± its SE), and their correlation. The per-n-means slope is unbiased in this process by symmetry, so this "
         "difference estimates the model's bias with less Monte Carlo error than mean b̂ − (−0.5).",
         "- 'band met': the 90% Wald interval lies inside −0.5 ± 0.15 (H1's TOST at α = 0.05; the truth is inside, "
         "so this is the test's power here).", "",
         "| model | mean b̂ | vs per-n means | corr | SD of b̂ | mean SE | 95% coverage | band met | "
         f"mean SD instance (true {SD_U}) | mean SD draw (effective {EFFECTIVE_SD_DRAW:.2f}) | not converged | "
         "largest quadrature check |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
         *[row.format(name=MODELS[k], **s[k]) for k in s["models"]],
         "", f"Row 85's per-n-means slope (the bootstrap side's point estimate): mean {m['mean_b']:+.3f}, SD "
         f"{m['sd_b']:.3f} ({m['undefined']} undefined). Its mean's distance from −0.5 is these data sets' own "
         "offset (the estimator is unbiased here), which the fits on the same data sets share.", "",
         "## What this does not show", "",
         "- One data-generating process, chosen to look like the pilot (optimism about 1-2 SU, loop SD about 1 SU, "
         "σ0 0.3-0.6); other shapes (b ≠ −0.5, skewed noise, unbalanced loops, K = 300) are not simulated.",
         f"- {s['reps']} replicates: a coverage share carries a binomial error of about "
         f"±{2 * math.sqrt(0.95 * 0.05 / s['reps']):.2f} (2 SE at 0.95), and a mean b̂ about ± 2 SD / √{s['reps']}.",
         "- 'Coverage' is of the Wald interval at the normal reference; a t reference or a profile interval is not "
         "tried.",
         f"- It decides nothing by itself. {DECISION}", ""]
    return LF.join(L)


def _write(out: Path, s: dict, meta: dict, run_id: str) -> None:
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, run_id, meta), encoding="utf-8", newline=LF)
    print(out / "summary.md")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma-separated, of {list(MODELS)}")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or OUT_ROOT / a.run_id
    path = out / "reps.jsonl"
    if a.render_only:  # the run's own meta stays; only the summary, and when and where it was rendered, change
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        reps = sorted((json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()),
                      key=lambda r: r["rep"])
        s = summarise(reps)
        meta.update(summary=s, rendered={"utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
                                         "command": f"uv run python analysis/loglink_sim.py --run-id {a.run_id} "
                                                    "--render-only"})
        _write(out, s, meta, a.run_id)
        return
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    if not models or set(models) - set(MODELS):
        ap.error(f"--models takes some of {list(MODELS)}")
    out.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["rep"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} \
        if path.is_file() else set()
    started = datetime.now(timezone.utc).isoformat()
    for rep in range(a.reps):
        if rep in done:
            continue
        r = one(rep, models)
        with path.open("a", encoding="utf-8", newline=LF) as f:
            f.write(json.dumps(r) + LF)
        print(rep, *(r[m]["b"] for m in models), flush=True)
    reps = sorted((json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()),
                  key=lambda r: r["rep"])[:a.reps]
    s = summarise(reps)
    meta = {"experiment": "loglink-sim", "run_id": a.run_id, "generated_by": "analysis/loglink_sim.py",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
            "prereg_version": None, "exploratory": True, "seed": SEED, "models": list(models), "design": {
                "instances": I, "draws": D, "ns": list(NS), "mu_su": MU_SU, "sd_instance": SD_U, "sd_draw": SD_W,
                "effective_sd_draw": EFFECTIVE_SD_DRAW, "noise_su": NOISE_SU, "sigma0": list(SIGMA0),
                "b_true": B_TRUE},
            "mixed_model_settings": {"nodes": mm.NODES, "nodes_max": mm.NODES_MAX, "qc_tol": mm.QC_TOL},
            "summary": s, "command": f"uv run python analysis/loglink_sim.py --run-id {a.run_id} --reps {a.reps} "
                                     f"--models {','.join(models)}"}
    _write(out, s, meta, a.run_id)


if __name__ == "__main__":
    main()
