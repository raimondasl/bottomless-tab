"""M2's costed scope options (G1 decision 6, `results/decisions.md` 2026-10-14 (late night)): planning arithmetic.

**Not pre-registered, and it computes no gate's score or performance on any real record.** Pre-registration integrity
keeps every gate's scores on real loop records unseen until `PREREG.md` is frozen. The precision part below uses only
the labels of the pilot's accepted edits (the share that truly improved, E4's complement, already reported at G1), with
the AUC values *assumed*, never measured.

At G1, M2 did not fit its window as scoped (`results/compute-g1/g1-compute-20261014/summary.md`, section 11): the
gate-design scenario needs 1.25-1.66 times the 285H's capacity at 6 slots. The researcher asked for a costed scope
from committed scripts, starting from:
- F1 prefix scoring;
- 6 slots on the 285H;
- the N100 taking the fresh-seed and training-CV replays;
- those replays on a fixed random sample of the accepted edits instead of all of them;
- descoping steps 1-3 if needed (PLAN §13's order: drop the K = 300 subset, drop D2, F0/F3 draws 10 -> 8).

This script reruns `analysis/compute_g1.py`'s projection (its `analyse`, unchanged) and its gate-design scenario with
those levers. Occam's scope is as the researcher decided on 2026-10-11 (half the accepted edits plus the 500-edit
subsample) and does not change here.

**The replay sample.** A share s of the accepted F1 edits, drawn in one of two ways:
- *edits*: single edits at random. With s ≤ 1/2 the sample can be nested inside Occam's half (a random half of single
  edits, stratified by instance and n, as decided), so H3's comparison of Occam with fresh-seed replay runs on all the
  sampled edits. A sampled edit whose parent is outside the sample adds its parent's replays.
- *loops*: every accepted edit of a random share of the F1 loops, so every parent is in the sample but the starter. A
  sample of whole loops cannot sit inside Occam's edit-level half: they share about s/2 of the edits, unless Occam's
  half were redrawn by loops, which would change a decided scope (a separate proposal).

The units:
- the children: s · A;
- for *edits* only, the parents outside the sample: (1 − s) · s · (A − L), where a loop's first accepted edit has its
  draw's starter as parent (L = the F1 grid's loops);
- the starters: 120 · (1 − (1 − s)^3), one per training draw, each the first parent of its draw's 3 F1 loops.

At s = 1 this is A + 120, compute_g1's count.

**Precision of gate AUCs at each sample** (Hanley and McNeil 1982, the AUC's standard error from the numbers of
positives n1 and negatives n0):
- positives are accepted edits with dT > δ (the label);
- n1 and n0 are the grid's sampled edits at each n times the pilot's positive share at that n, each divided by a
  design effect for loops. Whole loops take the Pearson dispersion φ of the per-loop positive shares, floored at 1;
  single edits sampled at s take 1 + s (φ − 1), as each loop then contributes s of its edits (the G1 review's
  subsampling check agreed);
- the AUC is assumed at 0.6, 0.75 and 0.9;
- the SE of the difference of two gates' AUCs on the same edits is shown for an assumed correlation of 0.5 between
  the two estimates (SE · √(2(1 − r)));
- H3's own comparison runs on the edits that carry both Occam reproductions and replays: the sample itself for
  *edits* at s ≤ 1/2, Occam's half at s = 1, and about s/2 of A for *loops*.

These are planning figures for choosing a scope, not the pre-registered analysis (a two-stage cluster bootstrap,
`gates/evaluate.py`).

    uv run python analysis/m2_scope.py --run-id m2-scope-<date> --raw-root <main checkout>\\results\\raw

Writes `results/m2-scope/<run_id>/summary.md`, `options.csv` and `meta.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from analysis import compute_g1 as cg

cm = cg.cm
REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SHARES = (1.0, 0.5, 0.25)
STEPS = (0, 1, 2, 3)  # cumulative descoping steps of PLAN §13 (compute_measured.DESCOPE): 1 K = 300, 2 D2, 3 F0/F3 draws
STEP_NAMES = {0: "as projected", 1: "drop the K = 300 subset", 2: "and drop D2", 3: "and F0/F3 draws 10 -> 8"}
AUC_READINGS = (0.6, 0.75, 0.9)
PAIR_R = 0.5
H3_MARGIN = 0.03  # PLAN §4, H3: Occam's AUC "within ±0.03 of fresh-seed replay at matched cost"
REPLAY_ITEMS = cg.SPLIT_N100  # fresh-seed replay and training CV (the N100's share in the split)
SAMPLINGS = ("edits", "loops")
# The near-δ rescore (compute_items.json, m1m2-near-delta-rescore): the prefix-scored proposals at their high counts, by
# arm, as its count_basis lists them, and the proposer whose measured near-δ share each arm takes in the sensitivity.
NEAR_DELTA_ITEM = "m1m2-near-delta-rescore"
NEAR_DELTA_ARMS = (("F3", 12_000, "luna"), ("F0", 12_000, "luna"), ("C2", 36_400, "c2"), ("C3", 72_700, "c3"),
                   ("C5", 60_600, "c5"), ("D2", 4_000, "luna"), ("K = 300", 7_200, "luna"),
                   ("M1 control pilots", 9_700, "controls"))
C2_RUN = "pilot-c2-20261014"


def replay_units(A: float, share: float, sampling: str = "edits", loops: int = cg.F1_GRID_LOOPS,
                 starters: int = cg.GATE_STARTERS) -> float:
    """Replay units (one fresh-seed replay set or one CV container each) for a share of A accepted edits.

    ``edits``: a random share of the edits; a sampled edit whose parent is outside the sample adds its parent.
    ``loops``: every accepted edit of a random share of the F1 loops; every parent is then in the sample except each
    loop's starter. Both need each sampled draw's starter."""
    if not 0 < share <= 1:
        raise ValueError(f"share must be in (0, 1], not {share}")
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {SAMPLINGS}, not {sampling!r}")
    parents = (1 - share) * share * max(A - loops, 0.0) if sampling == "edits" else 0.0
    return share * A + parents + starters * (1 - (1 - share) ** 3)


def scope_counts(A: float, share: float, sampling: str = "edits") -> dict[str, list[tuple[str, float, int]]]:
    """compute_g1's gate counts with the fresh-seed and training-CV replays on a share of the accepted edits."""
    c = cg.gate_counts(A)
    u = replay_units(A, share, sampling)
    what = (f"a {share:.0%} sample of the accepted edits ({'whole loops' if sampling == 'loops' else 'single edits'}), "
            f"with the parents outside it and the starters")
    c["m2-gate-fresh-seed"] = [(f"{what}, k = 3", u, cg.LOW)]
    c["m2-gate-train-cv"] = [(f"{what}, one container", u, cg.LOW)]
    return c


def hanley_mcneil_se(auc: float, n1: float, n0: float) -> float:
    """SE of an AUC estimate from n1 positives and n0 negatives (Hanley and McNeil 1982, equation 2)."""
    if n1 <= 1 or n0 <= 1:
        return float("inf")
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    return math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0))


def dispersion(groups: list[tuple[int, int]]) -> float:
    """Pearson dispersion of per-group positive shares, (positives, size) per group, floored at 1."""
    groups = [(x, m) for x, m in groups if m > 0]
    N = sum(m for _, m in groups)
    if len(groups) < 2 or N == 0:
        return 1.0
    p = sum(x for x, _ in groups) / N
    if p in (0.0, 1.0):
        return 1.0
    chi2 = sum((x - m * p) ** 2 / (m * p * (1 - p)) for x, m in groups)
    return max(chi2 / (len(groups) - 1), 1.0)


def label_inputs(pilot: "cg.LoopRun", acc: dict) -> dict:
    """Per n and pooled: the pilot's accepted edits (done F1 K = 100 loops), their positive share (the label, dT > δ)
    and the loops' design effect. Reads labels only, no score."""
    use = {lid for lid, v in acc.items() if v["f1_k100"]}
    by_loop: dict[str, list[bool]] = {}
    n_of: dict[str, int] = {}
    for r in pilot.records:
        if r.get("loop_id") in use and int(r.get("a") or 0) > 0 and r.get("accepted"):
            if r.get("label_status") != "resolved":
                continue
            by_loop.setdefault(r["loop_id"], []).append(bool(r.get("label")))
            n_of[r["loop_id"]] = int(r["n_val"])
    out = {}
    for n in cg.N_LEVELS + ("all",):
        loops = [l for l in by_loop if n == "all" or n_of[l] == n]
        groups = [(sum(by_loop[l]), len(by_loop[l])) for l in loops]
        m = sum(g[1] for g in groups)
        out[n] = {"loops": len(loops), "edits": m, "positives": sum(g[0] for g in groups),
                  "share": (sum(g[0] for g in groups) / m) if m else float("nan"), "deff": dispersion(groups)}
    return out


def design_effect(phi: float, share: float, sampling: str) -> float:
    """The loops' design effect for a sample: whole loops keep φ; single edits at share s take 1 + s(φ − 1)."""
    return phi if sampling == "loops" else 1 + share * (phi - 1)


def h3_share(share: float, sampling: str) -> float:
    """The share of A carrying both Occam reproductions (its edit-level half) and replays."""
    if sampling == "loops":
        return share * 0.5
    return min(share, 0.5)


def precision(labels: dict, by_n_A: dict, share: float, sampling: str = "edits") -> dict:
    """SEs of an AUC (each assumed AUC) and of a paired difference, per n and pooled, at a sample share and design;
    the pooled row takes the grid's own positive share (A-weighted over n). Also the SE of H3's paired difference on
    the edits that carry both Occam and the replays."""
    tot = sum(by_n_A.values())
    grid_share = sum(by_n_A[n] * labels[n]["share"] for n in cg.N_LEVELS) / tot
    out = {}
    for n in cg.N_LEVELS + ("all",):
        A_n = tot if n == "all" else by_n_A[n]
        p = grid_share if n == "all" else labels[n]["share"]
        phi = labels[n]["deff"]

        def ses(sh: float, samp: str) -> tuple[dict, float, float]:
            d = design_effect(phi, sh, samp)
            n1, n0 = sh * A_n * p / d, sh * A_n * (1 - p) / d
            return {a: hanley_mcneil_se(a, n1, n0) for a in AUC_READINGS}, n1, n0
        se, n1, n0 = ses(share, sampling)
        h3 = h3_share(share, sampling)
        # H3's overlap: edit-level for both edit sampling and the independent loop/edit overlap (a scatter of edits)
        se_h3 = ses(h3, "edits")[0][0.75] * math.sqrt(2 * (1 - PAIR_R))
        out[n] = {"edits": share * A_n, "n1_eff": n1, "n0_eff": n0, "deff": design_effect(phi, share, sampling),
                  "se": se, "se_diff": {a: s * math.sqrt(2 * (1 - PAIR_R)) for a, s in se.items()},
                  "h3_edits": h3 * A_n, "h3_se_diff": se_h3}
    return out


def near_delta_shares(runs: list) -> dict[str, dict]:
    """The pilot's measured near-δ share of valid proposals, per proposer label (records' ``near_delta``)."""
    out: dict[str, list[int]] = {}
    for run in runs:
        for r in run.records:
            if int(r.get("a") or 0) > 0 and r.get("status") == "valid":
                v = out.setdefault(r.get("proposer_label"), [0, 0])
                v[0] += bool(r.get("near_delta"))
                v[1] += 1
    return {k: {"near": n, "valid": m, "share": n / m if m else float("nan")} for k, (n, m) in sorted(out.items())}


def near_delta_high(shares: dict[str, dict]) -> dict:
    """The near-δ rescore's high count at the measured shares: each arm's high count of prefix-scored proposals times
    its proposer's share (luna's for the LLM arms; C3 the mean of random and TPE; the M1 control pilots the controls'
    mean), scaled to the item's own total of prefix-scored proposals (216.6k; its basis's parts sum to 214.6k)."""
    s = {"luna": shares["luna-flex"]["share"], "c2": shares["c2"]["share"],
         "c3": (shares["c3r"]["share"] + shares["c3t"]["share"]) / 2, "c5": shares["c5"]["share"]}
    s["controls"] = (s["c2"] + s["c3"] + s["c5"]) / 3
    parts = [(arm, n, s[k]) for arm, n, k in NEAR_DELTA_ARMS]
    total = sum(n for _, n, _ in parts)
    frac = sum(n * f for _, n, f in parts) / total
    return {"parts": parts, "weighted_share": frac, "count_high": 216_600 * frac, "plan_share_high": 0.40}


def near_delta_projector(g: "cg.G1", count_high: float) -> "cg.Projector":
    """compute_g1's Projector with the near-δ rescore's high count replaced (nothing else changed)."""
    items = [{**it, "count_high": count_high} if it["id"] == NEAR_DELTA_ITEM else it for it in g.inp.items]
    if not any(it["id"] == NEAR_DELTA_ITEM for it in g.inp.items):
        raise SystemExit(f"{NEAR_DELTA_ITEM} is not in the inventory")
    return cg.Projector(replace(g.inp, items=items), g.models, g.ctx)


def m2_option(g: "cg.G1", rk: str, rule: str, step: int, share: float, A: float, sampling: str = "edits",
              proj: "cg.Projector | None" = None) -> dict:
    """M2 under one option: N100 seconds and each reading of the 285H's (3 at once), with the gate counts replaced."""
    proj = proj or g.proj
    counts = scope_counts(A, share, sampling)
    saved = cg.cp.ITEMS  # project_all sets compute_projection's module-level ITEMS; put it back afterwards
    try:
        out = {"N100": cg.gate_m2(proj.rows(cg.LUNA, rule, descope=step), counts)}
        for rd in cg.READINGS:
            out[rd] = cg.gate_m2(proj.rows(cg.LUNA, rule, g.ratios[rd], descope=step), counts)
    finally:
        cg.cp.ITEMS = saved
    return out


def alone(g: "cg.G1", m2: dict, s6: str) -> dict:
    """The 285H alone at 6 slots (Run A's 6-over-3 at reading s6), as compute_g1's gate_scenario."""
    need = m2["N100"]["total"]
    return cg.scenario_core(need, lambda rd, e: [(cg.SLOTS_6, m2[rd]["total"][e] / need[e]
                                                    * cg.slowdown(g, cg.SLOTS_6, rd, s6))],
                            cg.window_hours("M2"), g.util)


def split(g: "cg.G1", m2: dict, s6: str) -> dict:
    """The N100's 3 slots run the replays (N100 seconds); the 285H's 6 run the rest, as compute_g1's split_scenario."""
    hrs = cg.window_hours("M2")
    n100 = sum(m2["N100"]["items"][i] for i in REPLAY_ITEMS)
    rest_n = tuple(m2["N100"]["total"][e] - n100 for e in (0, 1))

    def rest_h(rd: str, e: int) -> float:
        return m2[rd]["total"][e] - sum(m2[rd]["items"][i] for i in REPLAY_ITEMS)
    h = cg.scenario_core(rest_n, lambda rd, e: [(cg.SLOTS_6, rest_h(rd, e) / rest_n[e]
                                                 * cg.slowdown(g, cg.SLOTS_6, rd, s6))], hrs, g.util)
    cap = cg.capacity_eq([(cm.WORKERS, 1.0)], hrs)
    return {"n100_hours": n100, "n100_multiple_util": cg.multiple(n100, cap) / g.util, "h285": h}


def fits(lo: float, hi: float) -> str:
    return "fits" if hi <= 1 else ("fits at the low reading only" if lo <= 1 else "does not fit")


SAMPLES = ((1.0, "edits"), (0.5, "edits"), (0.5, "loops"), (0.25, "edits"), (0.25, "loops"))
NEAR_DELTA_READINGS = (("plan", "the plan's readings (borderline 2-40%)"),
                       ("measured", "near-δ rescore at the pilot's measured shares (sensitivity)"))


def analyse(g: "cg.G1", raw_root: Path, files: "cg.Files") -> dict:
    s = g.gate["summary"]
    A = s["A"]["nbal"]
    by_n_A = {n: cg.F1_GRID_LOOPS / len(cg.N_LEVELS) * s["by_n"][n][0] for n in cg.N_LEVELS}
    labels = label_inputs(g.pilot, g.gate["acc"])
    c2 = cg.read_loop_run(files, raw_root, C2_RUN)
    nd_shares = near_delta_shares([g.pilot, g.ctrl, c2])
    nd = near_delta_high(nd_shares)
    projs = {"plan": g.proj, "measured": near_delta_projector(g, nd["count_high"])}
    options = []
    for ndk, _ in NEAR_DELTA_READINGS:
        for rk, rule in cg.F1_RULES:
            for step in STEPS:
                for share, sampling in SAMPLES:
                    m2 = m2_option(g, rk, rule, step, share, A, sampling, projs[ndk])
                    row = {"near_delta": ndk, "rule": rk, "step": step, "share": share, "sampling": sampling,
                           "n100_need_low": m2["N100"]["total"][0], "n100_need_high": m2["N100"]["total"][1],
                           "replay_units": replay_units(A, share, sampling)}
                    for s6, _ in cg.S6_READINGS:
                        a = alone(g, m2, s6)
                        sp = split(g, m2, s6)
                        row[f"alone_{s6}"] = a["multiple_util"]
                        row[f"split_{s6}_285h"] = sp["h285"]["multiple_util"]
                        row[f"split_{s6}_n100"] = sp["n100_multiple_util"]
                    options.append(row)
    return {"A": A, "A_ci": (s["A"]["lo"], s["A"]["hi"]), "by_n_A": by_n_A, "labels": labels, "options": options,
            "precision": {(sh, samp): precision(labels, by_n_A, sh, samp) for sh, samp in SAMPLES}, "util": g.util,
            "near_delta": {"shares": nd_shares, **nd}}


def _f(x: float, d: int = 2) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def render(r: dict, run_id: str, git: dict) -> str:
    L = [f"# M2's costed scope options: {run_id}", "",
         "Generated by `analysis/m2_scope.py`; do not edit by hand. **Planning arithmetic, not pre-registered; no gate's "
         "score or performance on a real record is computed** (only the labels of the pilot's accepted edits).", "",
         f"- Git: {git['git_commit'][:12]}{' (dirty)' if git['git_dirty'] else ''}. Inputs: `analysis/compute_g1.py`'s "
         f"`analyse` on the finished pilot (unchanged), its gate-design scenario with the levers below.",
         f"- A, the F1 grid's accepted edits: {r['A']:,.0f} (n-balanced; 95% {r['A_ci'][0]:,.0f}-{r['A_ci'][1]:,.0f}). "
         f"Occam's scope as decided (half the accepted edits plus the 500-edit subsample).",
         f"- Multiples are needed work over the M2 window's capacity (Oct 19-Nov 1, 14 days), at the N100's measured "
         f"utilisation ({r['util']:.3f}); low-high are the plan's readings (compute_g1). Below 1 the window's work fits.",
         "- *Alone*: the 285H's 6 slots run all of M2. *Split*: the N100's 3 slots run fresh-seed replay and training CV, "
         "the 285H's 6 slots the rest; each machine's multiple is its own work over its own capacity.",
         "- 6/3 readings: *steps* is Run A's median 6-over-3 over the timing suite's steps, *heavy* its heaviest step.",
         "- Replay sampling: *edits*, a random share of single edits (a sampled edit's parent outside the sample is "
         "replayed too); *loops*, every accepted edit of a random share of the F1 loops (parents are in the sample).",
         "- The verdict reads the split at the steps reading: both machines' multiples at or below 1 at both of the "
         "plan's readings, or at the low reading only.", ""]
    nd = r["near_delta"]
    for ndk, title in NEAR_DELTA_READINGS:
        L += [f"## 1{'a' if ndk == 'plan' else 'b'}. M2 against its window, by option: {title}", ""]
        if ndk == "measured":
            L += [f"Exploratory sensitivity: the near-δ rescore's high count at the pilot's measured near-δ shares "
                  f"({nd['count_high']:,.0f} rescores, a weighted share of {nd['weighted_share']:.3f}), against the "
                  f"plan's {nd['plan_share_high']:.0%} (86,700). The shares are in section 2. Nothing else changes.", ""]
        L += ["| F1 scoring | descoping | replay share | sampling | replay units | alone (steps) | alone (heavy) | split: 285H (steps) | split: 285H (heavy) | split: N100 | verdict (split, steps) |",
              "|---|---|---:|---|---:|---|---|---|---|---|---|"]
        for o in (x for x in r["options"] if x["near_delta"] == ndk):
            lo_h, hi_h = o["split_steps_285h"]
            n1 = o["split_steps_n100"]
            verdict = fits(max(lo_h, n1), max(hi_h, n1))
            samp = "—" if o["share"] == 1.0 else o["sampling"]
            L.append(f"| {o['rule']} | {o['step']}. {STEP_NAMES[o['step']]} | {o['share']:.0%} | {samp} | "
                     f"{o['replay_units']:,.0f} | {_f(o['alone_steps'][0])}-{_f(o['alone_steps'][1])} | "
                     f"{_f(o['alone_heavy'][0])}-{_f(o['alone_heavy'][1])} | {_f(lo_h)}-{_f(hi_h)} | "
                     f"{_f(o['split_heavy_285h'][0])}-{_f(o['split_heavy_285h'][1])} | {_f(n1)} | {verdict} |")
        L.append("")
    L += ["## 2. The pilot's measured near-δ shares (valid proposals)", "",
          "| proposer | near-δ | valid | share |", "|---|---:|---:|---:|"]
    for k, v in nd["shares"].items():
        L.append(f"| {k} | {v['near']} | {v['valid']} | {_f(v['share'], 3)} |")
    L += ["", "| arm | prefix-scored proposals (high) | share used |", "|---|---:|---:|"]
    for arm, n, f in nd["parts"]:
        L.append(f"| {arm} | {n:,} | {_f(f, 3)} |")
    L += ["", "## 3. The labels behind the precision figures (pilot accepted edits, done F1 K = 100 loops)", "",
          "| n | loops | accepted edits | true improvements (dT > δ) | share | design effect (loops) | grid edits (A by n) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for n in cg.N_LEVELS + ("all",):
        lb = r["labels"][n]
        ga = sum(r["by_n_A"].values()) if n == "all" else r["by_n_A"][n]
        L.append(f"| {n if n == 'all' else f'{n:,}'} | {lb['loops']} | {lb['edits']} | {lb['positives']} | "
                 f"{_f(lb['share'], 3)} | {_f(lb['deff'], 2)} | {ga:,.0f} |")
    L += ["", f"## 4. Precision of a gate's AUC and of a paired difference, by replay sample (AUC assumed; r = {PAIR_R})", "",
          f"H3's margin for Occam against fresh-seed replay is ±{H3_MARGIN}; a paired difference's SE well below it is "
          f"what the comparison needs. The replay gates' own AUCs use the whole sample; H3's comparison uses only the "
          f"edits that carry both Occam reproductions and replays (the last two columns). Design effects: section 3's φ "
          f"for whole loops, 1 + s(φ − 1) for single edits. The pooled rows take the grid's own positive share "
          f"(A-weighted over n).", "",
          "| replay sample | n | edits | design effect | positives (eff.) | SE of AUC at 0.6 / 0.75 / 0.9 | SE of a paired difference at 0.75 | H3 edits | H3 paired SE at 0.75 |",
          "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for sh, samp in SAMPLES:
        for n in cg.N_LEVELS + ("all",):
            p = r["precision"][(sh, samp)][n]
            ses = " / ".join(_f(p["se"][a], 3) for a in AUC_READINGS)
            lab = "100%" if sh == 1.0 else f"{sh:.0%} {samp}"
            L.append(f"| {lab} | {n if n == 'all' else f'{n:,}'} | {p['edits']:,.0f} | {_f(p['deff'], 2)} | "
                     f"{p['n1_eff']:,.0f} | {ses} | {_f(p['se_diff'][0.75], 3)} | {p['h3_edits']:,.0f} | "
                     f"{_f(p['h3_se_diff'], 3)} |")
    L += ["", "## What this does not show", "",
          "- The AUCs are assumed, not measured: no gate has been scored on a real record (pre-registration integrity).",
          "- The design effect is the labels' clustering in loops; how gate scores cluster is not known before PREREG. "
          "The φ values rest on 8, 16 and 8 loops (7-15 df), so they are rough: for n = 200's 3.44 on 7 df, a 95% "
          "interval runs from about 1.5 to 14.",
          "- Every option is costed at A's n-balanced point; A's 95% interval (above) would move the multiples near 1 "
          "by up to about 0.1 (the N100's replay multiple scales with A).",
          "- The replay counts assume a random sample independent of the loops' paths; parents outside an edit sample "
          "are counted as extra replays. Only edit samples of at most half nest inside Occam's half.",
          "- The measured near-δ reading (1b) changes only the rescore's high count; the count is still split by the "
          "plan's pool shares, and luna's share is the full-set one (0.005; about 0.009 on prefix rows, +1.5% to the "
          "count). The G1 review found each of these moves any multiple by under 0.005.",
          "- M3 is not re-planned here (`g1-compute-20261014`, sections 2-4).", ""]
    return LF.join(L)


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--raw-root", required=True, help="the main checkout's results/raw (read only)")
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    git = _git()
    files = cg.Files()
    g = cg.analyse(Path(a.raw_root), files)
    r = analyse(g, Path(a.raw_root), files)
    out = REPO / "results" / "m2-scope" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(render(r, a.run_id, git), encoding="utf-8", newline=LF)
    fields = ["near_delta", "rule", "step", "share", "sampling", "replay_units", "n100_need_low", "n100_need_high"] + \
        [f"{k}_{s6}{suf}" for s6, _ in cg.S6_READINGS for k, suf in (("alone", ""), ("split", "_285h"), ("split", "_n100"))]
    with (out / "options.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator=LF)
        w.writerow(fields)
        for o in r["options"]:
            w.writerow([json.dumps(o[k]) if isinstance(o[k], tuple) else o[k] for k in fields])
    meta = {"experiment": "m2-scope", "run_id": a.run_id, "script": "analysis/m2_scope.py", **git,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "raw_root": str(a.raw_root),
            "planning_arithmetic": True, "no_gate_score_computed": True, "A": r["A"], "labels": r["labels"],
            "near_delta": r["near_delta"], "samples": SAMPLES,
            "shares": SHARES, "steps": STEPS, "auc_readings": AUC_READINGS, "pair_r": PAIR_R}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
