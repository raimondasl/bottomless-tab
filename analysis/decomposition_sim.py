"""Decomposition simulation for PLAN.md section 10 (RQ1): the M0 check of the optimism split.

What it does
------------
Simulates greedy loops (F1: accept iff V(child) < V(incumbent)) on a per-row loss model and
reports, at K = 10/30/100 and n in {200, 2000, 20000}, all in SU = optimism / (sigma0 / sqrt(n)):

* O, the total optimism E1 = (V_0 - V_K) - (T_0 - T_K) = e_V(0) - e_V(I_K),
  with e_V(c) = V(c) - T(c) (risks; positive = flattering). Identity checked every run:
  O = -sum_{accepted t <= K} nu_t, nu_t = e_V(child_t) - e_V(parent_t).
* the PLAN section 10 split with the sign fixed:
  A_plan = -N_acc * mean_{all t <= K} nu_t,  S_plan = O - A_plan
         = -N_acc * (mean_{accepted} nu - mean_{all} nu).
* the shadow-selection split (the definition implemented, "logged replay"):
  S_sh = mean over R shadow sets s of the optimism the same acceptance rule gets when it is
  re-run on shadow set s over the SAME logged candidate list c_0..c_K. Each logged proposal
  c_t is compared, with its logged per-row losses on s, against the current SHADOW incumbent
  (which may differ from c_t's real parent); if it wins on s it becomes the shadow incumbent.
  Shadow optimism = e_s(c_0) - e_s(shadow incumbent at K). A_sh = O - S_sh.
  This needs only logged predictions, so it can be computed offline in the real study.
* two diagnostics for where the greedy "ratchet" lands:
  - rebased shadow (A_reb = O - S_reb): each shadow loop applies the logged EDIT t (its true
    change delta_t, its seed draw, and for additive edits its increments) to the shadow incumbent
    instead of the real one. Which shadow rows a replacing edit touches is redrawn, which leaves
    the law of each shadow loop unchanged. For a proposer that does not read V the shadow loop is
    then a replica in distribution of the real loop, so E[A_reb] = 0 by construction. In the real
    study it would need every logged edit re-trained on top of each shadow incumbent (and
    full-file rewrites have no well-defined rebase).
  - pairwise shadow (A_pair = O - S_pair): S_pair = sum over logged proposals of the selected
    shadow gain -De_s(t) * 1[V_s(child_t) < V_s(parent_t)], i.e. each logged (parent, child)
    pair is judged on shadow s as if the child were applied to the shadow incumbent as an
    additive loss delta. Offline-computable.
* (d) the V' placebo for every proposer: optimism of the real incumbent measured on V'
  (V' never used), the PLAN split computed on V' (acceptance still by V), and the shadow
  split with V' in the role of the selection set (greedy replay on V' minus S_sh).

Per-row loss model (sigma0 = 1 units; SU = value * sqrt(n))
----------------------------------------------------------
Per-row loss of candidate c on row i of a data set:  l_c(i) = L(i) + u_c(i) + b_c + zeta_c(i) - tilt.
* L(i): row component common to all candidates (label noise, hard inputs). It cancels exactly in
  every reported quantity (all are differences between candidates), so it is not simulated; it
  only fixes sigma0^2 = Var(L) + tau^2 + seed_sd^2 = 1.
* u_c(i): structural excess loss. Every row is "owned" by the last edit in c's lineage that touched
  it; its value is mu_owner + eta_i, eta_i ~ N(0, tau^2). An edit touches each row of each set
  independently with probability rho (children differ from parents on a fraction of rows; parent
  and child share all other rows) and REPLACES the touched rows' values with fresh ones of mean
  T_struct(parent) + delta/rho, so the true change is exactly delta. The "additive" variant (b2)
  ADDS an increment of mean delta/rho on touched rows instead (no regression to the mean).
  Simulated through per-owner-block sufficient statistics, so the cost does not grow with n: given a
  block's count c and residual sum E, a random k-subset has residual sum ~ N(kE/c, tau^2 k(c-k)/c).
  This is exact for each comparison, but it forgets what a rejected proposal revealed about the
  particular rows it touched (and the row overlap between sibling proposals). --validate-rows N
  therefore re-runs (b) with every row materialised at n = 200 and reports both side by side.
* b_c + zeta_c(i): seed component, redrawn for every fit (zeta iid N(0, seed_sd^2) per row,
  b_c ~ N(0, seed_T_sd^2) is its true-risk effect). Its set means are exactly Gaussian.
* tilt: (c) only. Every proposal of the known-tilt proposer lowers its own V-row losses so that its
  V mean drops by a/sqrt(n) (a in SU) relative to its parent; inherited additively; no effect on
  V', shadow sets or T. The final incumbent therefore carries a * (lineage depth) SU of tilt.

Proposers
---------
(a)  seed-swap on a stochastic base: structure never changes; each candidate is a fresh seed
     (exchangeable candidates, does not read V).
(b)  non-reading edit chain: each proposal is a random replacing edit of the incumbent.
(b2) the same chain with additive edits (sensitivity case).
(c)  known-tilt adaptive proposer: (b) plus the tilt a per step.
(d)  V' placebo, computed for every proposer.

Run (shared machine: single-threaded BLAS, one process):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run python analysis/decomposition_sim.py
The script writes analysis/decomposition_sim_results.md (override with --out).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Proposer:
    key: str
    label: str
    kind: str  # "seedswap" | "replace" | "additive"
    tilt: float = 0.0  # SU lowered on V per proposal step (inherited)


def proposer_list(tilts: list[float]) -> list[Proposer]:
    out = [
        Proposer("a", "(a) seed-swap", "seedswap"),
        Proposer("b", "(b) edit chain", "replace"),
        Proposer("b2", "(b2) additive edit chain", "additive"),
    ]
    for i, a in enumerate(tilts):
        out.append(Proposer(f"c{i + 1}", f"(c) tilt a={a:g}", "replace", tilt=a))
    return out


# --------------------------------------------------------------------------------------------
# One cell: B loops of one proposer at one n, all vectorised over loops.
# Set index 0 = V, 1 = V', 2.. = R shadow sets.
# --------------------------------------------------------------------------------------------


def _subset_removed(rng, cnt, esum, mu, rho, tau):
    """Random rho-subset of each owner block: returns (k, X, removed_value_sum).

    cnt, esum: (..., nb) block counts and residual sums; mu broadcastable to them.
    """
    k = rng.binomial(cnt, rho)
    cs = np.maximum(cnt, 1)
    X = k * esum / cs + tau * np.sqrt(k * (cnt - k) / cs) * rng.standard_normal(k.shape)
    removed = (k * mu + X).sum(-1)
    return k, X, removed


def run_cell(prop: Proposer, n: int, args, rng: np.random.Generator) -> dict[int, dict[str, np.ndarray]]:
    B, K, R = args.n_loops, max(args.checkpoints), args.R
    S = 2 + R
    sq = np.sqrt(n)
    rho, tau = args.rho, args.tau
    to_s0 = 1.0 / args.sigma0  # metric units -> sigma0 units
    muT, sT = args.mu_T * to_s0, args.s_T * to_s0
    if prop.kind == "seedswap":
        seed_sd, seed_T_sd = args.seed_sd_a, args.seed_T_sd * to_s0
    else:
        seed_sd, seed_T_sd = args.edit_seed_sd, 0.0
    if tau**2 + seed_sd**2 >= 1.0:
        raise ValueError("tau^2 + seed_sd^2 must be < 1 (sigma0 = 1 includes the common row term)")
    tilt_step = prop.tilt / sq
    kind = prop.kind
    bidx = np.arange(B)

    val = np.empty((B, S, K + 1))  # logged set means (V includes the tilt)
    Tc = np.empty((B, K + 1))  # true risk relative to the starter's structural risk
    par = np.zeros((B, K + 1), np.int64)
    acc = np.zeros((B, K + 1), bool)
    inc_hist = np.zeros((B, K + 1), np.int64)
    tilt_c = np.zeros((B, K + 1))

    # starter c_0: one block of n rows on every set
    E0 = tau * sq * rng.standard_normal((B, S))
    zeta0 = (seed_sd / sq) * rng.standard_normal((B, S))
    b0 = seed_T_sd * rng.standard_normal(B)
    val[:, :, 0] = E0 / n + zeta0 + b0[:, None]
    Tc[:, 0] = b0

    inc = np.zeros(B, np.int64)
    inc_sum = E0.copy()  # structural value sum of the incumbent on each set
    inc_Ts = np.zeros(B)  # structural true risk of the incumbent
    inc_tilt = np.zeros(B)
    if kind == "replace":
        cnt = np.zeros((B, S, K + 1), np.int64)
        cnt[:, :, 0] = n
        Es = np.zeros((B, S, K + 1))
        Es[:, :, 0] = E0
        mu = np.zeros((B, K + 1))

    # rebased shadow loops, one per shadow set
    r_sum = E0[:, 2:].copy()
    r_Ts = np.zeros((B, R))
    r_val = val[:, 2:, 0].copy()
    r_T = np.repeat(b0[:, None], R, axis=1)
    if kind == "replace":
        r_cnt = np.zeros((B, R, K + 1), np.int64)
        r_cnt[:, :, 0] = n
        r_Es = np.zeros((B, R, K + 1))
        r_Es[:, :, 0] = E0[:, 2:]
        r_mu = np.zeros((B, R, K + 1))
    e0_sh = val[:, 2:, 0] - Tc[:, 0][:, None]
    r_O: dict[int, np.ndarray] = {}

    for t in range(1, K + 1):
        # ---- the real loop: proposal t is an edit of the real incumbent
        if kind == "seedswap":
            delta = np.zeros(B)
            dsum = np.zeros((B, S))
        else:
            delta = muT + sT * rng.standard_normal(B)
            if kind == "replace":
                k, X, removed = _subset_removed(rng, cnt[:, :, :t], Es[:, :, :t], mu[:, None, :t], rho, tau)
                knew = k.sum(-1)
                mu_new = inc_Ts + delta / rho
                Enew = tau * np.sqrt(knew) * rng.standard_normal((B, S))
                dsum = knew * mu_new[:, None] + Enew - removed
            else:  # additive
                knew = rng.binomial(n, rho, (B, S))
                dsum = knew * (delta / rho)[:, None] + tau * np.sqrt(knew) * rng.standard_normal((B, S))
        zeta = (seed_sd / sq) * rng.standard_normal((B, S))
        bt = seed_T_sd * rng.standard_normal(B)
        cand_sum = inc_sum + dsum
        cand_Ts = inc_Ts + delta
        cand_tilt = inc_tilt + tilt_step
        v = cand_sum / n + zeta + bt[:, None]
        v[:, 0] -= cand_tilt
        val[:, :, t] = v
        Tc[:, t] = cand_Ts + bt
        tilt_c[:, t] = cand_tilt
        par[:, t] = inc
        a = v[:, 0] < val[bidx, 0, inc]
        acc[:, t] = a
        if a.any():
            if kind == "replace":
                cnt[a, :, :t] -= k[a]
                Es[a, :, :t] -= X[a]
                cnt[a, :, t] = knew[a]
                Es[a, :, t] = Enew[a]
                mu[a, t] = mu_new[a]
            inc_sum[a] = cand_sum[a]
            inc_Ts[a] = cand_Ts[a]
            inc_tilt[a] = cand_tilt[a]
            inc[a] = t
        inc_hist[:, t] = inc

        # ---- rebased shadow loops: the same edit applied to each shadow incumbent (no tilt)
        if kind == "seedswap":
            rd = 0.0
        elif kind == "replace":
            rk, rX, rremoved = _subset_removed(rng, r_cnt[:, :, :t], r_Es[:, :, :t], r_mu[:, :, :t], rho, tau)
            rknew = rk.sum(-1)
            rmu_new = r_Ts + (delta / rho)[:, None]
            rEnew = tau * np.sqrt(rknew) * rng.standard_normal((B, R))
            rd = rknew * rmu_new + rEnew - rremoved
        else:  # additive increments do not depend on the parent: identical to the logged ones
            rd = dsum[:, 2:]
        rc_sum = r_sum + rd
        rc_Ts = r_Ts + delta[:, None]
        rc_val = rc_sum / n + zeta[:, 2:] + bt[:, None]
        ra = rc_val < r_val
        if ra.any():
            if kind == "replace":
                sub_c = r_cnt[:, :, :t]
                sub_e = r_Es[:, :, :t]
                sub_c[ra] -= rk[ra]
                sub_e[ra] -= rX[ra]
                r_cnt[:, :, t][ra] = rknew[ra]
                r_Es[:, :, t][ra] = rEnew[ra]
                r_mu[:, :, t][ra] = rmu_new[ra]
            r_sum[ra] = rc_sum[ra]
            r_Ts[ra] = rc_Ts[ra]
            r_val[ra] = rc_val[ra]
            r_T[ra] = (rc_Ts + bt[:, None])[ra]
        if t in args.checkpoints:
            r_O[t] = e0_sh - (r_val - r_T)

    # ---- post-processing
    e = val - Tc[:, None, :]
    par_b = np.broadcast_to(par[:, None, 1:], (B, S, K))
    e_par = np.take_along_axis(e, par_b, axis=2)
    nu = e[:, :, 1:] - e_par  # (B, S, K): De on every set for every proposal
    dV = val[:, :, 1:] - np.take_along_axis(val, par_b, axis=2)
    pair_gain = np.cumsum(-nu * (dV < 0), axis=2)  # pairwise shadow, cumulative over t

    # logged replay of the greedy rule on V' and on every shadow set
    cur = val[:, 1:, 0].copy()
    rinc = np.zeros((B, S - 1), np.int64)
    rinc_at: dict[int, np.ndarray] = {}
    for t in range(1, K + 1):
        vt = val[:, 1:, t]
        better = vt < cur
        cur = np.where(better, vt, cur)
        rinc = np.where(better, t, rinc)
        if t in args.checkpoints:
            rinc_at[t] = rinc.copy()

    out: dict[int, dict[str, np.ndarray]] = {}
    for Kc in args.checkpoints:
        incK = inc_hist[:, Kc]
        accK = acc[:, 1 : Kc + 1]
        nacc = accK.sum(1)
        nuV = nu[:, 0, :Kc]
        O = e[:, 0, 0] - e[bidx, 0, incK]
        ident_err = np.abs(O + (nuV * accK).sum(1)).max()
        A_plan = -nacc * nuV.mean(1)
        nuP = nu[:, 1, :Kc]
        Ap_plan = -nacc * nuP.mean(1)
        Sp_plan = -(nuP * accK).sum(1) - Ap_plan
        # logged replay optimism on V' (column 0) and shadows (columns 1..)
        e_rep = np.take_along_axis(e[:, 1:, :], rinc_at[Kc][:, :, None], axis=2)[:, :, 0]
        O_rep = e[:, 1:, 0] - e_rep
        S_sh = O_rep[:, 1:].mean(1)
        S_pair = pair_gain[:, 2:, Kc - 1].mean(1)
        S_reb = r_O[Kc].mean(1)
        res = {
            "N_acc": nacc.astype(float),
            "TG": (Tc[:, 0] - Tc[bidx, incK]) * sq,
            "O": O * sq,
            "A_plan": A_plan * sq,
            "S_plan": (O - A_plan) * sq,
            "S_sh": S_sh * sq,
            "A_sh": (O - S_sh) * sq,
            "S_reb": S_reb * sq,
            "A_reb": (O - S_reb) * sq,
            "S_pair": S_pair * sq,
            "A_pair": (O - S_pair) * sq,
            "tilt": tilt_c[bidx, incK] * sq,
            "Op_real": (e[:, 1, 0] - e[bidx, 1, incK]) * sq,
            "Ap_plan": Ap_plan * sq,
            "Sp_plan": Sp_plan * sq,
            "Ap_sh": (O_rep[:, 0] - S_sh) * sq,
            "_ident_err_SU": np.array([ident_err * sq]),
        }
        out[Kc] = res
    return out


# --------------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------------


def run_rows_check(n: int, args, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """(b) edit chain with every row of V and the R shadow sets materialised (validation of the block model)."""
    B, K, R = args.validate_rows, max(args.checkpoints), args.R
    S = 1 + R  # V and shadows
    sq = np.sqrt(n)
    rho, tau = args.rho, args.tau
    muT, sT = args.mu_T / args.sigma0, args.s_T / args.sigma0
    bidx = np.arange(B)
    inc_rows = tau * rng.standard_normal((B, S, n))
    val = np.empty((B, S, K + 1))
    Tc = np.zeros((B, K + 1))
    par = np.zeros((B, K + 1), np.int64)
    acc = np.zeros((B, K + 1), bool)
    val[:, :, 0] = inc_rows.mean(-1)
    inc_T = np.zeros(B)
    inc = np.zeros(B, np.int64)
    for t in range(1, K + 1):
        delta = muT + sT * rng.standard_normal(B)
        touched = rng.random((B, S, n)) < rho
        new = (inc_T + delta / rho)[:, None, None] + tau * rng.standard_normal((B, S, n))
        cand = np.where(touched, new, inc_rows)
        val[:, :, t] = cand.mean(-1)
        Tc[:, t] = inc_T + delta
        par[:, t] = inc
        a = val[:, 0, t] < val[bidx, 0, inc]
        acc[:, t] = a
        inc_rows[a] = cand[a]
        inc_T[a] = Tc[a, t]
        inc[a] = t
    e = val - Tc[:, None, :]
    O = e[:, 0, 0] - e[bidx, 0, inc]
    nu = e[:, 0, 1:] - e[bidx[:, None], 0, par[:, 1:]]
    nacc = acc[:, 1:].sum(1)
    A_plan = -nacc * nu.mean(1)
    cur = val[:, 1:, 0].copy()
    j = np.zeros((B, R), np.int64)
    for t in range(1, K + 1):
        better = val[:, 1:, t] < cur
        cur = np.where(better, val[:, 1:, t], cur)
        j = np.where(better, t, j)
    es = e[:, 1:, :]
    S_sh = (es[:, :, 0] - np.take_along_axis(es, j[:, :, None], axis=2)[:, :, 0]).mean(1)
    return {
        "N_acc": nacc.astype(float),
        "O": O * sq,
        "A_plan": A_plan * sq,
        "S_sh": S_sh * sq,
        "A_sh": (O - S_sh) * sq,
    }


def ms(x: np.ndarray) -> tuple[float, float]:
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


def f_pm(x: np.ndarray) -> str:
    m, s = ms(x)
    return f"{m:+.2f} ± {s:.2f}"


def f_m(x: np.ndarray, d: int = 2, sign: bool = True) -> str:
    m = float(np.mean(x))
    return f"{m:+.{d}f}" if sign else f"{m:.{d}f}"


def git_info() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
        return f"{h}{' (tracked files modified)' if d else ''}" if h else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def zmax(cells, key):
    zs = []
    for r in cells:
        m, s = ms(r[key])
        zs.append(abs(m) / s if s > 0 else (0.0 if m == 0 else np.inf))
    return max(zs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-loops", type=int, default=300, help="loops per (proposer, n) cell")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[10, 30, 100], help="K values (nested reads)")
    ap.add_argument("--n-values", type=int, nargs="+", default=[200, 2000, 20000])
    ap.add_argument("--R", type=int, default=8, help="shadow sets per loop")
    ap.add_argument("--rho", type=float, default=0.1, help="fraction of rows an edit touches")
    ap.add_argument("--tau", type=float, default=0.35, help="per-row SD of the structural excess loss (sigma0 units)")
    ap.add_argument("--sigma0", type=float, default=0.6, help="per-row loss SD in metric units (converts mu_T, s_T)")
    ap.add_argument("--mu-T", dest="mu_T", type=float, default=0.002, help="mean true change per edit (metric; >0 = worse)")
    ap.add_argument("--s-T", dest="s_T", type=float, default=0.008, help="SD of true change per edit (metric)")
    ap.add_argument("--seed-sd-a", type=float, default=0.3, help="(a) per-row seed noise SD (sigma0 units = SU per set)")
    ap.add_argument("--seed-T-sd", type=float, default=0.002, help="(a) SD of a seed's true-risk effect (metric)")
    ap.add_argument("--edit-seed-sd", type=float, default=0.0, help="(b),(c) fresh per-fit seed noise (sigma0 units)")
    ap.add_argument("--tilts", type=float, nargs="+", default=[0.05, 0.2], help="(c) tilt a per step, SU")
    ap.add_argument("--proposers", nargs="+", default=None, help="subset of keys: a b b2 c1 c2 ...")
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--no-sens", action="store_true", help="skip the (b) sensitivity table")
    ap.add_argument("--sens-n-values", type=int, nargs="+", default=[200, 2000])
    ap.add_argument(
        "--validate-rows", type=int, default=1000, help="loops for the materialised-row check of (b) at n = 200 (0 = skip)"
    )
    ap.add_argument("--out", default=str(Path(__file__).with_name("decomposition_sim_results.md")))
    args = ap.parse_args(argv)
    args.checkpoints = sorted(set(args.checkpoints))

    props_all = proposer_list(args.tilts)
    props = [p for p in props_all if args.proposers is None or p.key in args.proposers]
    t_start = time.time()
    results: dict[tuple[str, int], dict[int, dict[str, np.ndarray]]] = {}
    for p in props:
        pi = [q.key for q in props_all].index(p.key)
        for n in args.n_values:
            t0 = time.time()
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, pi, n]))
            results[(p.key, n)] = run_cell(p, n, args, rng)
            print(f"{p.label:28s} n={n:6d}  {time.time() - t0:5.1f}s", flush=True)

    Ks = args.checkpoints
    Kmax = max(Ks)

    # sensitivity of the (b) edit chain: row sharing, null edits, seed noise in every refit
    sens_variants = [
        ("rho = 0.03", dict(rho=0.03)),
        ("rho = 0.3", dict(rho=0.3)),
        ("rho = 1 (no shared rows)", dict(rho=1.0)),
        ("null edits (delta = 0)", dict(mu_T=0.0, s_T=0.0)),
        ("+ seed noise 0.3 per refit", dict(edit_seed_sd=0.3)),
    ]
    sens: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    if not args.no_sens:
        pb = Proposer("b", "(b) edit chain", "replace")
        for vi, (vlabel, over) in enumerate(sens_variants):
            sargs = argparse.Namespace(**{**vars(args), **over, "checkpoints": [Kmax]})
            for n in args.sens_n_values:
                t0 = time.time()
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, 100 + vi, n]))
                sens[(vlabel, n)] = run_cell(pb, n, sargs, rng)[Kmax]
                print(f"sens (b) {vlabel:28s} n={n:6d}  {time.time() - t0:5.1f}s", flush=True)
    val_md = ""
    if args.validate_rows > 0:
        t0 = time.time()
        vn = 200
        rows = run_rows_check(vn, args, np.random.default_rng(np.random.SeedSequence([args.seed, 200, vn])))
        vargs = argparse.Namespace(**{**vars(args), "n_loops": args.validate_rows, "checkpoints": [Kmax]})
        blk_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 201, vn]))
        blk = run_cell(Proposer("b", "(b) edit chain", "replace"), vn, vargs, blk_rng)[Kmax]
        vrows = [
            "| quantity | materialised rows | block model | z |",
            "|---|---:|---:|---:|",
        ]
        for key, lab in [("N_acc", "N_acc"), ("O", "O"), ("A_plan", "plan A"), ("S_sh", "shadow S"), ("A_sh", "shadow A")]:
            (m1, s1), (m2, s2) = ms(rows[key]), ms(blk[key])
            vrows.append(f"| {lab} | {m1:+.3f} ± {s1:.3f} | {m2:+.3f} ± {s2:.3f} | {(m1 - m2) / np.hypot(s1, s2):+.1f} |")
        val_md = (
            f"\n## Validation of the block model ((b), n = {vn}, K = {Kmax}, {args.validate_rows} loops each, "
            "independent seeds)\n\n" + "\n".join(vrows) + "\n"
        )
        print(f"row validation  {time.time() - t0:5.1f}s", flush=True)
    runtime = time.time() - t_start
    ident = max(float(results[c][K]["_ident_err_SU"][0]) for c in results for K in Ks)

    # ---------------- tables
    main_rows = [
        "| proposer | n | K | N_acc | true gain | O | plan A | plan S | shadow S | shadow A | rebased A | pairwise A | tilt carried |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    plac_rows = [
        "| proposer | n | K | O′ (real incumbent on V′) | plan A′ | plan S′ | shadow A′ (V′ replay − S) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in props:
        for n in args.n_values:
            for K in Ks:
                r = results[(p.key, n)][K]
                main_rows.append(
                    f"| {p.label} | {n} | {K} | {f_m(r['N_acc'], 1, False)} | {f_m(r['TG'])} | {f_pm(r['O'])} | "
                    f"{f_pm(r['A_plan'])} | {f_m(r['S_plan'])} | {f_m(r['S_sh'])} | {f_pm(r['A_sh'])} | "
                    f"{f_pm(r['A_reb'])} | {f_pm(r['A_pair'])} | {f_m(r['tilt']) if p.tilt else '—'} |"
                )
                plac_rows.append(
                    f"| {p.label} | {n} | {K} | {f_pm(r['Op_real'])} | {f_pm(r['Ap_plan'])} | "
                    f"{f_pm(r['Sp_plan'])} | {f_pm(r['Ap_sh'])} |"
                )

    sens_rows = [
        f"| (b) variant (K = {Kmax}) | n | N_acc | true gain | O | plan A | shadow S | shadow A | rebased A | pairwise A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vlabel, _ in sens_variants:
        for n in args.sens_n_values:
            if (vlabel, n) not in sens:
                continue
            r = sens[(vlabel, n)]
            sens_rows.append(
                f"| {vlabel} | {n} | {f_m(r['N_acc'], 1, False)} | {f_m(r['TG'])} | {f_pm(r['O'])} | "
                f"{f_pm(r['A_plan'])} | {f_m(r['S_sh'])} | {f_pm(r['A_sh'])} | {f_pm(r['A_reb'])} | {f_pm(r['A_pair'])} |"
            )
    sens_md = (
        "\n## Sensitivity of the (b) edit chain (other parameters as above)\n\n" + "\n".join(sens_rows) + "\n"
        if sens
        else ""
    )

    # ---------------- checks and numbers for the conclusions
    def cells(keys, Ksel=None):
        return [results[(k, n)][K] for k in keys for n in args.n_values for K in (Ksel or Ks) if (k, n) in results]

    have = {p.key for p in props}
    tilt_keys = [p.key for p in props if p.tilt]
    lines_chk = [f"- Identity O = −Σ_accepted Δe_V holds in every loop (max |error| {ident:.1e} SU)."]
    if "a" in have:
        ca = cells(["a"])
        same = max(float(np.max(np.abs(c["A_reb"] - c["A_sh"]))) for c in ca)
        lines_chk.append(
            f"- (a) seed-swap: shadow A max |z| over all n, K = {zmax(ca, 'A_sh'):.1f} (≈ 0 expected; candidates are "
            f"exchangeable, so logged replay is exact). Rebased = logged replay to {same:.0e} SU. PLAN-split A at "
            f"K = {Kmax}: {', '.join(f_pm(results[('a', n)][Kmax]['A_plan']) for n in args.n_values)} SU "
            f"(n = {', '.join(map(str, args.n_values))}): spurious, from regression of the selected parent."
        )
    if "b" in have:
        cb = cells(["b"])
        fr = [
            f"{np.mean(results[('b', n)][K]['A_sh']) / np.mean(results[('b', n)][K]['O']):.2f}"
            for n in args.n_values
            for K in [Kmax]
        ]
        lines_chk.append(
            f"- (b) edit chain: rebased A max |z| = {zmax(cb, 'A_reb'):.1f} (≈ 0 by construction). Logged-replay "
            f"shadow A / O at K = {Kmax}: {', '.join(fr)} (n = {', '.join(map(str, args.n_values))}): the ratchet "
            f"is booked as adaptive. Pairwise A at K = {Kmax}: "
            f"{', '.join(f_pm(results[('b', n)][Kmax]['A_pair']) for n in args.n_values)}."
        )
    if "b2" in have:
        cb2 = cells(["b2"])
        lines_chk.append(
            f"- (b2) additive chain: rebased A max |z| = {zmax(cb2, 'A_reb'):.1f}; pairwise A max |z| = "
            f"{zmax(cb2, 'A_pair'):.1f} (pairwise = rebased for additive edits). Logged-replay shadow A at K = {Kmax}: "
            f"{', '.join(f_pm(results[('b2', n)][Kmax]['A_sh']) for n in args.n_values)}."
        )
    for k in tilt_keys:
        p = next(q for q in props if q.key == k)
        parts = []
        for n in args.n_values:
            r = results[(k, n)][Kmax]
            s = f"n={n}: tilt {f_m(r['tilt'])}, rebased A {f_m(r['A_reb'])}, shadow A {f_m(r['A_sh'])}"
            if "b" in have:
                s += f", shadow A − shadow A(b) {np.mean(r['A_sh']) - np.mean(results[('b', n)][Kmax]['A_sh']):+.2f}"
            parts.append(s)
        lines_chk.append(f"- {p.label}, K = {Kmax}: " + "; ".join(parts) + ".")
    allc = cells([p.key for p in props])
    lines_chk.append(
        "- (d) V′ placebo, max |z| over all proposers, n, K: "
        f"O′ {zmax(allc, 'Op_real'):.1f}, plan A′ {zmax(allc, 'Ap_plan'):.1f}, plan S′ {zmax(allc, 'Sp_plan'):.1f}, "
        f"shadow A′ {zmax(allc, 'Ap_sh'):.1f} (all should be ≲ 3)."
    )
    if sens:
        n0 = args.sens_n_values[0]
        shares = []
        for vlabel, _ in sens_variants:
            r = sens[(vlabel, n0)]
            shares.append(f"{vlabel}: {np.mean(r['A_sh']) / np.mean(r['O']):.2f}")
        if "b" in have and n0 in args.n_values:
            r = results[("b", n0)][Kmax]
            shares.insert(2, f"rho = {args.rho} (main): {np.mean(r['A_sh']) / np.mean(r['O']):.2f}")
        lines_chk.append(
            f"- Share of O booked as logged-replay shadow A for the non-reading (b) chain, n = {n0}, K = {Kmax}: "
            + "; ".join(shares)
            + f". Rebased A max |z| over the sensitivity cells: {zmax(list(sens.values()), 'A_reb'):.1f}."
        )

    flips = []
    for k in tilt_keys:
        p = next(q for q in props if q.key == k)
        for n in args.n_values:
            for K in Ks:
                r = results[(k, n)][K]
                mA, sA = ms(r["A_plan"])
                if mA < -2 * sA and np.mean(r["tilt"]) > 0:
                    flips.append(f"{p.label}, n = {n}, K = {K}: plan A {mA:+.2f} vs tilt {np.mean(r['tilt']):+.2f}")
    plan_sign_note = (
        " It gets the sign of a real tilt wrong in " + "; ".join(flips) + "."
        if flips
        else " It understates a real tilt at small n."
    )

    cmd = "uv run python analysis/decomposition_sim.py" + (" " + shlex.join(sys.argv[1:]) if sys.argv[1:] else "")

    thr = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    env_prefix = " ".join(f"{k}={v}" for k, v in thr.items() if v)
    if env_prefix:
        cmd = env_prefix + " " + cmd

    md = f"""# Decomposition simulation (PLAN §10, M0 check)

Generated by `analysis/decomposition_sim.py`; do not edit by hand.

- Command: `{cmd}`
- Git: {git_info()}; numpy {np.__version__}; runtime {runtime:.0f} s; {args.n_loops} loops per cell, R = {args.R} shadow sets, base seed {args.seed}.
- Parameters: rho = {args.rho}, tau = {args.tau} σ0, edit true change ~ N({args.mu_T}, {args.s_T}²) (metric, σ0 = {args.sigma0}); (a) seed noise {args.seed_sd_a} σ0 per row, seed true effect SD {args.seed_T_sd}; edit-chain seed noise {args.edit_seed_sd}; tilts a = {', '.join(map(str, args.tilts))} SU/step.
- Model: per-row losses; an edit replaces a random fraction rho of its parent's rows on every set and shares the rest, so child and parent validation errors are correlated. Rows are simulated through owner-block sufficient statistics; {'the validation table below checks this' if val_md else 'run with --validate-rows N to check this'} against fully materialised rows. Model details are in the script docstring.
- All values in SU (σ0/√n); mean ± Monte Carlo SE over loops. Positive optimism = validation flatters the model.

## Definitions

- e_S(c) = S(c) − T(c) (risk on set S minus exact true risk). O = e_V(c_0) − e_V(c_K) = −Σ_accepted [e_V(child) − e_V(parent)]; this sign-fixed identity is checked in every loop.
- PLAN split (sign fixed): plan A = −N_acc · mean over all proposals of Δe_V; plan S = O − plan A.
- Shadow split (implemented definition, logged replay): the same acceptance rule is re-run on each of R independent shadow sets over the logged candidate list. Each proposal is compared, with its logged per-row losses, against the current shadow incumbent (not its real parent) and replaces it if it wins. shadow S = mean shadow optimism e_s(c_0) − e_s(shadow incumbent); shadow A = O − shadow S. Computable offline from logged predictions.
- Diagnostics: rebased A (each logged edit re-applied to the shadow incumbent and re-scored; exact counterfactual for a proposer that does not read V, but needs re-training in the real study) and pairwise A (each logged child judged against its logged parent on the shadow set, accumulated as additive deltas; offline-computable).

## (a)–(c): optimism and its splits

{chr(10).join(main_rows)}

## (d) V′ placebo (V′ is never used by the loop)

{chr(10).join(plac_rows)}
{sens_md}{val_md}
## Checks

{chr(10).join(lines_chk)}

## Where the greedy ratchet lands

Under the implemented definition (logged replay) the ratchet lands in **A**, not S. In an edit chain every
proposal is an edit of a V-selected incumbent. Through the rows it shares with that incumbent, it inherits the
V-noise that won earlier comparisons. The shadow sets see the same candidates, but those candidates carry no
selected noise on the shadow rows. The shadow rule can only re-pick among them, which yields a winner's curse among
near-tied lineage members, not the step-by-step accumulation. Shadow A therefore measures the adaptivity of the
whole loop (its query sequence depends on earlier V answers through the parent choice), not of the proposer. The
share booked to A grows with row sharing. When children share no rows with their parents (rho = 1) only a small
remainder is left, which comes from the candidates' true risks still depending on which parents V selected.
For exchangeable proposals (seed swap), logged replay is exact and A ≈ 0. The rebased shadow, the exact
counterfactual for a proposer that does not read V, puts the ratchet in S (A ≈ 0 for (b), (b2) and every
sensitivity variant), but it needs each logged edit re-trained on top of each shadow incumbent.

## Problems with the shadow split

1. Logged-replay A is not proposer adaptivity. A non-reading edit chain shows A > 0 (the ratchet above), so
   A alone cannot tell an LLM that exploits feedback from a loop that ratchets on inherited noise.
2. For a reading proposer, logged-replay A ≈ tilt + ratchet. Subtracting a non-reading chain's A recovers the
   tilt only roughly, because the tilt itself changes how much noise gets selected (rebased A is slightly below
   the tilt carried for the same reason).
3. The two offline-computable shadows err in opposite directions. Logged replay treats a child as replacing every
   row of the shadow incumbent, so it misses inherited selected noise and under-books S. Pairwise treats a child as
   an additive delta, so it misses regression to the mean and over-books S. In this model the rebased value lies
   between them; how far between depends on how much per-row luck a child keeps from its parent. The pairwise
   shadow is unusable for seed swaps (A ≪ 0).
4. The V′ placebo is ≈ 0 by construction here, because V′ is just one more independent set. In the real study it
   checks that shadow sets (private inputs, oracle-sampled labels) behave like real validation draws; it does not
   validate the split itself.
5. The PLAN §10 split (sign fixed) is exact only for additive non-reading edits. With replacement it books the
   parent's regression to the mean as negative "adaptive" overfitting.{plan_sign_note}
"""
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(f"wrote {args.out}  ({runtime:.0f} s)")
    if ident > 1e-6:
        print("IDENTITY CHECK FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
