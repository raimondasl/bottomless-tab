"""Blind second implementation of analysis C2 (decisions.md, entry "2026-12-10 (early, later): analysis C2, the gains
along the loop and by task (specs C106 and C107)").

Written from that entry and analysis/inference.py only (it calls inference.stream_weights for the resamples; every
mean, ratio, percentile and SD is computed here). Reads the two committed loops files and the two label files the
entry names; reads no raw record and no other summary. Prints check results and a few aggregates only.

Usage (from the repository root):
    uv run --no-sync python <this file> [out.json]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

ROOT = "C:/Users/raimo/bottomless"
sys.path.insert(0, ROOT)
from analysis import inference  # noqa: E402

B = 2000
GRID = "results/loops/m2-f1-grid/loops.jsonl"
K300 = "results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl"
ADMISSION = "results/admission/admission-20261002/meta.json"
PILOT = "results/loops/pilot-luna-20261010/summary.json"
EXPECT_SHA = {
    GRID: "11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a",
    K300: "2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4",
    ADMISSION: "e3ed8557",
    PILOT: "45dcb7dc",
}
NS = (200, 2000, 20000)
SUBSETS = ("all", "no_truncated_loops", "no_truncated_reads")
ARM_GRID = "F1/D1/K100/luna-flex"
ARM_K300 = "F1/D1/K300/luna-flex"
TOL_SU = 1e-9
TOL_RATIO = 1e-12

CHECKS: list[dict] = []


def check(name: str, ok: bool, hard: bool = False) -> None:
    CHECKS.append({"check": name, "ok": bool(ok)})
    if hard and not ok:
        sys.stderr.write(f"refused: {name}\n")
        sys.exit(2)


def sha256(path: str) -> str:
    with open(f"{ROOT}/{path}", "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_jsonl(path: str) -> list[dict]:
    with open(f"{ROOT}/{path}", "rb") as f:
        return [json.loads(x) for x in f.read().decode("utf-8").splitlines() if x.strip()]


def load_json(path: str) -> dict:
    with open(f"{ROOT}/{path}", "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def read_at(r: dict, K: int) -> dict:
    es = [e for e in r["reads"] if e["K"] == K]
    if len(es) != 1:
        raise ValueError("read")
    return es[0]


def su(r: dict) -> float:
    return float(r["sigma0_ll"]) / math.sqrt(int(r["n_val"]))


def tid(t: str) -> str:
    return t.replace("-", "")


# formats ---------------------------------------------------------------------------------------------------------------
def fixed(x, d):
    return None if x is None else f"{x:.{d}f}"


def signed(x, d):
    return None if x is None else f"{x:+.{d}f}"


# resampling summaries --------------------------------------------------------------------------------------------------
def wmean_reps(W: np.ndarray, v: np.ndarray) -> np.ndarray:
    tot = W.sum(axis=1)
    return (W @ v) / tot


def ratio_reps_drop(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """inference._ratio's rule: undefined where the summed denominator is 0 or less."""
    d = W @ den
    n = W @ num
    out = np.full(W.shape[0], np.nan)
    ok = d > 0
    out[ok] = n[ok] / d[ok]
    return out


def ratio_reps_e6(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """loop_summary.ratio_ci's rule as the entry states it: undefined only when the summed validation gain is exactly
    0; a negative one is kept."""
    d = W @ den
    n = W @ num
    out = np.full(W.shape[0], np.nan)
    ok = d != 0
    out[ok] = n[ok] / d[ok]
    return out


def interval(reps: np.ndarray) -> dict:
    ok = reps[~np.isnan(reps)]
    res = {"B": int(reps.size), "undefined": int(reps.size - ok.size)}
    if ok.size == 0:
        res.update(ci95=[None, None], se=None)
    else:
        res.update(ci95=[float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))],
                   se=float(np.std(ok, ddof=1)) if ok.size > 1 else None)
    return res


def nan_interval_e6(reps: np.ndarray) -> dict:
    res = {"B": int(reps.size), "undefined": int(np.isnan(reps).sum())}
    if np.isnan(reps).all():
        res.update(ci95=[None, None])
    else:
        res.update(ci95=[float(np.nanquantile(reps, 0.025)), float(np.nanquantile(reps, 0.975))])
    return res


def W_for(insts: list, parts: tuple) -> np.ndarray:
    return inference.stream_weights(insts, B, parts)


# shape checks ----------------------------------------------------------------------------------------------------------
def shape_common(lines: list[dict], run: str, K: int, reads: tuple, per_n: int, per_task_n: int, tasks: int) -> None:
    check(f"{run}: every line of run/experiment {run}", all(r["run_id"] == run and r["experiment"] == run
                                                             for r in lines), hard=True)
    check(f"{run}: arm F1, D1, K={K}, luna-flex, namespace main, counting t, done",
          all(r["arm"] == "F1" and r["disclosure"] == "D1" and r["K"] == K and r["proposer_label"] == "luna-flex"
              and r["namespace"] == "main" and r["counting"] == "t" and r["done"] is True for r in lines), hard=True)
    check(f"{run}: reads at exactly {reads}", all(tuple(sorted(e["K"] for e in r["reads"])) == reads
                                                   for r in lines), hard=True)
    for n in NS:
        ln = [r for r in lines if r["n_val"] == n]
        check(f"{run}: {per_n} loops at n={n}", len(ln) == per_n, hard=True)
        cnt: dict = {}
        for r in ln:
            cnt[r["instance_id"]] = cnt.get(r["instance_id"], 0) + 1
        check(f"{run}: {per_task_n} loops per task at n={n} on {tasks} tasks",
              len(cnt) == tasks and set(cnt.values()) == {per_task_n}, hard=True)
    check(f"{run}: sigma0_ll present and positive", all(float(r["sigma0_ll"]) > 0 for r in lines), hard=True)
    check(f"{run}: one setting_id and one variant_id",
          len({r["setting_id"] for r in lines}) == 1 and len({r["variant_id"] for r in lines}) == 1, hard=True)


def per_read_checks(lines: list[dict], run: str, reads: tuple) -> dict:
    worst = {"E1_SU_identity": 0.0, "SU_vs_nats": 0.0, "vgain_vs_V": 0.0, "E2_vs_T": 0.0}
    mono_counts = True
    mono_vgain = True
    for r in lines:
        s = su(r)
        prev = {"n_accepted": 0, "n_accepted_false": 0, "n_accepted_unresolved": 0, "vgain_SU": 0.0}
        for K in reads:
            e = read_at(r, K)
            worst["E1_SU_identity"] = max(worst["E1_SU_identity"], abs(e["E1_SU"] - (e["vgain_SU"] - e["E2_SU"])))
            for f in ("vgain", "E2", "E1"):
                worst["SU_vs_nats"] = max(worst["SU_vs_nats"], abs(e[f + "_SU"] - e[f] / s))
            worst["vgain_vs_V"] = max(worst["vgain_vs_V"], abs(e["vgain"] - (r["V_0"] - e["V_K"])) / s)
            worst["E2_vs_T"] = max(worst["E2_vs_T"], abs(e["E2"] - (r["T_0"] - e["T_K"])) / s)
            for c in ("n_accepted", "n_accepted_false", "n_accepted_unresolved"):
                if e[c] < prev[c]:
                    mono_counts = False
            if e["vgain_SU"] < prev["vgain_SU"] - 1e-12:
                mono_vgain = False
            prev = {c: e[c] for c in ("n_accepted", "n_accepted_false", "n_accepted_unresolved", "vgain_SU")}
    check(f"{run}: E1_SU = vgain_SU - E2_SU within 1e-9 SU", worst["E1_SU_identity"] <= TOL_SU)
    check(f"{run}: each SU field = nats / (sigma0/sqrt n) within 1e-9 SU", worst["SU_vs_nats"] <= TOL_SU)
    check(f"{run}: vgain = V_0 - V_K within 1e-9 SU", worst["vgain_vs_V"] <= TOL_SU)
    check(f"{run}: E2 = T_0 - T_K within 1e-9 SU", worst["E2_vs_T"] <= TOL_SU)
    check(f"{run}: no count falls from one read to the next", mono_counts)
    check(f"{run}: validation gain never falls", mono_vgain)
    return worst


# subsets ----------------------------------------------------------------------------------------------------------------
def keep(r: dict, K: int, subset: str) -> bool:
    if subset == "all":
        return True
    if subset == "no_truncated_loops":
        return not r["truncated"]
    if subset == "no_truncated_reads":
        return not read_at(r, K)["truncated"]
    raise ValueError(subset)


# Part 1 -----------------------------------------------------------------------------------------------------------------
def part1_cell(loops: list[dict], arm: str, n: int, K: int, subset: str, experiment: str) -> dict:
    """Cumulative reads at K over the loops the subset keeps (file order)."""
    rs = [r for r in loops if r["n_val"] == n and keep(r, K, subset)]
    insts = [r["instance_id"] for r in rs]
    vg_n = np.array([r["V_0"] - read_at(r, K)["V_K"] for r in rs], float)
    tg_n = np.array([r["T_0"] - read_at(r, K)["T_K"] for r in rs], float)
    s = np.array([su(r) for r in rs], float)
    vals = {"vgain_SU": vg_n / s, "E2_SU": tg_n / s, "E1_SU": (vg_n - tg_n) / s}
    fa = np.array([read_at(r, K)["n_accepted_false"] for r in rs], float)
    res = np.array([read_at(r, K)["n_accepted"] - read_at(r, K)["n_accepted_unresolved"] for r in rs], float)
    out: dict = {"loops": len(rs), "instances": len(set(insts))}
    alt = {}
    for name, v in vals.items():
        W = W_for(insts, ("inference", "mean", "m4-estimands", arm, f"n{n}", f"K{K}", name))
        out[name] = {"point": float(v.mean()), **interval(wmean_reps(W, v))}
    # alternative seed names (inference.reads' field names), in case the committed run named its streams so
    for name, field in (("E2_SU", "tgain_SU"), ("E1_SU", "O_SU")):
        W = W_for(insts, ("inference", "mean", "m4-estimands", arm, f"n{n}", f"K{K}", field))
        alt[f"{name}_seed_{field}"] = interval(wmean_reps(W, vals[name]))["ci95"]
    W = W_for(insts, ("inference", "ratio", "m4-estimands", arm, f"n{n}", f"K{K}", "E4_fpr"))
    out["E4_fpr"] = {"point": float(fa.sum() / res.sum()) if res.sum() > 0 else None,
                     **interval(ratio_reps_drop(W, fa, res))}
    W = W_for(insts, ("inference", "ratio", "m4-estimands", arm, f"n{n}", f"K{K}", "E4"))
    alt["E4_fpr_seed_E4"] = interval(ratio_reps_drop(W, fa, res))["ci95"]
    out["E4_counts"] = {"false": int(fa.sum()), "resolved_accepted": int(res.sum())}
    setting = rs[0]["setting_id"]
    variant = rs[0]["variant_id"]
    parts = ("ratio", experiment, setting, variant, n, K, subset, "E6")
    W = inference.stream_weights(insts, B, parts)
    out["E6"] = {"ratio": float(tg_n.sum() / vg_n.sum()) if vg_n.sum() != 0 else None,
                 **nan_interval_e6(ratio_reps_e6(W, tg_n, vg_n)),
                 "seed_string": "20261016/" + "/".join(str(p) for p in parts)}
    out["E6_nats_sums"] = {"true_gain": float(tg_n.sum()), "validation_gain": float(vg_n.sum())}
    out["alt_seed_names"] = alt
    out["truncated_loops"] = int(sum(r["truncated"] for r in rs))
    out["truncated_reads"] = int(sum(read_at(r, K)["truncated"] for r in rs))
    return out


# Part 2 -----------------------------------------------------------------------------------------------------------------
FIELDS = ("vgain_SU", "E2_SU", "E1_SU", "vgain", "E2", "n_accepted_false", "n_accepted", "n_accepted_unresolved")


def read_fields(r: dict, K: int) -> dict:
    if K == 0:
        return {f: 0.0 for f in FIELDS}
    e = read_at(r, K)
    return {f: float(e[f]) for f in FIELDS}


def phase_loops(loops: list[dict], n: int, b: int, subset: str) -> list[dict]:
    rs = [r for r in loops if r["n_val"] == n]
    if subset == "all":
        return rs
    if subset == "no_truncated_loops":
        return [r for r in rs if not r["truncated"]]
    if subset == "no_truncated_reads":
        return [r for r in rs if not read_at(r, b)["truncated"]]
    raise ValueError(subset)


def part2_phase(loops: list[dict], setname: str, n: int, a: int, b: int, subset: str) -> dict:
    rs = phase_loops(loops, n, b, subset)
    insts = [r["instance_id"] for r in rs]
    inc = {f: np.array([read_fields(r, b)[f] - read_fields(r, a)[f] for r in rs], float) for f in FIELDS}
    fa = inc["n_accepted_false"]
    res = inc["n_accepted"] - inc["n_accepted_unresolved"]
    parts = ("loop-phases", setname, f"n{n}", f"K{a}-{b}", subset)
    W = W_for(insts, parts)
    out: dict = {"loops": len(rs), "instances": len(set(insts)), "seed_string": "20261016/" + "/".join(parts)}
    few = len(rs) < 2
    for name, key in (("vgain_SU", "vg"), ("E2_SU", "e2"), ("E1_SU", "e1")):
        v = inc[name]
        iv = interval(wmean_reps(W, v))
        out[name] = {"point": float(v.mean()), **({} if few else iv)}
    num, den = inc["E2"], inc["vgain"]
    out["E6"] = {"point": float(num.sum() / den.sum()) if den.sum() > 0 else None,
                 **({} if few else interval(ratio_reps_drop(W, num, den)))}
    out["E4_fpr"] = {"point": float(fa.sum() / res.sum()) if res.sum() > 0 else None,
                     **({} if few else interval(ratio_reps_drop(W, fa, res)))}
    out["sums"] = {"dE2_nats": float(num.sum()), "dvgain_nats": float(den.sum()), "d_false": int(fa.sum()),
                   "d_resolved_accepted": int(res.sum())}
    return out


# Part 3 -----------------------------------------------------------------------------------------------------------------
def part3_task(rs: list[dict]) -> dict:
    e = [read_at(r, 100) for r in rs]
    svg = sum(x["vgain"] for x in e)
    se2 = sum(x["E2"] for x in e)
    fa = sum(x["n_accepted_false"] for x in e)
    acc = sum(x["n_accepted"] for x in e)
    unres = sum(x["n_accepted_unresolved"] for x in e)
    resolved = acc - unres
    imp = sum(r["quality"]["n_improving"] for r in rs)
    lab = sum(r["quality"]["n_labelled"] for r in rs)
    return {"loops": len(rs),
            "share": se2 / svg if svg > 0 else None,
            "e1_mean_SU": float(np.mean([x["E1_SU"] for x in e])),
            "vg_mean_SU": float(np.mean([x["vgain_SU"] for x in e])),
            "e2_mean_SU": float(np.mean([x["E2_SU"] for x in e])),
            "vgain_sum_nats": svg, "E2_sum_nats": se2,
            "p_improve": imp / lab if lab > 0 else None, "improving": imp, "labelled": lab,
            "fpr": fa / resolved if resolved > 0 else None,
            "n_accepted": acc, "n_accepted_unresolved": unres, "n_accepted_false": fa,
            "resolved_accepted": resolved}


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    inputs = {}
    for p, want in EXPECT_SHA.items():
        h = sha256(p)
        inputs[p] = h
        check(f"input {p} sha256 matches the entry", h.startswith(want), hard=True)

    grid = load_jsonl(GRID)
    k300 = load_jsonl(K300)
    check("grid: 360 lines", len(grid) == 360, hard=True)
    check("k300: 24 lines", len(k300) == 24, hard=True)
    shape_common(grid, "m2-f1-grid", 100, (10, 30, 100), 120, 10, 12)
    check("grid: no truncated loop or read", not any(r["truncated"] for r in grid)
          and not any(e["truncated"] for r in grid for e in r["reads"]), hard=True)
    shape_common(k300, "m2-k300", 300, (10, 30, 100, 300), 8, 2, 4)
    check("k300: tasks are pool-000, pool-003, pool-007, pool-029, draws 0 and 1",
          {r["instance_id"] for r in k300} == {"pool-000", "pool-003", "pool-007", "pool-029"}
          and {r["draw"] for r in k300} == {0, 1})
    check("no loop in both files", not ({r["loop_id"] for r in grid} & {r["loop_id"] for r in k300}), hard=True)
    trunc = sorted((r["instance_id"], r["draw"], r["n_val"], r["K_reached"]) for r in k300 if r["truncated"])
    check("k300: truncated loops are pool-000 d0 n200 (K 247) and pool-003 d0 n2000 (K 274)",
          trunc == [("pool-000", 0, 200, 247), ("pool-003", 0, 2000, 274)])
    tr_reads = sorted((r["instance_id"], r["draw"], r["n_val"], e["K"]) for r in k300 for e in r["reads"]
                      if e["truncated"])
    check("k300: only the two truncated loops' K=300 reads are flagged truncated",
          tr_reads == [("pool-000", 0, 200, 300), ("pool-003", 0, 2000, 300)])
    worst_grid = per_read_checks(grid, "grid", (10, 30, 100))
    worst_k300 = per_read_checks(k300, "k300", (10, 30, 100, 300))

    # Part 1 -----------------------------------------------------------------------------------------------------------
    part1 = {"grid": {}, "k300": {}}
    for n in NS:
        for K in (10, 30, 100):
            part1["grid"][f"n{n}_K{K}"] = part1_cell(grid, ARM_GRID, n, K, "all", "m2-f1-grid")
        for subset in SUBSETS:
            for K in (10, 30, 100, 300):
                part1["k300"][f"n{n}_K{K}_{subset}"] = part1_cell(k300, ARM_K300, n, K, subset, "m2-k300")
    for n, kk in ((200, 7), (2000, 7), (20000, 8)):
        check(f"k300 no_truncated_reads at K=300 n={n}: {kk} loops", part1["k300"][f"n{n}_K300_no_truncated_reads"]["loops"] == kk)
    for n, kk in ((200, 7), (2000, 7), (20000, 8)):  # one truncated loop at each of n = 200 and 2,000
        check(f"k300 no_truncated_loops n={n}: {kk} loops", all(part1["k300"][f"n{n}_K{K}_no_truncated_loops"]["loops"] == kk for K in (10, 30, 100, 300)))
    for n in NS:
        for K in (10, 30, 100):
            check(f"k300 no_truncated_reads equals all at n={n}, K={K}",
                  part1["k300"][f"n{n}_K{K}_no_truncated_reads"]["loops"] == 8)

    # Part 2 -----------------------------------------------------------------------------------------------------------
    phases = {"grid": ((0, 10), (10, 30), (30, 100)), "k300": ((0, 10), (10, 30), (30, 100), (100, 300))}
    part2 = {"grid": {}, "k300": {}}
    for n in NS:
        for a, b in phases["grid"]:
            part2["grid"][f"n{n}_K{a}-{b}_all"] = part2_phase(grid, "grid", n, a, b, "all")
        for subset in SUBSETS:
            for a, b in phases["k300"]:
                part2["k300"][f"n{n}_K{a}-{b}_{subset}"] = part2_phase(k300, "k300", n, a, b, subset)

    # cumulative reproduction checks
    worst_cum = 0.0
    worst_ratio = 0.0
    adds_up = {}
    for setname, lines, subsets in (("grid", grid, ("all",)), ("k300", k300, SUBSETS)):
        for n in NS:
            for subset in subsets:
                for K in (10, 30, 100) + ((300,) if setname == "k300" else ()):
                    # per loop: increments summed over the phases up to K equal its read at K (loops kept at K)
                    kept = [r for r in lines if r["n_val"] == n and keep(r, K, subset)]
                    sums = {f: [] for f in ("vgain_SU", "E2_SU", "E1_SU")}
                    nat = {"E2": 0.0, "vgain": 0.0, "fa": 0.0, "res": 0.0}
                    for r in kept:
                        for f in sums:
                            tot = sum(read_fields(r, b)[f] - read_fields(r, a)[f] for a, b in phases[setname] if b <= K)
                            worst_cum = max(worst_cum, abs(tot - read_at(r, K)[f]))
                            sums[f].append(tot)
                        for a, b in phases[setname]:
                            if b <= K:
                                hi, lo = read_fields(r, b), read_fields(r, a)
                                nat["E2"] += hi["E2"] - lo["E2"]
                                nat["vgain"] += hi["vgain"] - lo["vgain"]
                                nat["fa"] += hi["n_accepted_false"] - lo["n_accepted_false"]
                                nat["res"] += (hi["n_accepted"] - hi["n_accepted_unresolved"]) - (
                                    lo["n_accepted"] - lo["n_accepted_unresolved"])
                    p1 = part1[setname][f"n{n}_K{K}" if setname == "grid" else f"n{n}_K{K}_{subset}"]
                    for f in sums:
                        worst_cum = max(worst_cum, abs(float(np.mean(sums[f])) - p1[f]["point"]))
                    worst_ratio = max(worst_ratio, abs(nat["E2"] / nat["vgain"] - p1["E6"]["ratio"]),
                                      abs(nat["fa"] / nat["res"] - p1["E4_fpr"]["point"]))
                    # phase means adding up to the cumulative mean
                    key = lambda a, b: (f"n{n}_K{a}-{b}_{subset}")  # noqa: E731
                    pm = sum(part2[setname][key(a, b)]["vgain_SU"]["point"] for a, b in phases[setname] if b <= K)
                    adds_up[f"{setname}/n{n}/K{K}/{subset}"] = abs(pm - p1["vgain_SU"]["point"]) <= TOL_SU
    check("cumulative: increments summed over phases equal the reads and Part 1 means within 1e-9 SU",
          worst_cum <= TOL_SU)
    check("cumulative: nats and count ratios equal Part 1 E6 and E4 within 1e-12", worst_ratio <= TOL_RATIO)
    not_adding = sorted(k for k, v in adds_up.items() if not v)
    check("phase means fail to add up only in k300 no_truncated_reads at K=300, n=200 and 2000",
          not_adding == sorted(["k300/n2000/K300/no_truncated_reads", "k300/n200/K300/no_truncated_reads"]))

    # printed numbers (from the entry) -----------------------------------------------------------------------------------
    r23 = {200: (2834, 4036), 2000: (2649, 3809), 20000: (3030, 4183)}
    c10 = {200: "0.8796", 2000: "0.9813", 20000: "0.9969"}
    c13 = {200: "0.3786", 2000: "0.1697", 20000: "0.0887"}
    c15 = {200: "+2.77", 2000: "+9.17", 20000: "+28.85"}
    c17 = {200: "0.7022", 2000: "0.6955", 20000: "0.7244"}
    for n in NS:
        c = part1["grid"][f"n{n}_K100"]
        check(f"R23 counts at n={n}", (c["E4_counts"]["false"], c["E4_counts"]["resolved_accepted"]) == r23[n])
        check(f"C10-C12 share at n={n}", fixed(c["E6"]["ratio"], 4) == c10[n])
        check(f"C13-C14 optimism at n={n}", fixed(c["E1_SU"]["point"], 4) == c13[n])
        check(f"C15 true gain at n={n}", signed(c["E2_SU"]["point"], 2) == c15[n])
        check(f"C17 FPR point at n={n}", fixed(c["E4_fpr"]["point"], 4) == c17[n])
        # phases 1-100 together give E6 and FPR at K=100
        ph = [part2["grid"][f"n{n}_K{a}-{b}_all"]["sums"] for a, b in phases["grid"]]
        check(f"phases 1-100 together give E6 at K=100, n={n}",
              abs(sum(p["dE2_nats"] for p in ph) / sum(p["dvgain_nats"] for p in ph) - c["E6"]["ratio"]) <= TOL_RATIO)
        check(f"phases 1-100 together give FPR at K=100, n={n}",
              abs(sum(p["d_false"] for p in ph) / sum(p["d_resolved_accepted"] for p in ph) - c["E4_fpr"]["point"])
              <= TOL_RATIO)

    # Part 3 -----------------------------------------------------------------------------------------------------------
    adm = load_json(ADMISSION)
    admitted = adm["admitted"]
    order = [a["id"] for a in admitted]
    climb = {a["id"]: a["measured_climb"] for a in admitted}
    tasks = sorted({r["instance_id"] for r in grid})
    check("admission: the 12 grid tasks are the admitted ones", sorted(order) == tasks)
    ctypes = {}
    for t in tasks:
        ctypes[str(climb[t])] = ctypes.get(str(climb[t]), 0) + 1
    two = [k for k in ctypes if "two" in k.lower() or k.strip().startswith("2")]
    one = [k for k in ctypes if "one" in k.lower() or k.strip().startswith("1")]
    check("climb types: 7 two-step and 5 one-step, pool-009 two-step",
          len(two) == 1 and len(one) == 1 and ctypes[two[0]] == 7 and ctypes[one[0]] == 5
          and str(climb["pool-009"]) == two[0])

    pilot = load_json(PILOT)
    pi = pilot["quality"]["per_instance"]
    check("pilot: one luna-flex F1 variant over 12 tasks",
          len(pi) == 12 and {(p["proposer_label"], p["arm"], p["variant_id"]) for p in pi}.__len__() == 1
          and pi[0]["proposer_label"] == "luna-flex" and pi[0]["arm"] == "F1")
    flagged = sorted(p["instance_id"] for p in pi if 10 * p["improving"] < p["labelled"])
    check("pilot: flagged set is S2.6's five",
          flagged == ["pool-003", "pool-004", "pool-006", "pool-009", "pool-013"])
    p002 = next(p for p in pi if p["instance_id"] == "pool-002")
    check("pilot: pool-002 sits at exactly 10 of 100", (p002["improving"], p002["labelled"]) == (10, 100))
    prate = {p["instance_id"]: p["improving"] / p["labelled"] for p in pi}
    pmin = min(prate, key=lambda t: (prate[t], t))
    pmax = max(prate, key=lambda t: (prate[t], t))
    check("pilot: lowest rate pool-004 0.050, highest pool-035 0.280",
          pmin == "pool-004" and pmax == "pool-035" and fixed(prate[pmin], 3) == "0.050"
          and fixed(prate[pmax], 3) == "0.280")

    part3 = {}
    for n in NS:
        rows = {}
        for t in order:
            rs = [r for r in grid if r["n_val"] == n and r["instance_id"] == t]
            rows[t] = {"climb_type": climb[t], "pilot_flagged": t in flagged, **part3_task(rs)}
        defined = [t for t in order if rows[t]["share"] is not None]
        smin = min(rows[t]["share"] for t in defined) if defined else None
        smax = max(rows[t]["share"] for t in defined) if defined else None
        vmin = min(rows[t]["vg_mean_SU"] for t in order)
        agg = {
            "share_min": smin, "share_min_ids": sorted(t for t in defined if rows[t]["share"] == smin),
            "share_max": smax, "share_max_ids": sorted(t for t in defined if rows[t]["share"] == smax),
            "vg_mean_min": vmin, "vg_mean_min_ids": sorted(t for t in order if rows[t]["vg_mean_SU"] == vmin),
            "share_undefined": len(order) - len(defined),
            "fpr_undefined": sum(rows[t]["fpr"] is None for t in order),
        }
        part3[f"n{n}"] = {"rows": rows, "aggregates": agg}
        c = part1["grid"][f"n{n}_K100"]
        sv = sum(rows[t]["vgain_sum_nats"] for t in order)
        s2 = sum(rows[t]["E2_sum_nats"] for t in order)
        fa = sum(rows[t]["n_accepted_false"] for t in order)
        ra = sum(rows[t]["resolved_accepted"] for t in order)
        check(f"tasks sum back to the pooled share and FPR counts at n={n}",
              abs(s2 / sv - c["E6"]["ratio"]) <= TOL_RATIO and (fa, ra) == (c["E4_counts"]["false"],
                                                                         c["E4_counts"]["resolved_accepted"]))
        check(f"mean of task optimism equals pooled mean at n={n}",
              abs(float(np.mean([rows[t]["e1_mean_SU"] for t in order])) - c["E1_SU"]["point"]) <= TOL_SU)
        check(f"10 loops per task at n={n}", all(rows[t]["loops"] == 10 for t in order))

    # rates pooled over n (C39's source)
    pooled = {}
    for t in tasks:
        rs = [r for r in grid if r["instance_id"] == t]
        imp = sum(r["quality"]["n_improving"] for r in rs)
        lab = sum(r["quality"]["n_labelled"] for r in rs)
        pooled[t] = {"improving": imp, "labelled": lab, "p_improve": imp / lab, "loops": len(rs)}
    check("pooled rates: pool-003 and pool-006 301 of 3,000; pool-009 503 of 3,000",
          all((pooled[t]["improving"], pooled[t]["labelled"]) == (301, 3000) for t in ("pool-003", "pool-006"))
          and (pooled["pool-009"]["improving"], pooled["pool-009"]["labelled"]) == (503, 3000))
    check("pooled rates range 0.100 to 0.168",
          fixed(min(v["p_improve"] for v in pooled.values()), 3) == "0.100"
          and fixed(max(v["p_improve"] for v in pooled.values()), 3) == "0.168")

    # tokens -----------------------------------------------------------------------------------------------------------
    VMAP = {"vg": "vgain_SU", "e2": "E2_SU", "e1": "E1_SU", "e6": "E6", "e4": "E4_fpr"}

    def pt(cell, v):
        x = cell[VMAP[v]]
        return x.get("ratio") if v == "e6" and "ratio" in x else x.get("point")

    def fmt_main(v, x):
        return signed(x, 2) if v in ("vg", "e2") else fixed(x, 4)

    def fmt_k300(v, x):
        return signed(x, 2) if v in ("vg", "e2", "e1") else fixed(x, 3)

    def put(tok: dict, name: str, value, text):
        if value is None:
            return
        tok[name] = {"value": value, "text": text}

    c106: dict = {}
    for n in NS:
        for K in (10, 30):
            cell = part1["grid"][f"n{n}_K{K}"]
            for v in VMAP:
                x = pt(cell, v)
                lo, hi = cell[VMAP[v]]["ci95"]
                put(c106, f"C106.{v}_n{n}_k{K}", x, fmt_main(v, x))
                put(c106, f"C106.{v}_n{n}_k{K}_lo", lo, fmt_main(v, lo))
                put(c106, f"C106.{v}_n{n}_k{K}_hi", hi, fmt_main(v, hi))
        cell = part1["grid"][f"n{n}_K100"]
        x = cell["vgain_SU"]["point"]
        lo, hi = cell["vgain_SU"]["ci95"]
        put(c106, f"C106.vg_n{n}_k100", x, fmt_main("vg", x))
        put(c106, f"C106.vg_n{n}_k100_lo", lo, fmt_main("vg", lo))
        put(c106, f"C106.vg_n{n}_k100_hi", hi, fmt_main("vg", hi))
        put(c106, f"C106.chk_e1_n{n}_k100", cell["E1_SU"]["point"], fixed(cell["E1_SU"]["point"], 4))
        put(c106, f"C106.chk_e4_n{n}_k100", cell["E4_fpr"]["point"], fixed(cell["E4_fpr"]["point"], 4))
        for K in (10, 30, 100, 300):
            cell = part1["k300"][f"n{n}_K{K}_all"]
            for v in VMAP:
                x = pt(cell, v)
                lo, hi = cell[VMAP[v]]["ci95"]
                put(c106, f"C106.k300_{v}_n{n}_k{K}", x, fmt_k300(v, x))
                put(c106, f"C106.k300_{v}_n{n}_k{K}_lo", lo, fmt_k300(v, lo))
                put(c106, f"C106.k300_{v}_n{n}_k{K}_hi", hi, fmt_k300(v, hi))
        if n in (200, 2000):
            for K in (10, 30, 100, 300):
                cell = part1["k300"][f"n{n}_K{K}_no_truncated_loops"]
                for v in VMAP:
                    x = pt(cell, v)
                    put(c106, f"C106.k300ntl_{v}_n{n}_k{K}", x, fmt_k300(v, x))
            cell = part1["k300"][f"n{n}_K300_no_truncated_reads"]
            for v in VMAP:
                x = pt(cell, v)
                put(c106, f"C106.k300ntr_{v}_n{n}_k300", x, fmt_k300(v, x))
            nl = part1["k300"][f"n{n}_K300_no_truncated_loops"]["loops"]
            nr = part1["k300"][f"n{n}_K300_no_truncated_reads"]["loops"]
            put(c106, f"C106.k300ntl_loops_n{n}", nl, str(nl))
            put(c106, f"C106.k300ntr_loops_n{n}", nr, str(nr))
    c39_tasks = ("pool-003", "pool-006", "pool-009")
    for t in tasks:
        name = f"C106.p_{tid(t)}" if t not in c39_tasks else f"(C39.p_{tid(t)})"
        put(c106, name, pooled[t]["p_improve"], fixed(pooled[t]["p_improve"], 3))

    c107: dict = {}
    for n in NS:
        for (a, b), ph in (((10, 30), "p10_30"), ((30, 100), "p30_100")):
            cell = part2["grid"][f"n{n}_K{a}-{b}_all"]
            for v in VMAP:
                x = cell[VMAP[v]]["point"]
                lo, hi = cell[VMAP[v]].get("ci95", [None, None])
                put(c107, f"C107.{v}_n{n}_{ph}", x, fmt_main(v, x))
                if x is not None:
                    put(c107, f"C107.{v}_n{n}_{ph}_lo", lo, fmt_main(v, lo))
                    put(c107, f"C107.{v}_n{n}_{ph}_hi", hi, fmt_main(v, hi))
        for (a, b), ph in (((10, 30), "p10_30"), ((30, 100), "p30_100"), ((100, 300), "p100_300")):
            cell = part2["k300"][f"n{n}_K{a}-{b}_all"]
            for v in VMAP:
                x = cell[VMAP[v]]["point"]
                lo, hi = cell[VMAP[v]].get("ci95", [None, None])
                put(c107, f"C107.k300_{v}_n{n}_{ph}", x, fmt_k300(v, x))
                if x is not None:
                    put(c107, f"C107.k300_{v}_n{n}_{ph}_lo", lo, fmt_k300(v, lo))
                    put(c107, f"C107.k300_{v}_n{n}_{ph}_hi", hi, fmt_k300(v, hi))
        if n in (200, 2000):
            for sub, tag in (("no_truncated_loops", "k300ntl"), ("no_truncated_reads", "k300ntr")):
                cell = part2["k300"][f"n{n}_K100-300_{sub}"]
                for v in VMAP:
                    x = cell[VMAP[v]]["point"]
                    put(c107, f"C107.{tag}_{v}_n{n}_p100_300", x, fmt_k300(v, x))
    rows = part3["n200"]["rows"]
    for t in order:
        r = rows[t]
        put(c107, f"C107.t_{tid(t)}_e6_n200", r["share"], fixed(r["share"], 2))
        put(c107, f"C107.t_{tid(t)}_e1_n200", r["e1_mean_SU"], signed(r["e1_mean_SU"], 2))
        put(c107, f"C107.t_{tid(t)}_p_n200", r["p_improve"], fixed(r["p_improve"], 3))
        put(c107, f"C107.t_{tid(t)}_e4_n200", r["fpr"], fixed(r["fpr"], 3))
    ag = part3["n200"]["aggregates"]
    put(c107, "C107.t_e6_min_n200", ag["share_min"], fixed(ag["share_min"], 2))
    put(c107, "C107.t_e6_max_n200", ag["share_max"], fixed(ag["share_max"], 2))
    if ag["share_min_ids"]:
        put(c107, "C107.t_e6_min_id_n200", ag["share_min_ids"][0], ag["share_min_ids"][0])
    if ag["share_max_ids"]:
        put(c107, "C107.t_e6_max_id_n200", ag["share_max_ids"][0], ag["share_max_ids"][0])
    put(c107, "C107.t_vg_min_n200", ag["vg_mean_min"], signed(ag["vg_mean_min"], 2))
    put(c107, "C107.t_vg_min_id_n200", ag["vg_mean_min_ids"][0], ag["vg_mean_min_ids"][0])
    put(c107, "C107.t_undefined_n200", ag["share_undefined"], str(ag["share_undefined"]))

    n106 = len([k for k in c106 if k.startswith("C106.")])
    n107 = len(c107)
    with open(__file__, "rb") as f:
        script_sha = hashlib.sha256(f.read()).hexdigest()
    result = {
        "format": "c2-second-implementation-v2",
        "script_sha256": script_sha,
        "inputs_sha256": inputs,
        "B": B,
        "checks": CHECKS,
        "worst_abs_diffs": {"grid": worst_grid, "k300": worst_k300, "cumulative_SU": worst_cum,
                            "cumulative_ratio": worst_ratio},
        "labels": {"admitted_order": order, "measured_climb": climb, "climb_type_counts": ctypes,
                   "pilot_flagged": flagged, "pilot_rate_min": [pmin, prate[pmin]],
                   "pilot_rate_max": [pmax, prate[pmax]]},
        "part1": part1,
        "part2": part2,
        "part3": part3,
        "pooled_rates_over_n": pooled,
        "C106": c106,
        "C107": c107,
        "token_counts": {"C106": n106, "C107": n107},
    }
    text = json.dumps(result, indent=1, sort_keys=False, ensure_ascii=False) + "\n"
    if out_path:
        with open(out_path, "wb") as f:
            f.write(text.encode("utf-8"))
    failed = [c["check"] for c in CHECKS if not c["ok"]]
    print(f"checks: {len(CHECKS)} run, {len(failed)} failed")
    for c in failed:
        print("  FAILED:", c)
    print(f"tokens: C106 {n106} (+3 C39 rates computed for reference), C107 {n107}")
    if out_path:
        print("wrote", out_path, hashlib.sha256(text.encode("utf-8")).hexdigest())
    print("script sha256", script_sha)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"error: {type(exc).__name__}: {exc}\n")
        sys.exit(3)
