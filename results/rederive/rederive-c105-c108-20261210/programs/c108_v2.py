"""C108 blind second implementation (arXiv review 2026-12-09/10).

Recomputes, from the luna F1 grid's raw per-proposal records (results/raw/loops/m2-f1-grid/loops/*/proposals.jsonl)
and the committed per-loop file results/loops/m2-f1-grid/loops.jsonl, the 11 C108 values:
  - edits greedy acceptance kept on the main grid, pooled (valid, a > 0, accepted);
  - the would-accept set (valid, a > 0, would_accept true), pooled and per n;
  - the cap-blocked would-accept proposals per n (valid, accept_blocked == "predict_headroom", would_accept true);
  - greedy's FPR on the would-accept set at n = 200, P(label false | edit), resolved labels only, and its 95%
    percentile interval from the written joint two-stage cluster bootstrap (docs/g3-interface.md 6.1-6.2; cells
    (instance_id, namespace, draw) of every evaluated loop, sorted; seed parts bootstrap/scm/joint; B = 2000).
Definitions: supp S4.2 (prediction-time cap), S8.1 (FPR = P(dT <= delta | accepted)), PREREG.md:836-840 (edit set:
a valid proposal after index 0 of an F1 loop whose flag is true), harness/loop.py and harness/records.py (fields).
Never prints a record; prints aggregates only. Does not read any producing script or result summary.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("C:/Users/raimo/bottomless")
RAW = ROOT / "results/raw/loops/m2-f1-grid/loops"
LJ = ROOT / "results/loops/m2-f1-grid/loops.jsonl"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else None
B = 2000
MINUS = chr(0x2212)


def fixed(x: float, n: int) -> str:
    mag = format(abs(x), f".{n}f")
    return (MINUS + mag) if (x < 0 and any(c in "123456789" for c in mag)) else mag


def commas(x: int) -> str:
    return format(int(x), ",")


# ---- A. the committed per-loop file -------------------------------------------------------------------------------
lj = [json.loads(line) for line in LJ.read_text(encoding="utf-8").splitlines() if line.strip()]
scope = Counter((r.get("arm"), r.get("proposer_kind"), r.get("disclosure"), r.get("K"), r.get("model_requested"),
                 r.get("proposer_label"), r.get("done")) for r in lj)
print("loops.jsonl lines:", len(lj))
print("loops.jsonl scope (arm, kind, disclosure, K, model, label, done):", dict(scope))
lj_by_id = {r["loop_id"]: r for r in lj}
lj_hb_wa = defaultdict(int)
lj_hb = defaultdict(int)
lj_loops_n = Counter()
for r in lj:
    n = int(r["n_val"])
    lj_loops_n[n] += 1
    lj_hb_wa[n] += int(r["failures"]["headroom_blocked_would_accept"])
    lj_hb[n] += int(r["failures"]["headroom_blocked"])
print("loops.jsonl loops per n:", dict(sorted(lj_loops_n.items())))
print("loops.jsonl headroom_blocked per n:", dict(sorted(lj_hb.items())), "total", sum(lj_hb.values()))
print("loops.jsonl headroom_blocked_would_accept per n:", dict(sorted(lj_hb_wa.items())), "total",
      sum(lj_hb_wa.values()))

# ---- B. the raw per-proposal records ------------------------------------------------------------------------------
folders = sorted(p for p in RAW.iterdir() if p.is_dir())
print("raw loop folders:", len(folders), "| in loops.jsonl:", sum(p.name in lj_by_id for p in folders))

cnt = defaultdict(Counter)          # n -> counter of categories
wa_edits = []                       # (n, cell_key, resolved, label_false)
acc_edits = []
evaluated_loops = []                # (instance_id, namespace, draw, n)
per_loop_mismatch = 0
dup_a_loops = 0
label_status_vals = Counter()
label_rows_vals = Counter()
label_none_wa = 0
dv_nonpos_wa = 0
dv_missing_wa = 0
loop_done = Counter()
spec_scope = Counter()
for p in folders:
    spec = json.loads((p / "spec.json").read_text(encoding="utf-8"))
    lp = json.loads((p / "loop.json").read_text(encoding="utf-8"))
    lr = lj_by_id[p.name]
    loop_done[(lp.get("done"), lp.get("truncated"))] += 1
    inst, ns, draw, n = lr["instance_id"], lr["namespace"], int(lr["draw"]), int(lr["n_val"])
    # scope from spec.json where the keys exist (cross-check of loops.jsonl)
    spec_scope[(spec.get("arm"), spec.get("disclosure"), spec.get("K"), spec.get("instance_id") == inst,
                spec.get("n_val") == n, spec.get("draw") == draw)] += 1
    evaluated_loops.append((inst, ns, draw, n))
    recs = {}
    seen = Counter()
    for line in (p / "proposals.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seen[r["a"]] += 1
        recs[r["a"]] = r  # last record of an attempt wins (there should be one)
    if any(v > 1 for v in seen.values()):
        dup_a_loops += 1
    hb_wa_loop = 0
    for a, r in recs.items():
        c = cnt[n]
        c["records"] += 1
        if a == 0:
            c["index0"] += 1
            continue
        if r["status"] != "valid":
            c["failed"] += 1
            continue
        c["valid"] += 1
        wa = r["would_accept"] is True
        acc = r["accepted"] is True
        blk = r["accept_blocked"] == "predict_headroom"
        if r["accept_blocked"] not in (None, "predict_headroom"):
            c["other_block_value"] += 1
        c["accepted"] += acc
        c["would_accept"] += wa
        c["blocked"] += blk
        c["blocked_wa"] += blk and wa
        c["acc_not_wa"] += acc and not wa
        c["wa_not_acc_not_blk"] += wa and not acc and not blk
        c["acc_and_blk"] += acc and blk
        hb_wa_loop += blk and wa
        if wa:
            ls = r.get("label_status")
            label_status_vals[ls] += 1
            label_rows_vals[r.get("label_rows")] += 1
            lab = r.get("label")
            resolved = (ls != "unresolved") and (lab is not None)
            if lab is None:
                label_none_wa += 1
            dv = r.get("dV")
            if dv is None:
                dv_missing_wa += 1
            elif not dv > 0:
                dv_nonpos_wa += 1
            wa_edits.append((n, (inst, ns, draw), resolved, (lab is not True), acc))
    if hb_wa_loop != int(lr["failures"]["headroom_blocked_would_accept"]):
        per_loop_mismatch += 1

print("loop.json (done, truncated):", dict(loop_done))
print("spec scope (arm, disclosure, K, inst ok, n ok, draw ok):", dict(spec_scope))
print("loops with a repeated attempt index:", dup_a_loops)
for n in sorted(cnt):
    print(f"n={n}:", dict(cnt[n]))
print("per-loop raw blocked-would-accept vs loops.jsonl mismatches:", per_loop_mismatch)
print("would-accept label_status values:", dict(label_status_vals))
print("would-accept label_rows values:", dict(label_rows_vals))
print("would-accept with label null:", label_none_wa, "| dV missing:", dv_missing_wa, "| dV not > 0:", dv_nonpos_wa)

ns_all = sorted(cnt)
acc_pooled = sum(cnt[n]["accepted"] for n in ns_all)
wa_pooled = sum(cnt[n]["would_accept"] for n in ns_all)
values = {
    "C108.grid_accepted": acc_pooled,
    "C108.wa_edits_pooled": wa_pooled,
    "C108.wa_edits_n200": cnt[200]["would_accept"],
    "C108.wa_edits_n2000": cnt[2000]["would_accept"],
    "C108.wa_edits_n20000": cnt[20000]["would_accept"],
    "C108.cap_wa_n200": cnt[200]["blocked_wa"],
    "C108.cap_wa_n2000": cnt[2000]["blocked_wa"],
    "C108.cap_wa_n20000": cnt[20000]["blocked_wa"],
}
print("cross-check raw blocked_wa per n == loops.jsonl:",
      all(cnt[n]["blocked_wa"] == lj_hb_wa[n] for n in ns_all))
print("cross-check accepted + blocked_wa == would_accept per n:",
      {n: cnt[n]["accepted"] + cnt[n]["blocked_wa"] == cnt[n]["would_accept"] for n in ns_all})

# ---- C. greedy's FPR on the would-accept set, and the joint bootstrap ---------------------------------------------
cells = sorted({(i, s, d) for (i, s, d, _n) in evaluated_loops}, key=lambda c: (c[0], c[1], c[2]))
cell_ix = {c: j for j, c in enumerate(cells)}
groups: list[list[int]] = []
gpos: dict[str, int] = {}
for j, (inst, _s, _d) in enumerate(cells):
    if inst not in gpos:
        gpos[inst] = len(groups)
        groups.append([])
    groups[gpos[inst]].append(j)
U, I = len(cells), len(groups)
print("cells:", U, "instances:", I, "cells per instance:", sorted(Counter(len(g) for g in groups).items()))

seed = [20261016] + [zlib.crc32(str(p).encode("utf-8")) for p in ("bootstrap", "scm", "joint")]
G = np.random.default_rng(np.random.SeedSequence(seed))
W = np.zeros((B, U), dtype=np.int64)
for b in range(B):
    order = [0] if I == 1 else G.integers(0, I, I)
    for gi in order:
        grp = groups[int(gi)]
        s = len(grp)
        for j in G.integers(0, s, s):
            W[b, grp[int(j)]] += 1
hashes = {
    "int64_C": hashlib.sha256(np.ascontiguousarray(W, dtype="<i8").tobytes()).hexdigest(),
    "int32_C": hashlib.sha256(np.ascontiguousarray(W, dtype="<i4").tobytes()).hexdigest(),
    "float64_C": hashlib.sha256(np.ascontiguousarray(W, dtype="<f8").tobytes()).hexdigest(),
    "json_list": hashlib.sha256(json.dumps(W.tolist()).encode("utf-8")).hexdigest(),
    "json_list_compact": hashlib.sha256(json.dumps(W.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
}
PIN = "90e5e8fc3a9fde92de0b0d712d137402f448fd6b803a37b5060dd48b51bf8d8d"  # rederive-h285-w13 gates meta, scm/GW
print("W sha256 candidates matching the earlier re-derivation's pin:", [k for k, v in hashes.items() if v == PIN])


def fpr_point_and_ci(edits, n_val):
    sel = [e for e in edits if e[0] == n_val and e[2]]
    tot = np.zeros(U)
    fal = np.zeros(U)
    for (_n, ck, _res, false, _acc) in sel:
        tot[cell_ix[ck]] += 1
        fal[cell_ix[ck]] += false
    point = fal.sum() / tot.sum()
    den = W @ tot
    num = W @ fal
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    kept = reps[np.isfinite(reps)]
    q = (1 - 0.95) / 2
    lo, hi = float(np.quantile(kept, q)), float(np.quantile(kept, 1 - q))
    return dict(edits_resolved=len(sel), false=int(fal.sum()), point=float(point), lo=lo, hi=hi,
                undefined=int(B - kept.size))


wa_unres = sum(1 for e in wa_edits if not e[2])
print("would-accept edits unresolved:", wa_unres)
r200 = fpr_point_and_ci(wa_edits, 200)
print("greedy FPR on the would-accept set, n=200:", r200)
for n in (2000, 20000):
    print(f"greedy FPR on the would-accept set, n={n} (context):", fpr_point_and_ci(wa_edits, n))
acc_only = [e for e in wa_edits if e[4]]
print("greedy FPR on the accepted set, n=200 (context):", fpr_point_and_ci(acc_only, 200))
values["C108.wa_fpr_n200"] = r200["point"]
values["C108.wa_fpr_n200_lo"] = r200["lo"]
values["C108.wa_fpr_n200_hi"] = r200["hi"]

# own-seed check (rule B): a second generator, the same scheme
G2 = np.random.default_rng(20261210)
W2 = np.zeros((B, U), dtype=np.int64)
for b in range(B):
    order = G2.integers(0, I, I)
    for gi in order:
        grp = groups[int(gi)]
        for j in G2.integers(0, len(grp), len(grp)):
            W2[b, grp[int(j)]] += 1
W_save = W
W = W2
r200_own = fpr_point_and_ci(wa_edits, 200)
W = W_save
print("own-seed interval (rule B check), n=200:", {k: r200_own[k] for k in ("lo", "hi", "undefined")})

fmts = {k: ("int_commas" if not k.startswith("C108.wa_fpr") else "fixed:4") for k in values}
printed = {k: (commas(v) if fmts[k] == "int_commas" else fixed(v, 4)) for k, v in values.items()}
print("VALUES:")
for k in values:
    print(f"  {k}: {values[k]!r} -> {printed[k]}")
if OUT:
    OUT.write_text(json.dumps({"values": values, "printed": printed, "own_seed_ci": r200_own,
                               "W_hash_match": [k for k, v in hashes.items() if v == PIN]}, indent=1) + "\n",
                   encoding="utf-8", newline="\n")
