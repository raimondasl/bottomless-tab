"""The V′ placebo's oddity, checked on the host with the oracle (exploratory; not pre-registered).

G1's verification (`results/decisions.md`, 2026-10-14 (night), reading 6) found the V′ placebo positive in every arm
and traced it to the V′ sets themselves: the starter did badly on the first 200 V′ rows of several pilot draws, and
rows 0-199 were the starter's worst block of 100 in 3 of 8 draws. The researcher approved this check on 2026-10-14
(late night, decision 4). It separates the two possible sources of a starter's excess loss on a block of V′ rows:

- *hard inputs*: the x's of the block are ones on which even the starter's expected loss is high; and
- *unlucky labels*: the y's sampled at those x's were unlikely under the starter's model.

For a binary instance the starter's per-row loss ℓ_i = −log p̂(y_i | x_i) and the label y_i give its predicted
probability p̂_i = P̂(y = 1 | x_i) exactly. The oracle gives the true P_i = P(y = 1 | x_i). Then

    expected loss at x_i:        E_i = −P_i log p̂_i − (1 − P_i) log(1 − p̂_i)
    excess on a block B:         mean_B(ℓ) − T_0 = [mean_B(ℓ) − mean_B(E)] + [mean_B(E) − T_0]
                                                     (unlucky labels)         (hard inputs)

with T_0 the starter's exact risk (`loop.json`). Every term is reported in SU, σ0 / √n with n = 200 (the block size),
as the placebo is. The script reads only the n = 20,000 starter's stored V′ losses (its first 200 rows are the
n = 200 starter's, which it checks) and regenerates the V′ rows from the master key on the host. The key never enters
a container and is never printed (only its fingerprint is checked).

    uv run python analysis/vprime_check.py --run-id vprime-20261014 [--loops-run pilot-luna-20261010]

Writes `results/vprime/<run_id>/blocks.csv` (one row per draw and block of 200 V′ rows), `summary.md` and
`meta.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RAW_LOOPS = REPO / "results" / "raw" / "loops"
OUT_ROOT = REPO / "results" / "vprime"
BLOCK = 200
PILOT_DRAWS = [("pool-000", 0), ("pool-000", 1), ("pool-003", 0), ("pool-003", 1),
               ("pool-007", 0), ("pool-007", 1), ("pool-029", 0), ("pool-029", 1)]
FLAGGED = {("pool-000", 0), ("pool-000", 1), ("pool-003", 0)}  # block 0 the starter's worst (G1 verification)
P_CLIP = 1e-15


def reconstruct_p1(ll: np.ndarray, y: np.ndarray) -> np.ndarray:
    """P̂(y = 1 | x) from a binary row's log-loss and its label."""
    p_obs = np.exp(-np.asarray(ll, dtype=np.float64))
    return np.where(np.asarray(y) == 1, p_obs, 1.0 - p_obs)


def expected_loss(p1_hat: np.ndarray, p1_true: np.ndarray) -> np.ndarray:
    """The model's expected log-loss at each x under the true P(y = 1 | x)."""
    q = np.clip(p1_hat, P_CLIP, 1.0 - P_CLIP)
    return -(p1_true * np.log(q) + (1.0 - p1_true) * np.log(1.0 - q))


def blocks(ll: np.ndarray, e: np.ndarray, t0: float, su: float, size: int = BLOCK) -> list[dict]:
    """Per block of ``size`` rows: the excess in SU and its two parts (labels, inputs)."""
    out = []
    for b in range(len(ll) // size):
        s = slice(b * size, (b + 1) * size)
        m_ll, m_e = float(np.mean(ll[s])), float(np.mean(e[s]))
        out.append({"block": b, "excess_su": (m_ll - t0) / su, "labels_su": (m_ll - m_e) / su,
                    "inputs_su": (m_e - t0) / su})
    return out


def rank_desc(values: list[float], i: int) -> int:
    """0 for the largest value."""
    return sorted(range(len(values)), key=lambda j: -values[j]).index(i)


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main(argv: list[str] | None = None) -> int:
    from bottomless import draws, oracle, seeds
    from bottomless.scm import Instance

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops-run", default="pilot-luna-20261010")
    a = ap.parse_args(argv)

    key = seeds.load_master_key()
    if seeds.fingerprint(key) != seeds.MASTER_KEY_FINGERPRINT:
        raise SystemExit("refused: the master key's fingerprint is not the study's")
    started = datetime.now(timezone.utc).isoformat()
    rows, draw_meta = [], []
    for inst_id, d in PILOT_DRAWS:
        inst = Instance.from_card(json.loads((REPO / "instances" / f"{inst_id}.json").read_text(encoding="utf-8")))
        if inst.n_classes != 2:
            raise SystemExit(f"refused: {inst_id} is not binary")
        loop = RAW_LOOPS / a.loops_run / "loops" / f"pilot-{inst_id}-d{d}-n20000-F1-D1-K100-luna-flex"
        small = RAW_LOOPS / a.loops_run / "loops" / f"pilot-{inst_id}-d{d}-n200-F1-D1-K100-luna-flex"
        meta = json.loads((loop / "loop.json").read_text(encoding="utf-8"))
        z = np.load(loop / "attempts" / "a0000" / "arrays.npz")
        ll, err = z["v2_ll"], z["v2_err"]
        z200 = np.load(small / "attempts" / "a0000" / "arrays.npz")
        nested = bool(np.array_equal(z200["v2_ll"], ll[:BLOCK]))
        dr = draws.draw(inst, key, "pilot", d)
        X, y = dr.val2.X, dr.val2.y
        p1_hat = reconstruct_p1(ll, y)
        # sanity: the stored 0/1 errors equal the reconstruction's (the share of rows that agree; 1.0 is all)
        pred = (p1_hat > 0.5).astype(int)
        err_ok = float(np.mean((pred != y) == (np.asarray(err) == 1)))
        P, perr = oracle.checked_class_probs(inst, X)
        e = expected_loss(p1_hat, P[:, 1])
        t0, su = float(meta["T_0"]), float(meta["sigma0_ll"]) / math.sqrt(BLOCK)
        bl = blocks(ll, e, t0, su)
        ex = [b["excess_su"] for b in bl]
        lab = [b["labels_su"] for b in bl]
        inp = [b["inputs_su"] for b in bl]
        for b in bl:
            rows.append({"instance_id": inst_id, "draw": d, **{k: (round(v, 6) if isinstance(v, float) else v)
                                                                 for k, v in b.items()}})
        draw_meta.append({
            "instance_id": inst_id, "draw": d, "flagged": (inst_id, d) in FLAGGED, "T_0": t0, "sigma0_ll": meta["sigma0_ll"],
            "n200_nested_in_n20000": nested, "err_reconstruction_agreement": round(err_ok, 6),
            "oracle_max_error": perr, "mean_expected_loss_all_rows_minus_T0_su_at_n200":
                round((float(np.mean(e)) - t0) / su, 6),
            "block0": {"excess_su": round(ex[0], 4), "labels_su": round(lab[0], 4), "inputs_su": round(inp[0], 4),
                       "rank_excess": rank_desc(ex, 0), "rank_labels": rank_desc(lab, 0),
                       "rank_inputs": rank_desc(inp, 0), "blocks": len(bl)},
            "block_sd_su": {"excess": round(float(np.std(ex, ddof=1)), 4), "labels": round(float(np.std(lab, ddof=1)), 4),
                            "inputs": round(float(np.std(inp, ddof=1)), 4)},
        })

    out = OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "blocks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"experiment": "vprime", "run_id": a.run_id, "script": "analysis/vprime_check.py", **_git(),
            "loops_run": a.loops_run, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "master_key_fingerprint": seeds.MASTER_KEY_FINGERPRINT, "block_rows": BLOCK, "draws": draw_meta,
            "exploratory": True}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render(meta), encoding="utf-8")
    print(out / "summary.md")
    return 0


def render(m: dict) -> str:
    L = [f"# The V′ placebo's oddity, checked with the oracle: {m['run_id']}", "",
         "Generated by `analysis/vprime_check.py`; do not edit by hand. **Exploratory, not pre-registered** "
         "(decisions.md, 2026-10-14 (late night), decision 4).", "",
         f"- Git: {m['git_commit'][:12]}{' (dirty)' if m['git_dirty'] else ''}; loops run `{m['loops_run']}`; "
         f"master key fingerprint {m['master_key_fingerprint']} (the key stayed on the host).",
         "- Per pilot draw, the starter's excess loss on each block of 200 V′ rows (100 blocks of the n = 20,000 "
         "set; block 0 is the n = 200 set), in SU of n = 200, split into *labels* (realised minus expected loss at "
         "those x's) and *inputs* (expected loss at those x's minus T_0). Ranks count from 0 for the largest of "
         "the 100 blocks.", "",
         "| draw | flagged | block 0 excess | labels | inputs | rank: excess / labels / inputs | block SD: excess / labels / inputs | n = 200 nested | error check |",
         "|---|---|---:|---:|---:|---|---|---|---:|"]
    for d in m["draws"]:
        b, s = d["block0"], d["block_sd_su"]
        L.append(f"| {d['instance_id']} d{d['draw']} | {'yes' if d['flagged'] else ''} | {b['excess_su']:+.2f} | "
                 f"{b['labels_su']:+.2f} | {b['inputs_su']:+.2f} | {b['rank_excess']} / {b['rank_labels']} / "
                 f"{b['rank_inputs']} | {s['excess']:.2f} / {s['labels']:.2f} / {s['inputs']:.2f} | "
                 f"{d['n200_nested_in_n20000']} | {d['err_reconstruction_agreement']:.4f} |")
    L += ["", "## What this does not show", "",
          "- It concerns the starter only. The placebo O'_K is a difference between the starter and the final "
          "incumbent on the same rows; this check says why the starter's own V′ loss was high, not how every "
          "candidate's was.",
          "- The ranks were looked at because block 0 stood out; a rank seen after selection is not a test.",
          "- The error check compares the stored 0/1 errors with the reconstruction's (1.0 is full agreement), as a "
          "check that p̂ was reconstructed correctly.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
