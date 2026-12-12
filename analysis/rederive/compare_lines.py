"""Compare the shared first-stage programs' lines with the committed (or 285H) targets, field by field.

The comparisons are the ones the shared sheets give to the main session: docs/rederive/loops.md section 5.3 and
docs/rederive/replay.md section 5D (results/decisions.md, 2026-12-05 (evening), "First-stage targets"). The blind
programs never open these targets; this script does.

    uv run python -m analysis.rederive.compare_lines loops  --second DIR --out OUTDIR [--views V ...] [--n100]
    uv run python -m analysis.rederive.compare_lines replay --second DIR --out OUTDIR [--replays R ...]
        [--target-root .]
    uv run python -m analysis.rederive.compare_lines edits  --second DIR --out OUTDIR [--dump DUMPDIR]
        [--tables T ...]

`edits` follows docs/rederive/edits.md section 5: each table's edits.jsonl against the original evaluator's per-edit
dump (analysis/rederive/dump_original_edits.py, made once on the 285H; key loop_id and a, in row order), its
table.json counts and shares against the committed evaluator summary (strata, gates, n_cells), and sample.json against
the committed loop sample.

Rule E on unrounded values: integers, booleans, strings and null equal (a bool never equals a number); floats within
1e-9 * max(1, |target|). Objects are compared key by key; lists in order, except the sorted ones the sheets name;
`reads` entries are matched by K. A key present only in the second program's line is "not in target" (older targets
were written by earlier versions of the original) and is not a miss; a key present only in the target is "not in
output", which is. Ledger fields of m2-f1-grid and m3-real-greedy are "not compared" with --n100 (the N100 holds no
ledgers for them).

Writes OUTDIR/diffs.jsonl (one line per target, key and field that differs or is missing, with both values),
OUTDIR/summary.json and OUTDIR/meta.json. The console shows counts only. Exit 0 when nothing differs or is missing,
3 otherwise, 2 when a target's sha256 is not its pin or a needed file is absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EST = "results/m4-estimands/m4-estimands-20261129"
JOINT = "results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130"

# docs/rederive/loops.md section 3.2: view -> (committed target, sha256).
LOOP_VIEWS = {
    "f1-controls": (f"{EST}/f1-controls/loops.jsonl", "e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307"),
    "f0f3": (f"{EST}/f0f3/loops.jsonl", "d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df"),
    "k300": (f"{EST}/k300/loops.jsonl", "2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4"),
    "d2": (f"{EST}/d2/loops.jsonl", "3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881"),
    "glm": (f"{EST}/glm/loops.jsonl", "6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27"),
    "online": (f"{EST}/online/loops.jsonl", "a1279105ac2802891e4fcdcfe6d37508de3f0f8b27ae774514f31fa92e5f3818"),
    "real": (f"{EST}/real/loops.jsonl", "09ba3940e7aa1124bdb0d250fb1de95d6738343ec08653a1aa74ab3f3a30a32f"),
    "m2-f1-grid": ("results/loops/m2-f1-grid/loops.jsonl",
                   "11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a"),
    "sonnet-joint": (f"{JOINT}/loops.jsonl", "6b2fe86eb84b5bddbf0ca9cd337bd7a36572c5b87a7fe4584c9bcc987b25f501"),
    "h285-trial-glm-20261015": ("results/loops/h285-trial-glm-20261015/loops.jsonl",
                                "38aec5d14a71eb1ba19010fa1c6cb93b142d29dbfd9578d0946e8adf7d72d162"),
    "h285-trial-luna-20261015": ("results/loops/h285-trial-luna-20261015/loops.jsonl",
                                 "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "h285-trial-luna12-20261015": ("results/loops/h285-trial-luna12-20261015/loops.jsonl",
                                   "2999f56f6ab33cb36299209430040900a7e5c3674a2a8af2f47b37d269803b79"),
    "h285-trial-luna24-20261016": ("results/loops/h285-trial-luna24-20261016/loops.jsonl",
                                   "f24eb7c7f704f1195214e08587618fb14fe81d4fe078f5c60fad92e4b92346dc"),
    "h285-trial-sol-20261015": ("results/loops/h285-trial-sol-20261015/loops.jsonl",
                                "c7282dc8fa9d572293a613fd39ef14be6c3e8a38420674d157350fcafb21e250"),
    "dryrun-20261006": ("results/loops/dryrun-20261006/loops.jsonl",
                        "6c5cdbd6240dae8c554311f0cab8d940acc2fb2a05421c02016e4439d949b73b"),
    "shakedown-20261006": ("results/loops/shakedown-20261006/loops.jsonl",
                           "9ac72fd40a12f98a72cd82f713a51d449b56de2c2a03f311f7059491dbf87f3e"),
    "pilot-luna-20261009": ("results/loops/pilot-luna-20261009/loops.jsonl",
                            "9027f7b50022081d000ad2e52e8578e9030335a8f08a8d9a3db438f3ef5e36f5"),
    "pilot-luna-20261010": ("results/loops/pilot-luna-20261010/loops.jsonl",
                            "3f33b0fe647a059d14b1fcf70acebc4837567e62cc4c6fb2a2634454207670a9"),
    "pilot-controls-20261010": ("results/loops/pilot-controls-20261010/loops.jsonl",
                                "96acc1e045c5acae5bb9d7bebf09d5f2cbe40e35525b0c4f2fb07f258e34c3f1"),
    "pilot-c2-20261014": ("results/loops/pilot-c2-20261014/loops.jsonl",
                          "f1391033209849ff473909e6f5218c8b52b6b869228e5fb32d26c1175ec88414"),
}
# Sensitivity readings of pilot-luna-20261010 (compared by key with that view's lines, ignoring `sensitivity`).
SENS = {
    "sens-listed8-pilot-luna-20261010": ("results/loops/sens-listed8-pilot-luna-20261010/loops.jsonl",
                                         "ac08f28cf9a1b9cf19fe718e21cf833c273e1a817cba3614c6d05d9e8e61c602"),
    "sens-rule6-pilot-luna-20261010": ("results/loops/sens-rule6-pilot-luna-20261010/loops.jsonl",
                                       "17d02d51e490420e94450344abe4dd0733af629eba8b8ee8774f1769f44386ce"),
}
LEDGER_FIELDS = {"n_calls", "calls_by_type", "input_tokens", "cached_input_tokens", "output_tokens",
                 "reasoning_tokens", "cost_usd_list", "cost_usd_billed_est", "tier_mismatches",
                 "call_seconds_median"}
N100_NO_LEDGER_RUNS = {"m2-f1-grid", "m3-real-greedy"}
SORTED_LISTS = {"models_returned", "infra_hashes", "duplicate_experiment_keys"}

RAW_DECOMP = "results/raw/m4-decomp/m4-decomp-20261129"
COMMITTED_DECOMP = "results/m4-decomp/m4-decomp-20261129"
# docs/rederive/replay.md section 3B: replay -> (lines target candidates, lines sha256, replay.json path, sha256).
REPLAYS = {
    "f1-controls": ([f"{RAW_DECOMP}/f1-controls/replay_loops.jsonl", f"{COMMITTED_DECOMP}/f1-controls/replay_loops.jsonl"],
                    "f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636",
                    f"{RAW_DECOMP}/f1-controls/replay.json", None),
    "c3r-2k-20k": ([f"{RAW_DECOMP}/c3r-2k-20k/replay_loops.jsonl"],
                   "46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc",
                   f"{RAW_DECOMP}/c3r-2k-20k/replay.json",
                   "a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d"),
    "f0f3": ([f"{RAW_DECOMP}/f0f3/replay_loops.jsonl"],
             "5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da",
             f"{RAW_DECOMP}/f0f3/replay.json", "711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6"),
    "k300": ([f"{RAW_DECOMP}/k300/replay_loops.jsonl"],
             "9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a",
             f"{RAW_DECOMP}/k300/replay.json", "02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44"),
    "d2": ([f"{RAW_DECOMP}/d2/replay_loops.jsonl"],
           "3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86",
           f"{RAW_DECOMP}/d2/replay.json", "36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e"),
    "glm": ([f"{RAW_DECOMP}/glm/replay_loops.jsonl", f"{COMMITTED_DECOMP}/glm/replay_loops.jsonl"],
            "dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193",
            f"{RAW_DECOMP}/glm/replay.json", "3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97"),
    "sonnet-joint": ([f"{JOINT}/replay_loops.jsonl"],
                     "b6d7342b8fdb651bff052682f40517fb1f37c8849b279ab85d0b4a14e78d6879",
                     f"{JOINT}/replay.json", "91ee9ea46476a84d4774321d81573ec7bb93b5721dcac6d0d0cd572567c41c27"),
    "pilot-luna-20261010": (["results/loops/pilot-luna-20261010/replay_loops.jsonl"],
                            "33ab6bd7d79f5123012e7347d3408990dd6f5aff0d6276609912487f17d91d81",
                            "results/loops/pilot-luna-20261010/replay.json",
                            "bc3b70ddca52ecf57c9a6ee65b847bdb90feef18aaa77b5931e774346c0bf451"),
    "pilot-controls-20261010": (["results/loops/pilot-controls-20261010/replay_loops.jsonl"],
                                "bc46d752f81d69facea03c049242fd2ed54486bbc1965c1d49798f3e210b63c8",
                                "results/loops/pilot-controls-20261010/replay.json",
                                "e03ecb4c85afea45e5149529448737f2c5dd05ab1c4a901b58dd23abd2591c5b"),
    "pilot-c2-20261014": (["results/loops/pilot-c2-20261014/replay_loops.jsonl"],
                          "8f04f904791fc104b9f466072a44151ffd3417d7a1c51d373da0ff897dff40af",
                          "results/loops/pilot-c2-20261014/replay.json",
                          "8cee9ed0c8a8e9030a46211284e15a0627481bb9a517f0786efb451d124f2023"),
    "dryrun-20261006": (["results/loops/dryrun-20261006/replay_loops.jsonl"],
                        "b46d1d1d0bb6499c67cd29b9f790c2497daab82a072c004d2c38a0014adf3761",
                        "results/loops/dryrun-20261006/replay.json",
                        "adadbd735e83b94a25df05cae2950031d138ebac8f5c548069a2fed726c6380c"),
}
REPLAY_SUMMARY_FIELDS = ("run_ids", "namespaces", "exploratory", "pending", "skipped", "duplicate_experiment_keys",
                         "real_path_not_reproduced", "c2_check", "calibration_paired")
SUMMARY_LIST_KEYS = {"c2_check": ("setting_id", "variant_id", "candidates", "subset"),
                     "calibration_paired": ("setting_id", "n_val", "agent_variant", "c5_variant", "subset")}


EDIT_SUMMARIES = {
    "scm": "results/gates/m4-eval-scm-all-20261129/summary.json",
    "scm-would-accept": "results/gates/m4-eval-scm-wouldaccept-20261129/summary.json",
    "real": "results/gates/m4-eval-real-all-20261129/summary.json",
    "nongrid-m2-d2": "results/m4-nongrid-gates/m4-nongrid-gates-20261129/m2-d2/summary.json",
    "nongrid-m2-k300": "results/m4-nongrid-gates/m4-nongrid-gates-20261129/m2-k300/summary.json",
    "nongrid-m3-second-proposer": "results/m4-nongrid-gates/m4-nongrid-gates-20261129/m3-second-proposer/summary.json",
}
EDIT_SAMPLES = {
    "scm": ("results/loop-sample/m2-f1-grid-20261023/sample.json",
            "61f4d181c63f06fb9b4d5bb25751b89784c5cf35ea3675cef489a2d07aec3523"),
    "real": ("results/loop-sample/m3-real-greedy-20261117/sample.json",
             "da0511f9b265ed88fd4ade113df0d3b9bfaaf2b1528ddb6f00daf1fbd0117f00"),
}
EDIT_ROW_FIELDS = ("instance_id", "n", "draw", "resolved", "delta_rule", "scores", "accepts", "costs")
STRATUM_FIELDS = ("n_edits", "n_resolved", "n_unresolved", "n_loops", "n_instances", "n_cells", "positive_share")
GATE_FIELDS = ("n_edits", "n_loops", "edit_set", "positive_share", "native_rate")


class Refused(Exception):
    pass


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    out = []
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            out.append(json.loads(line))
    return out


def is_num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same_scalar(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if is_num(a) and is_num(b):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= 1e-9 * max(1.0, abs(fb))
    return a == b


class Diff:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.counts: Counter = Counter()

    def add(self, kind: str, target: str, key: object, field: str, ours: object = None, theirs: object = None) -> None:
        self.counts[kind] += 1
        if kind in ("differs", "not in output", "coverage", "order"):
            self.rows.append({"kind": kind, "target": target, "key": key, "field": field, "second": ours,
                              "target_value": theirs})
        elif kind in ("not in target", "not compared"):
            self.rows.append({"kind": kind, "target": target, "key": key, "field": field})


def compare_obj(d: Diff, target: str, key: object, path: str, ours: object, theirs: object,
                skip: set[str] = frozenset(), match_by: dict[str, tuple] | None = None) -> None:
    if isinstance(ours, dict) and isinstance(theirs, dict):
        for k in sorted(set(ours) | set(theirs)):
            p = f"{path}.{k}" if path else k
            if not path and k in skip:
                d.add("not compared", target, key, p)
                continue
            if k not in theirs:
                d.add("not in target", target, key, p)
            elif k not in ours:
                d.add("not in output", target, key, p, None, theirs[k])
            else:
                compare_obj(d, target, key, p, ours[k], theirs[k], match_by=match_by)
        return
    if isinstance(ours, list) and isinstance(theirs, list):
        leaf = path.rsplit(".", 1)[-1]
        mk = (match_by or {}).get(leaf)
        by_k = (leaf == "reads" or path.startswith("reads.")) and all(
            isinstance(x, dict) and "K" in x for x in ours + theirs)
        if mk is not None or by_k:
            fields = mk or ("K",)
            ko = {tuple(json.dumps(x.get(f), sort_keys=True) for f in fields): x for x in ours}
            kt = {tuple(json.dumps(x.get(f), sort_keys=True) for f in fields): x for x in theirs}
            if len(ko) != len(ours) or len(kt) != len(theirs):
                d.add("differs", target, key, path + " (duplicate match keys)", len(ours), len(theirs))
            for m in sorted(set(ko) | set(kt)):
                p = f"{path}[{'/'.join(m)}]"
                if m not in kt:
                    d.add("not in target", target, key, p)
                elif m not in ko:
                    d.add("not in output", target, key, p, None, kt[m])
                else:
                    compare_obj(d, target, key, p, ko[m], kt[m], match_by=match_by)
            return
        a, b = (sorted(ours, key=lambda x: json.dumps(x, sort_keys=True)),
                sorted(theirs, key=lambda x: json.dumps(x, sort_keys=True))) if leaf in SORTED_LISTS else (ours, theirs)
        if len(a) != len(b):
            d.add("differs", target, key, path + " (length)", len(a), len(b))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            compare_obj(d, target, key, f"{path}[{i}]", x, y, match_by=match_by)
        return
    if isinstance(ours, (dict, list)) or isinstance(theirs, (dict, list)) or not same_scalar(ours, theirs):
        d.add("differs", target, key, path, ours, theirs)
    else:
        d.counts["equal"] += 1


def target_file(rel: str, pin: str | None, root: Path) -> Path:
    p = root / rel
    if not p.exists():
        raise Refused(f"missing target {rel}")
    if pin is not None and sha(p) != pin:
        raise Refused(f"target {rel} is not its pin")
    return p


def run_loops(a: argparse.Namespace, d: Diff, used: list[dict]) -> None:
    second = Path(a.second)
    views = a.views or [v for v in LOOP_VIEWS if (second / "views" / f"{v}.jsonl").exists()]
    root = Path(a.target_root)
    all_lines = read_jsonl(second / "loops.jsonl") if (second / "loops.jsonl").exists() else []
    by_key = {(x.get("run_id"), x.get("loop_id")): x for x in all_lines}
    for v in views:
        rel, pin = LOOP_VIEWS[v]
        ours_p = second / "views" / f"{v}.jsonl"
        if not ours_p.exists():
            d.add("coverage", v, None, "view not written", None, rel)
            continue
        tp = target_file(rel, pin, root)
        used.append({"target": rel, "sha256": pin, "second": ours_p.as_posix(), "second_sha256": sha(ours_p)})
        ours, theirs = read_jsonl(ours_p), read_jsonl(tp)
        ko = [(x.get("run_id"), x.get("loop_id")) for x in ours]
        kt = [(x.get("run_id"), x.get("loop_id")) for x in theirs]
        if sorted(ko) != sorted(kt) or len(set(ko)) != len(ko):
            d.add("coverage", v, None, "keys", len(ko), len(kt))
        elif ko != kt:
            d.add("order", v, None, "line order", None, None)
        tmap = dict(zip(kt, theirs))
        for k, x in zip(ko, ours):
            if k not in tmap:
                continue
            skip = LEDGER_FIELDS if a.n100 and k[0] in N100_NO_LEDGER_RUNS else set()
            compare_obj(d, v, list(k), "", x, tmap[k], skip=skip)
        # Not-done lines against the summary's "loops" array beside the target.
        sp = tp.parent / "summary.json"
        if sp.exists():
            summ = json.loads(sp.read_text(encoding="utf-8"))
            for t in summ.get("loops", []) if isinstance(summ.get("loops"), list) else []:
                if t.get("done") is True:
                    continue
                k = (t.get("run_id"), t.get("loop_id"))
                if k not in by_key:
                    d.add("not in output", v + " summary loops", list(k), "(line)", None, None)
                    continue
                skip = LEDGER_FIELDS if a.n100 and k[0] in N100_NO_LEDGER_RUNS else set()
                compare_obj(d, v + " summary loops", list(k), "", by_key[k], t, skip=skip)
            runs_out = {x.get("run_id"): x for x in read_jsonl(second / "runs.jsonl")} \
                if (second / "runs.jsonl").exists() else {}
            for rid, t in (summ.get("runs") or {}).items() if isinstance(summ.get("runs"), dict) else []:
                if rid not in runs_out:
                    d.add("not in output", v + " runs", rid, "(run)", None, None)
                    continue
                for f in ("evaluator", "git_commit", "sessions", "infra_hashes", "loops_in_config", "loops_started",
                          "loops_done", "loops_pending", "not_started"):
                    if f not in t:
                        continue
                    if f not in runs_out[rid]:
                        d.add("not in output", v + " runs", rid, f, None, t[f])
                    else:
                        compare_obj(d, v + " runs", rid, f, runs_out[rid][f], t[f])
    if "pilot-luna-20261010" in views and (second / "views" / "pilot-luna-20261010.jsonl").exists():
        base = {(x.get("run_id"), x.get("loop_id")): x for x in read_jsonl(second / "views" / "pilot-luna-20261010.jsonl")}
        for name, (rel, pin) in SENS.items():
            tp = target_file(rel, pin, root)
            used.append({"target": rel, "sha256": pin})
            for t in read_jsonl(tp):
                k = (t.get("run_id"), t.get("loop_id"))
                t = {kk: vv for kk, vv in t.items() if kk != "sensitivity"}
                if k not in base:
                    d.add("not in output", name, list(k), "(line)", None, None)
                else:
                    compare_obj(d, name, list(k), "", base[k], t)


def run_replay(a: argparse.Namespace, d: Diff, used: list[dict]) -> None:
    second = Path(a.second)
    root = Path(a.target_root)
    names = a.replays or [r for r in REPLAYS if (second / r / "replay_loops.jsonl").exists()]
    for r in names:
        cands, pin, js, js_pin = REPLAYS[r]
        ours_p = second / r / "replay_loops.jsonl"
        if not ours_p.exists():
            d.add("coverage", r, None, "replay not written", None, None)
            continue
        tp = next((root / c for c in cands if (root / c).exists()), None)
        if tp is None:
            raise Refused(f"missing target lines for {r}")
        if sha(tp) != pin:
            raise Refused(f"target {tp} is not its pin")
        used.append({"target": tp.relative_to(root).as_posix(), "sha256": pin, "second": ours_p.as_posix(),
                     "second_sha256": sha(ours_p)})
        ours, theirs = read_jsonl(ours_p), read_jsonl(tp)
        ko = [(x.get("run_id"), x.get("loop_id")) for x in ours]
        kt = [(x.get("run_id"), x.get("loop_id")) for x in theirs]
        if sorted(ko) != sorted(kt) or len(set(ko)) != len(ko):
            d.add("coverage", r, None, "keys", len(ko), len(kt))
        elif ko != kt:
            d.add("order", r, None, "line order", None, None)
        tmap = dict(zip(kt, theirs))
        for k, x in zip(ko, ours):
            if k in tmap:
                compare_obj(d, r, list(k), "", x, tmap[k])
        jp = root / js
        sp = second / r / "replay_summary.json"
        if not jp.exists():
            d.counts["replay.json not here"] += 1
            continue
        if js_pin is not None and sha(jp) != js_pin:
            raise Refused(f"target {js} is not its pin")
        used.append({"target": js, "sha256": sha(jp)})
        if not sp.exists():
            d.add("not in output", r, None, "replay_summary.json", None, None)
            continue
        ts, os_ = json.loads(jp.read_text(encoding="utf-8")), json.loads(sp.read_text(encoding="utf-8"))
        for f in REPLAY_SUMMARY_FIELDS:
            if f not in ts:
                if f in os_:
                    d.add("not in target", r + " summary", None, f)
                continue
            if f not in os_:
                d.add("not in output", r + " summary", None, f, None, ts[f])
                continue
            compare_obj(d, r + " summary", None, f, os_[f], ts[f], match_by=SUMMARY_LIST_KEYS)


def run_edits(a: argparse.Namespace, d: Diff, used: list[dict]) -> None:
    second = Path(a.second)
    root = Path(a.target_root)
    tables = a.tables or sorted(p.name for p in second.iterdir() if (p / "edits.jsonl").exists())
    for t in tables:
        ep = second / t / "edits.jsonl"
        if not ep.exists():
            d.add("coverage", t, None, "table not written", None, None)
            continue
        ours = read_jsonl(ep)
        used.append({"second": ep.as_posix(), "second_sha256": sha(ep)})
        # 1. Per edit, against the original's dump.
        dp = Path(a.dump) / t / "edits.jsonl" if a.dump else None
        if dp is not None and dp.exists():
            theirs = read_jsonl(dp)
            used.append({"target": dp.as_posix(), "sha256": sha(dp)})
            ko = [(x.get("loop_id"), x.get("a")) for x in ours]
            kt = [(x.get("loop_id"), x.get("a")) for x in theirs]
            if sorted(map(str, ko)) != sorted(map(str, kt)) or len(set(ko)) != len(ko):
                d.add("coverage", t + " edits", None, "edit keys", len(ko), len(kt))
            elif ko != kt:
                d.add("order", t + " edits", None, "row order", None, None)
            tmap = dict(zip(kt, theirs))
            for k, x in zip(ko, ours):
                y = tmap.get(k)
                if y is None:
                    continue
                for f in EDIT_ROW_FIELDS:
                    if f not in x:
                        d.add("not in output", t + " edits", list(k), f, None, y.get(f))
                    else:
                        compare_obj(d, t + " edits", list(k), f, x[f], y.get(f))
                if y.get("resolved"):
                    for f in ("label", "dT"):
                        compare_obj(d, t + " edits", list(k), f, x.get(f), y.get(f))
        elif a.dump:
            d.counts["dump not here"] += 1
        # 2. Counts and shares, against the committed evaluator summary.
        if t in EDIT_SUMMARIES and (second / t / "table.json").exists():
            sp = root / EDIT_SUMMARIES[t]
            if not sp.exists():
                raise Refused(f"missing summary {EDIT_SUMMARIES[t]}")
            used.append({"target": EDIT_SUMMARIES[t], "sha256": sha(sp)})
            tj = json.loads((second / t / "table.json").read_text(encoding="utf-8"))
            sj = json.loads(sp.read_text(encoding="utf-8"))
            compare_obj(d, t + " table", None, "gates", tj.get("gates"), sj.get("gates"))
            compare_obj(d, t + " table", None, "n_cells", tj.get("n_cells"), sj.get("n_cells"))
            for st, se in (sj.get("strata") or {}).items():
                so = (tj.get("strata") or {}).get(st)
                if so is None:
                    d.add("not in output", t + " table", st, "(stratum)", None, None)
                    continue
                for f in STRATUM_FIELDS:
                    if f in se:
                        compare_obj(d, t + " table", st, f, so.get(f), se[f])
                for g, ge in (se.get("gates") or {}).items():
                    go = (so.get("gates") or {}).get(g)
                    if go is None:
                        d.add("not in output", t + " table", st, f"gates.{g}", None, None)
                        continue
                    for f in GATE_FIELDS:
                        if f in ge:
                            compare_obj(d, t + " table", st, f"gates.{g}.{f}", go.get(f), ge[f])
                for pn_, pe in (se.get("pairs") or {}).items():
                    po = (so.get("pairs") or {}).get(pn_)
                    for f in ("n_edits", "n_loops"):
                        if f in pe:
                            compare_obj(d, t + " table", st, f"pairs.{pn_}.{f}", (po or {}).get(f), pe[f])
        # 3. The loop sample.
        if t in EDIT_SAMPLES and (second / t / "sample.json").exists():
            rel, pin = EDIT_SAMPLES[t]
            tp = target_file(rel, pin, root)
            used.append({"target": rel, "sha256": pin})
            compare_obj(d, t + " sample", None, "", json.loads((second / t / "sample.json").read_text(encoding="utf-8")),
                        json.loads(tp.read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("unit", choices=["loops", "replay", "edits"])
    ap.add_argument("--second", required=True, help="the second program's --out folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-root", default=str(ROOT))
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--replays", nargs="*")
    ap.add_argument("--tables", nargs="*")
    ap.add_argument("--dump", default=None, help="the original's per-edit dump (dump_original_edits.py --out)")
    ap.add_argument("--n100", action="store_true", help="ledger fields of m2-f1-grid and m3-real-greedy not compared")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    t0 = time.time()
    d, used = Diff(), []
    try:
        {"loops": run_loops, "replay": run_replay, "edits": run_edits}[a.unit](a, d, used)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "diffs.jsonl", "w", encoding="utf-8", newline="") as fh:
        for r in d.rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    by_target: dict[str, Counter] = {}
    for r in d.rows:
        by_target.setdefault(r["target"], Counter())[r["kind"]] += 1
    summary = {"unit": a.unit, "counts": dict(d.counts), "by_target": {k: dict(v) for k, v in sorted(by_target.items())},
               "fields_differing": dict(Counter(r["field"].split("[")[0] for r in d.rows if r["kind"] == "differs"))}
    with open(out / "summary.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(summary, fh, indent=1)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                    text=True, cwd=ROOT).stdout.strip())
    except OSError:
        commit, dirty = None, None
    meta = {"script": "analysis/rederive/compare_lines.py", "unit": a.unit, "argv": sys.argv[1:], "git_commit": commit,
            "git_dirty_tracked": dirty, "inputs": used, "cpu_seconds": round(time.process_time(), 3),
            "wall_seconds": round(time.time() - t0, 3)}
    with open(out / "meta.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(meta, fh, indent=1)
    print("counts: " + ", ".join(f"{k} {v}" for k, v in sorted(d.counts.items())))
    for t, c in sorted(by_target.items()):
        print(f"  {t}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print(f"wrote {out.as_posix()}/diffs.jsonl, summary.json, meta.json")
    bad = sum(d.counts[k] for k in ("differs", "not in output", "coverage", "order"))
    return 0 if bad == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
