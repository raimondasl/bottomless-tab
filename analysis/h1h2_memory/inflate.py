"""Copy a dry run's synthetic loop tree with every record's empty fields filled at the worst-case real shape
(``realshape.record(..., "worst")``), keeping every field the chain reads for its trajectory, so the runner's whole
chain (item D, selection, rows, the six calls) still runs on it; and add a worst-case ledger (6 call records per luna
attempt) and a real-shaped committed meta.json.

    uv run python <this> --src <dry run's synthetic folder> --out DIR

Run from the checkout's root. Kept as generated (never filled): the trajectory fields (t, parent_attempt,
incumbent_after, accepted, status, would_accept, accept_blocked, near_delta, label_status, dT_full, failed_at,
failure_stage, failure_kind, model_returned), and on failed records the score and paired fields.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import realshape  # noqa: E402

from analysis import h1h2 as h  # noqa: E402
from harness import config, records  # noqa: E402

KEEP = {"t", "parent_attempt", "incumbent_after", "accepted", "status", "would_accept", "accept_blocked", "near_delta",
        "label_status", "dT_full", "failed_at", "failure_stage", "failure_kind", "model_returned"}
SCORED = set(records.FIELD_GROUPS["scores"]) | set(records.FIELD_GROUPS["paired"])
LF = "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    host = config.host_package_versions()
    out = {}
    for run in h.INPUT_RUNS:
        src, dst = a.src / "raw" / run / "loops", a.out / "raw" / run / "loops"
        dst.mkdir(parents=True)
        ledger = [records.dumps({"type": "run", "run_id": run, "milestone": "M2", "max_usd": 500.0})]
        n_loops = n_recs = filled = 0
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            e = dst / d.name
            e.mkdir()
            for f in d.iterdir():
                if f.name != "proposals.jsonl":
                    shutil.copyfile(f, e / f.name)
            spec = config.LoopSpec.from_json(json.loads((d / "spec.json").read_text(encoding="utf-8")))
            rng = random.Random(f"inflate/{spec.loop_id}")
            recs = records.read_jsonl(d / "proposals.jsonl")
            for r in recs:
                w = realshape.record(spec, r["a"], "worst", rng)
                for k in records.FIELDS:
                    if r[k] is None and k not in KEEP and (r["status"] == "valid" or k not in SCORED):
                        r[k] = w[k]
                        filled += 1
            (e / "proposals.jsonl").write_text("".join(records.dumps(r, separators=(",", ":")) + LF for r in recs),
                                               encoding="utf-8")
            if spec.proposer.kind == "llm":
                # the ledger's returned model as the generated records give it (the runner stops on two strings)
                ledger += [x.replace('"model_returned":"gpt-6-luna-2026-09-30"', '"model_returned":"gpt-6-luna"')
                           for x in realshape.ledger_lines(spec, "worst", rng)
                           if json.loads(x).get("a", 1) <= len(recs) - 1]
            n_loops += 1
            n_recs += len(recs)
        if run == h.LUNA_RUN:
            (a.out / "raw" / run / "ledger.jsonl").write_text("".join(x + LF for x in ledger), encoding="utf-8")
        cfg = config.load_config(h.CONFIGS[run])
        c, cs = a.out / "committed" / run, a.src / "committed" / run
        c.mkdir(parents=True)
        shutil.copyfile(cs / "partition.json", c / "partition.json")
        meta = json.loads((cs / "meta.json").read_text(encoding="utf-8"))
        meta["start"]["loops"] = {s.loop_id: config.pin(h._pin(s), host_packages=host).to_json() for s in cfg.loops}
        (c / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        shutil.copyfile(cs / "sessions.jsonl", c / "sessions.jsonl")
        out[run] = {"loops": n_loops, "records": n_recs, "fields_filled": filled,
                    "ledger_lines": len(ledger) if run == h.LUNA_RUN else 0}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
