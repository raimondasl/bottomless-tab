"""Summarise the memory measurements in results/h1h2-memory/memprobe-20261104/ and extrapolate to the real H1/H2 run
(all numbers from files: the measurements there, and the loop and attempt counts of the two committed configs).

    uv run --no-project python -I analysis/h1h2_memory/summarize.py

Run from the checkout's root (standard library only). Writes results/h1h2-memory/memprobe-20261104/summary.md (LF)
and prints the same lines.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "results" / "h1h2-memory" / "memprobe-20261104"
MiB = 1.0
GiB = 1024.0
# the H1/H2 runner's two input runs (analysis/h1h2.py's CONFIGS): their loops are what load_run keeps
CONFIGS = ("harness/configs/m2-f1-grid.json", "harness/configs/m2-controls.json")
# named caps (not in the configs):
INDEX0 = 1  # each loop's index-0 (starter) record beside its attempts (realshape.py: index 0 plus attempts 1-150)
MAX_TRIES = 6  # harness/providers.py, RetryPolicy.max_tries: at most 6 tries, so 6 call records, per luna attempt
TYPICAL_CALLS = 1  # realshape.py's typical shape: 1 call record per luna attempt (a shape, not a cap)
LINES: list[str] = []


def out(s: str = "") -> None:
    LINES.extend(s.split("\n"))
    print(s)


def as_list(v):
    return v if isinstance(v, list) else [v]


def config_counts() -> dict:
    """Loops, records (index 0 plus max_attempts each) and LLM attempts of the configs, expanded as
    harness.config.parse_config expands them (a group's keys over the top level's; one loop per instance x draw x
    n_val x arm x disclosure x K x proposer)."""
    c = {"loops": 0, "records": 0, "llm_attempts": 0}
    for rel in CONFIGS:
        top = json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
        for g in top.get("groups") or [{}]:
            m = {**{k: v for k, v in top.items() if k != "groups"}, **g}
            if "proposer" in g:
                m.pop("proposers", None)
            if "proposers" in g:
                m.pop("proposer", None)
            props = as_list(m.get("proposer") or m.get("proposers"))
            n = 1
            for k in ("instances", "draws", "n_val", "arms", "K"):
                n *= len(as_list(m[k]))
            n *= len(as_list(m.get("disclosure", "D1")))
            ma = m["max_attempts"]
            if not isinstance(ma, int):  # None would mean ceil(1.5 K) (harness.config); both configs set 150
                raise SystemExit(f"{rel}: max_attempts is not set")
            for p in props:
                c["loops"] += n
                c["records"] += n * (ma + INDEX0)
                if p["kind"] == "llm":
                    c["llm_attempts"] += n * ma
    return c


def res(name):
    return json.loads((M / name / "result.json").read_text(encoding="utf-8"))


def phases(name):
    return {p["phase"]: p for p in json.loads((M / name).read_text(encoding="utf-8"))}


def py(r):  # the largest process: the runner's interpreter
    return max((p for p in r["per_process"] if p["image"] == "python.exe"), key=lambda p: p["peak_pagefile_mib"] or 0)


cc = config_counts()
N_LOOPS, N_RECORDS = cc["loops"], cc["records"]
out(f"counts from the configs: {N_LOOPS:,} loops, {N_RECORDS:,} records, {cc['llm_attempts']:,} luna attempts; "
    f"call records per luna attempt: {MAX_TRIES} (worst, the retry cap), {TYPICAL_CALLS} (typical)")
out()
out("== dry runs (wrapper, job object) ==")
dry = {}
for B, name in ((200, "dry-b200"), (2000, "dry-b2000"), (20000, "dry-b20000")):
    r = res(name)
    p = py(r)
    dry[B] = r
    out(f"B={B:>6}: exit {r['exit_code']}, stderr {r['stderr_bytes']} B, wall {r['wall_s']:.1f} s, "
        f"job peak commit {r['peak_job_commit_mib']:.1f} MiB, python peak commit {p['peak_pagefile_mib']:.1f}, "
        f"python peak WS {p['peak_ws_mib']:.1f}, sampled tree WS {r['sampled_peak_ws_sum_mib']:.1f}")
c = res("check-b20000")
out(f"check on dry-mem-b20000: exit {c['exit_code']}, stderr {c['stderr_bytes']}, wall {c['wall_s']:.1f} s, "
    f"job {c['peak_job_commit_mib']:.1f}, python {py(c)['peak_pagefile_mib']:.1f}, WS {py(c)['peak_ws_mib']:.1f}")
ci = res("check-inflated")
out(f"check on inflated worst tree: exit {ci['exit_code']}, job {ci['peak_job_commit_mib']:.1f}, "
    f"python {py(ci)['peak_pagefile_mib']:.1f}, WS {py(ci)['peak_ws_mib']:.1f}")

out("\n== phases on the synthetic dry-run tree (loadprobe --chain, B=20000) ==")
s = phases("probe-syn-chain.json")
base, load = s["imports"]["private_mib"], s["load_run"]["private_mib"] - s["imports"]["private_mib"]
chain = s["rows"]["private_mib"] - s["load_run"]["private_mib"]
bpart_syn = s["sensitivity"]["peak_private_mib"] - s["rows"]["private_mib"]
recs_syn, loops_syn = s["load_run"]["records"], s["load_run"]["loops"]
out(f"imports {base:.1f}; load_run +{load:.1f} for {loops_syn} loops / {recs_syn} records "
    f"({load * 1024 / recs_syn:.2f} KiB/record, {recs_syn / loops_syn:.1f} records/loop); chain to rows +{chain:.1f}; "
    f"B=20000 calls: peak +{bpart_syn:.1f} over rows")
out(f"dry run B=20000 python peak minus probe peak: {py(dry[20000])['peak_pagefile_mib'] - s['sensitivity']['peak_private_mib']:.1f}")
dB = {B: py(dry[B])["peak_pagefile_mib"] for B in dry}
lo, hi = min(dry), max(dry)
out(f"B-dependent: python peak B=2000 - B=200 = {dB[2000] - dB[200]:.1f}; B={hi} - B={lo} = {dB[hi] - dB[lo]:.1f} "
    f"({(dB[hi] - dB[lo]) * 1024 / (hi - lo):.2f} KiB per replicate)")

out("\n== phases on the inflated worst-shaped tree (loadprobe --chain, B=20000) ==")
q = phases("probe-inflated-chain2.json")
qload = q["load_run"]["private_mib"] - q["imports"]["private_mib"]
qchain = q["rows"]["private_mib"] - q["load_run"]["private_mib"]
bpart_inf = q["sensitivity"]["peak_private_mib"] - q["rows"]["private_mib"]
out(f"load_run +{qload:.1f} retained (peak during load {q['load_run']['peak_private_mib'] - q['imports']['private_mib']:.1f}) "
    f"for {q['load_run']['records']} records + {q['load_run']['ledger_entries']} ledger; chain +{qchain:.1f}; "
    f"B=20000 peak +{bpart_inf:.1f} over rows")

out(f"\n== load_run on real-shaped trees (all {N_LOOPS:,} config loops in partition; every N-th generated, 151 records) ==")
fit = {}
for shape in ("worst", "typical"):
    pts = []
    for e in (40, 8, 4):
        name = f"load-test-worst-e40.json" if (shape, e) == ("worst", 40) else f"load-{shape}-e{e}.json"
        p = phases(name)
        d = p["load_run"]["private_mib"] - p["imports"]["private_mib"]
        dpk = p["load_run"]["peak_private_mib"] - p["imports"]["private_mib"]
        pts.append((p["load_run"]["loops"], d, dpk, p["load_run"]["records"], p["load_run"]["ledger_entries"]))
        out(f"{shape:8} every {e:>2}: {p['load_run']['loops']:>4} loops, {p['load_run']['records']:>6} records, "
            f"{p['load_run']['ledger_entries']:>6} ledger; load +{d:.1f} MiB retained, +{dpk:.1f} peak")
    (x1, y1, *_), (x2, y2, *_) = pts[1], pts[2]
    slope = (y2 - y1) / (x2 - x1)
    icpt = y1 - slope * x1
    pred40 = icpt + slope * pts[0][0]
    full = icpt + slope * N_LOOPS
    fit[shape] = full
    out(f"  fit: {icpt:.1f} + {slope:.4f} MiB/loop; predicts every-40 {pred40:.1f} (measured {pts[0][1]:.1f}); "
        f"all {N_LOOPS:,} loops: {full:.1f} MiB = {full / GiB:.2f} GiB")
led = {}
for shape, n_full in (("worst", cc["llm_attempts"] * MAX_TRIES), ("typical", cc["llm_attempts"] * TYPICAL_CALLS)):
    p = phases(f"ledger-{shape}-e4.json")
    per = (p["ledger_only"]["private_mib"] - p["imports"]["private_mib"]) / p["ledger_only"]["ledger_entries"]
    led[shape] = per * n_full
    out(f"ledger {shape}: {per * 1024:.2f} KiB/entry retained -> {n_full} entries {per * n_full:.1f} MiB; "
        f"transient (peak-retained) at {p['ledger_only']['ledger_entries']}: "
        f"{p['ledger_only']['peak_private_mib'] - p['ledger_only']['private_mib']:.1f}")
for shape in ("worst", "typical"):
    recs = fit[shape] - led[shape]
    out(f"records part {shape}: {recs:.1f} MiB for {N_RECORDS:,} records = {recs * 1024 / N_RECORDS:.2f} KiB/record "
        f"(synthetic {load * 1024 / recs_syn:.2f})")

out("\n== real-run estimate (python process, then the job: + uv and the venv launcher) ==")
uv = max(p["peak_pagefile_mib"] for p in dry[20000]["per_process"] if p["image"] == "uv.exe")
launcher = min(p["peak_pagefile_mib"] for p in dry[20000]["per_process"] if p["image"] == "python.exe")
extra = py(dry[20000])["peak_pagefile_mib"] - s["sensitivity"]["peak_private_mib"]
bpart = max(bpart_syn, bpart_inf)
for shape in ("typical", "worst"):
    py_peak = base + fit[shape] + max(chain, qchain) + bpart + max(extra, 0)
    job = py_peak + uv + launcher
    out(f"{shape:8}: python {py_peak:.0f} MiB ({py_peak / GiB:.2f} GiB); job {job:.0f} MiB ({job / GiB:.2f} GiB); "
        f"factor on the synthetic load: {fit[shape] / load:.2f}")
ratio = py(dry[20000])["peak_ws_mib"] / py(dry[20000])["peak_pagefile_mib"]
out(f"WS/commit of the python process: dry B=20000 {ratio:.3f}; inflated {py(res('probe-inflated-chain2'))['peak_ws_mib'] / py(res('probe-inflated-chain2'))['peak_pagefile_mib']:.3f}")

head = ["# The H1/H2 run's memory estimate (memprobe-20261104)", "",
        "Written by `analysis/h1h2_memory/summarize.py` from the measurements in this folder and the loop and attempt "
        "counts of `" + "` and `".join(CONFIGS) + "`. Synthetic data, measured on the N100 on 2026-11-04 (`meta.json`).",
        "", "```text"]
(M / "summary.md").write_text("\n".join(head + LINES + ["```", ""]), encoding="utf-8", newline="\n")
