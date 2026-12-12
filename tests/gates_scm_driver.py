"""Every gate command's SCM outputs on synthetic records, as one canonical JSON: the evidence PREREG.md line 61 asks of
a ``gates/`` change after the freeze ("the SCM outputs shown unchanged on a synthetic export").

    uv run python tests/gates_scm_driver.py --work <empty dir> --out <file.json> [--expect-gates <dir>]

The ``gates`` package is whichever comes first on ``sys.path``: ``tests/test_gates_real.py`` runs this once with
``PYTHONPATH`` naming a copy of the ``gates/`` tree before the real-data path (``git archive`` of the base commit) and
once without (the checkout's), each in its own work folder, and compares the two JSONs. ``--expect-gates`` names the
folder the imported package must come from (the run refuses otherwise).

What runs, all on the public test key, the fake sandbox and a scripted provider (no network, no key, no master seed,
nothing under results/): the two scripted F1 loops of ``gate_fakes.source_run``; ``gates.replay`` structure, sample,
run, decide and status for fresh-seed and train-cv; ``gates.occam`` select, run and decide; ``gates.judge`` run and
decide; ``gates.evaluate`` on generated edits with the replicates export (the synthetic export), on the loops'
records with every gate's results joined (with its replicates export and ``matched_points``), and its structure count;
``gates.unfrozen``'s list; and each command's settings as the freeze record writes them
(``analysis.prereg_freeze_record.gate_settings``).

The canonical form: every file each command wrote (JSON and JSONL parsed, ``.npz`` arrays by their bytes' sha256, other
text as text) and every printed or returned value, with the work folder's path written ``<WORK>``, and without the
fields that time a run or name a session (``VOLATILE``: clock times, measured seconds and the shares of limits made from
them, tokens and process ids) and the gate code's own hash (``CODE_HASH_KEYS``, which a ``gates/`` change moves by
design; the test reports it apart).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

os.environ["BLL_MACHINE"] = "n100"  # as tests/conftest.py: before any harness module is imported

# Fields that time a run or name a session: they differ between two runs of the same code (found by running this
# twice on unchanged code: every other byte agreed).
VOLATILE = {"utc", "token", "pid", "created", "seconds", "cpu_seconds", "slot_wait_seconds", "extra_cpu_seconds",
            "predict_fraction", "cpu_core_hours", "timestamp_utc", "median_s", "mean_s", "p90_s", "total_s",
            "api_seconds", "heartbeat", "holder", "lock", "batch_id",
            # the evaluator's sha256 of each results.jsonl's bytes, which hold the measured extra_cpu_seconds (the
            # files themselves are compared, field by field, under "files")
            "gate_results_sha256",
            # the source loops' measured times and shares of their limits (as tests/loop_fakes.py VOLATILE)
            "cv_seconds_used", "host_score_seconds", "host_fit_seconds", "untrusted_fit_seconds",
            "predict_headroom_used", "stage_b_headroom_used", "host_predict_us_per_row", "output_bytes"}
# Measured in a loop's records (its containers' seconds) but constant inside a limits object (the pinned train and
# predict limits): dropped outside LIMIT_KEYS only, so the limits are compared.
MEASURED_OUTSIDE_LIMITS = {"train_seconds", "predict_seconds"}
LIMIT_KEYS = {"limits", "limits_used", "predict_time"}
CODE_HASH_KEYS = {"code_sha256"}  # the gate modules' own sha256 (a gates/ change moves it by design)
TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)?")
BATCH_RE = re.compile(r"\bbatch [0-9a-f]{8,}\b")


def volatile(key: str, in_limits: bool = False) -> bool:
    return key in VOLATILE or key in CODE_HASH_KEYS or key.endswith("_utc") or \
        (key in MEASURED_OUTSIDE_LIMITS and not in_limits)


def work_forms(work: Path) -> list[str]:
    """Every way a record writes the work folder: as given, resolved, with forward slashes, and with the home folder
    written "~" (the harness's scrub of paths it records)."""
    forms = set()
    for p in (Path(work), Path(work).resolve()):
        forms |= {str(p), p.as_posix()}
        try:
            rel = p.relative_to(Path.home())
        except ValueError:
            continue
        forms |= {"~" + os.sep + str(rel), "~/" + rel.as_posix()}
    return sorted(forms, key=len, reverse=True)


def plain(obj):
    """``json.dumps``' default: sets as sorted lists (a set's order varies with the hash seed), numpy values as
    lists or numbers, paths as text."""
    import numpy as np

    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda x: json.dumps(x, sort_keys=True, default=str))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def scrub(obj, work: Path, in_limits: bool = False):
    """``obj`` without the volatile fields, with the work folder's path written ``<WORK>`` (any form, in keys and
    values alike) and the clock times and batch ids inside texts (costs.csv's notes) written ``<TIME>`` and
    ``batch <ID>``. ``in_limits``: inside a limits object, whose seconds are pinned constants (kept)."""
    if isinstance(obj, dict):
        return {scrub(str(k), work): scrub(v, work, in_limits or str(k) in LIMIT_KEYS)
                for k, v in sorted(obj.items()) if not volatile(str(k), in_limits)}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, work, in_limits) for v in obj]
    if isinstance(obj, str):
        out = obj
        for w in work_forms(work):
            out = out.replace(w, "<WORK>")
        out = BATCH_RE.sub("batch <ID>", TIME_RE.sub("<TIME>", out))
        return out.replace("\\", "/") if "<WORK>" in out else out
    return obj


def canonical_file(path: Path, work: Path):
    import numpy as np

    if path.suffix == ".json":
        return scrub(json.loads(path.read_text(encoding="utf-8")), work)
    if path.suffix == ".jsonl":
        return [scrub(json.loads(line), work) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: {"dtype": str(z[k].dtype), "shape": list(z[k].shape),
                        "sha256": hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()} for k in z.files}
    if path.suffix == ".csv":
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        return [scrub(r, work) for r in rows]
    if path.name.endswith(".lock") or path.name in ("STOP",):
        return "<lock>"
    try:
        return scrub(path.read_text(encoding="utf-8"), work)
    except UnicodeDecodeError:
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def folder(root: Path, work: Path, skip: tuple = ()) -> dict:
    """Every file under ``root`` (its path relative to ``work``) in canonical form; temporary files, and the folders
    named in ``skip`` (relative to ``work``), left out."""
    out = {}
    for p in sorted(x for x in Path(root).rglob("*") if x.is_file()):
        rel = p.relative_to(work).as_posix()
        if "/tmp/" in f"/{rel}" or p.name.endswith(".tmp") or any(rel.startswith(f"{s}/") for s in skip):
            continue
        out[rel] = canonical_file(p, work)
    return out


def captured(fn, *a, **k):
    """(return value, stdout) of a command; a refusal is its output too."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            ret = fn(*a, **k)
        except SystemExit as e:  # gates.common.Refused and argparse exits
            ret = {"refused": str(e)}
    text = buf.getvalue()
    try:
        printed = json.loads(text) if text.strip() else None
    except ValueError:
        printed = text
    return ret, printed


def run_all(work: Path) -> dict:
    import numpy as np
    from threadpoolctl import threadpool_limits

    import gates
    from gate_fakes import FIXTURE_SCOPE, SAMPLE_SEED, source_run
    from gates import common, judge, occam, paid, prompts, replay, unfrozen
    from gates import evaluate as ev
    from harness import llm
    from harness.evaluator import FakeSandboxEvaluator
    from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body, make_data

    clean = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
    scripted_scope = dict(FIXTURE_SCOPE)
    sampled = dict(scripted_scope, loop_sample_seed=SAMPLE_SEED)
    model = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
    description = "Use a weaker penalty: set the regression's inverse strength to a quarter."
    out: dict = {"gates_package": str(Path(gates.__file__).resolve().parent)}

    def role(msgs):
        system = msgs[0]["content"]
        for name, text in (("describer", prompts.DESCRIBER_SYSTEM), ("reproducer", prompts.REPRODUCER_SYSTEM),
                           ("judge", prompts.JUDGE_SYSTEM)):
            if system.startswith(text.split("\n")[0]):
                return name
        raise AssertionError("an unknown prompt")

    def act(req):
        from gate_fakes import logistic

        msgs = json.loads(req.data)["messages"]
        r = role(msgs)
        if r == "describer":
            return ("body", chat_body(content=f"DESCRIPTION: {description}"))
        if r == "reproducer":
            return ("body", chat_body(content=logistic(0.25 if "CHANGE TO MAKE" in msgs[1]["content"] else 0.5)))
        return ("body", chat_body(content="PROBABILITY: 0.7\nThe change is small."))

    def refuse(*a, **k):
        raise AssertionError("a real request")

    with threadpool_limits(limits=1):
        data = make_data()
        kit = source_run(work / "src", data)
        roots = replace(kit.roots, costs_csv=work / "costs.csv", env_file=work / "missing.env",
                        redteam=work / "redteam", prereg=work / "missing-PREREG.md")
        raw, gout = Path(roots.raw), work / "gates"
        design = str(kit.design)
        out["source"] = folder(raw / "r1", work)

        # gates.replay ------------------------------------------------------------------------------------------
        out["replay structure (CLI, default settings)"] = captured(
            replay.main, ["structure", "--source-run", "r1", "--source-root", str(raw)], roots=roots)
        out["replay structure (fixture scope)"] = common.structure(raw, ["r1"], **common.loop_filter(
            replay.FreshSeedSettings(**scripted_scope)))
        out["replay sample (CLI, default settings)"] = captured(replay.main, ["sample", "--design-config", design],
                                                                roots=roots)
        out["replay sample (fixture scope)"] = common.describe_sample(
            [design], SAMPLE_SEED, **common.loop_filter(replay.FreshSeedSettings(**scripted_scope)))
        for gate in replay.GATES:
            s = replay.SETTINGS[gate](**sampled)
            out[f"replay run {gate}"] = replay.run(gate, gate, ["r1"], s, roots=roots, data=data,
                                                   evaluator=FakeSandboxEvaluator("gate"), out_root=gout, git=clean,
                                                   design_configs=[design])
            out[f"replay decide {gate}"] = replay.decide(gate, gate, roots=roots, data=data, out_root=gout)
            out[f"replay status {gate}"] = replay.status(gate, out_root=gout)

        # gates.occam and gates.judge (a scripted provider; the fake sandbox runs the scripted reproductions) --------
        fake = FakeAPI(default=act)
        llm.urllib.request.urlopen = fake
        os.environ["DEEPINFRA_API_KEY"] = FAKE_KEY
        common.sandbox_checks = lambda llm_code, roots_, fake_: {"evaluator": "fake-sandbox"}
        out["occam select (CLI, default settings)"] = captured(
            occam.main, ["select", "--source-run", "r1", "--source-root", str(raw), "--design-config", design],
            roots=roots)
        edits = common.load_edits(raw, ["r1"], edit_set="accepted", kinds=("scripted",))
        fr = sorted(common.subsample_fraction(e, occam.SUBSAMPLE_SEED) for e in edits)
        os_ = occam.OccamSettings(describer=model, reproducer=model, subsample_probability=(fr[0] + fr[1]) / 2,
                                  **sampled)
        out["occam run"] = occam.run("oc1", ["r1"], os_, roots=roots, data=data,
                                     evaluator=FakeSandboxEvaluator("gate"), out_root=gout, allow_paid=True,
                                     git=clean, sleep=lambda s: None, design_configs=[design])
        out["occam decide"] = occam.decide("oc1", data=data, out_root=gout)
        js = judge.JudgeSettings(model=model, **scripted_scope)
        out["judge run"] = judge.run("j1", ["r1"], js, roots=roots, data=data, out_root=gout, allow_paid=True,
                                     git=clean, sleep=lambda s: None)
        out["judge decide"] = judge.decide("j1", data=data, out_root=gout)
        out["requests"] = [r["payload"] for r in fake.requests]
        llm.urllib.request.urlopen = refuse

        # gates.evaluate --------------------------------------------------------------------------------------------
        prereg = work / "PREREG.md"
        prereg.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
        sha = hashlib.sha256(prereg.read_bytes()).hexdigest()
        out["evaluate synthetic"] = ev.run("syn", synthetic=True, out=work / "eval" / "syn",
                                           settings=ev.EvalSettings(bootstrap=60),
                                           replicates_dir=work / "eval" / "syn-replicates")
        results = [gout / name / "results.jsonl" for name in ("fresh-seed", "train-cv", "oc1", "j1")]
        es = ev.EvalSettings(bootstrap=60, **scripted_scope)
        out["evaluate records"] = ev.run("rec", synthetic=False, input_runs=["r1"], raw_root=raw,
                                         prereg_version=sha, prereg_path=prereg, check_git=False,
                                         gate_results=results, out=work / "eval" / "rec", settings=es,
                                         replicates_dir=work / "eval" / "rec-replicates")
        loops = list(ev.load_loops(["r1"], raw, prereg_version=sha, prereg_path=prereg, check_git=False,
                                   settings=es))
        tab = ev.build_table(loops, external=ev.read_results(results))
        points = {}
        for stratum, mask in ev.strata_masks(tab, es).items():
            for g in tab.gates:
                if g == es.reference_gate:
                    continue
                pt = ev.matched_points(tab, mask, g, es)
                points[f"{stratum}/{g}"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pt.items()}
        out["evaluate matched_points"] = points
        out["evaluate structure"] = ev.structure("r1", raw)
        out["evaluate structure (CLI)"] = captured(ev.main, ["--structure", "--input-run", "r1", "--raw-root",
                                                             str(raw)])

        # the lists and settings PREREG froze -----------------------------------------------------------------------
        out["gates.unfrozen render"] = unfrozen.render()
        from analysis import prereg_freeze_record as pfr

        settings, checks = pfr.gate_settings()
        out["freeze-record gate_settings"] = {"settings": settings, "checks": checks}
        # every file the gate commands wrote: their run folders, the evaluations, the ledgers and costs.csv (the
        # source loops are above; the LOCAL folders hold slots and streams, the harness's)
        out["files"] = folder(work, work, skip=("src/raw/r1", "src/LOCAL", "src/runs", "LOCAL"))
        # the gate code's own hashes, as each run recorded them (left out of the comparison, reported beside it)
        code = {name: sorted({s.get("code_sha256") for s in json.loads(
            (gout / name / "meta.json").read_text(encoding="utf-8"))["sessions"]}) for name in
            ("fresh-seed", "train-cv", "oc1", "j1")}
        code["evaluate"] = json.loads((work / "eval" / "rec" / "meta.json").read_text(encoding="utf-8"))["code_sha256"]
    res = scrub(json.loads(json.dumps(out, default=plain)), work)
    res["_code_sha256"] = code
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-gates", type=Path, default=None)
    a = ap.parse_args(argv)
    import gates

    pkg = Path(gates.__file__).resolve().parent
    if a.expect_gates is not None and pkg != Path(a.expect_gates).resolve():
        print(f"the gates package is {pkg}, not {a.expect_gates}", file=sys.stderr)
        return 2
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=False)
    res = run_all(work)
    res.pop("gates_package", None)
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
