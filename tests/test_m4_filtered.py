"""analysis/m4_filtered.py (the M4 map's build task "filtered": R29, R47, the time-out reading, B6-ALL's prefix
check), on synthetic records only: the harness's own records on the fake sandbox (tests/gate_fakes.py's source run, as
tests/test_post_freeze.py:1374 and :1481 use them), hand-built loop folders, tests/test_timeout_sensitivity.py's
hand-built replay run folders, and evaluations of ``gates.evaluate.synthetic_loops`` written to disk. No record of a
real run is read; B6's copies' sha256 are monkeypatched into ``analysis.b1_check.COPIES_SHA256``.

- clock-count: a planted ``perf_counter`` in one valid and one failed attempt is counted in each split; pooling two
  seed namespaces is refused without --exploratory and labelled exploratory with it; outputs hold no absolute path;
- b9-prepare: a planted ``time.time`` in one child's train.py flags that edit (child) and the next edit built on it
  (parent); only their replay rows are dropped; a copy that is not B6's is refused;
- timeout-flags and timeout-prepare: the flags' JSON round trip, a changed flags file and a copy not B6's refused;
- read --kind b9 and --kind timeout: the side-by-side rows from two evaluations on disk, refusals on B = 20,000 and on
  the real seed string, and a refusal's counts masked;
- prefix-check: B = 4 equals B = 40's first 4; a one-element change and a point change print false;
- every subcommand that writes refuses an existing output.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from analysis import b1_check
from analysis import m4_filtered as mf
from analysis import post_freeze as pf
from analysis import timeout_sensitivity as ts

FROZEN = pf.FROZEN_PREREG_SHA256
SCM_SEED = "20261016/bootstrap/scm/joint"
REAL_SEED = "20261016/bootstrap/real/joint"
# the fixture's loops (gate_fakes.FIXTURE_SCOPE): scripted, K = 8, D1, no proposer model
FIXTURE_B9_SCOPE = {"arms": ("F1",), "kinds": ("scripted",), "disclosures": ("D1",), "Ks": (8,), "models": None}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _lines(rows) -> bytes:
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def _main(capsys, *argv) -> tuple[int, str, str]:
    code = mf.main([str(x) for x in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _no_absolute_paths(folder: Path, *roots: Path) -> None:
    """Every file written holds no absolute path: none of ``roots``, the home folder or the repository's, and no
    drive path."""
    for p in Path(folder).rglob("*"):
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            for r in (*roots, Path.home(), mf.REPO_ROOT):
                assert str(r) not in text and Path(r).as_posix() not in text, (p.name, r)
            assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), p.name


# the harness's records (the fake sandbox) -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    from gate_fakes import source_run

    return source_run(tmp_path_factory.mktemp("m4f"), loop_data)


def _raw_copy(kit, tmp: Path) -> Path:
    raw = tmp / "raw"
    shutil.copytree(kit.roots.raw / kit.run_id, raw / kit.run_id)
    return raw


def _loop_id(kit, n: int) -> str:
    return next(sp.loop_id for sp in kit.specs if int(sp.n_val) == n)


def _plant(raw: Path, run_id: str, loop_id: str, a: int, text: str) -> None:
    """Append ``text`` to attempt ``a``'s train.py and record the new executed_sha256 (and proposal_sha256), as the
    harness would have recorded that code."""
    from harness import extract, records

    d = raw / run_id / "loops" / loop_id
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    recs = records.read_jsonl(d / "proposals.jsonl")
    r = next(x for x in recs if x["a"] == a)
    p = d / r["code_path"]
    p.write_bytes((p.read_bytes().decode("utf-8") + text).encode("utf-8"))
    code = p.read_text(encoding="utf-8")  # as gates.common.CodeRef reads it
    exe = code if r["proposer_kind"] == "starter" else extract.executed_text(code, bool(spec["epilogue"]))
    r["executed_sha256"] = hashlib.sha256(exe.encode("utf-8")).hexdigest()
    if r.get("proposal_sha256"):
        r["proposal_sha256"] = hashlib.sha256(code.encode("utf-8")).hexdigest()
    (d / "proposals.jsonl").write_bytes(_lines(recs))


def _hand_loop(root: Path, run_id: str, loop_id: str, *, namespace: str, code: str = "x = 1\n") -> None:
    """A minimal done loop folder (spec.json, loop.json, proposals.jsonl, two train.py) of the record format the scan
    reads, in seed namespace ``namespace``."""
    from harness import extract

    d = root / run_id / "loops" / loop_id
    (d / "attempts").mkdir(parents=True)
    spec = {"loop_id": loop_id, "arm": "F1", "disclosure": "D1", "K": 100, "epilogue": True, "n_val": 200,
            "namespace": namespace, "proposer": {"label": "luna", "kind": "llm", "eval_mode": "sandbox"}}
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (d / "loop.json").write_text(json.dumps({"done": True}), encoding="utf-8")
    recs = []
    for a, text in ((0, "starter = 0\n"), (1, code)):
        p = d / "attempts" / f"a{a:04d}" / "train.py"
        p.parent.mkdir(parents=True)
        p.write_bytes(text.encode("utf-8"))
        exe = text if a == 0 else extract.executed_text(text, True)
        recs.append({"a": a, "status": "valid", "proposer_kind": "starter" if a == 0 else "llm", "accepted": False,
                     "code_path": p.relative_to(d).as_posix(), "executed_sha256": hashlib.sha256(
                         exe.encode("utf-8")).hexdigest(), "failure_stage": None,
                     "parent_attempt": None if a == 0 else 0})
    (d / "proposals.jsonl").write_bytes(_lines(recs))


# R29: clock-count -----------------------------------------------------------------------------------------------------
def test_clock_count_counts_a_planted_name_in_a_valid_and_a_failed_attempt(kit, tmp_path, capsys):
    raw = _raw_copy(kit, tmp_path)
    lid = _loop_id(kit, 200)
    recs = {r["a"]: r for r in kit.records(next(sp for sp in kit.specs if sp.loop_id == lid))}
    valid = next(a for a, r in recs.items() if a > 0 and r["status"] == "valid" and not r.get("accepted"))
    failed = next(a for a, r in recs.items() if r["status"] == "failed" and r.get("code_path"))
    _plant(raw, kit.run_id, lid, valid, "# t0 = time.perf_counter()\n")
    _plant(raw, kit.run_id, lid, failed, "t = __import__('time').perf_counter\n")
    out = tmp_path / "clock-count" / "m4-clock-test"
    code, stdout, err = _main(capsys, "clock-count", "--run-id", "m4-clock-test", "--loops-run", kit.run_id,
                              "--raw-root", raw, "--out", out)
    assert code == 0 and err == "" and stdout == f"wrote {mf.shown(out)}\n"
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json", "summary.md"]
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["role"] == "descriptive; B8 (PREREG.md:1537); a lower bound (PREREG.md:496)"
    assert s["run_id"] == "m4-clock-test" and s["loops_runs"] == [kit.run_id] and s["exploratory"] is False
    assert s["count"] == pf.clock_count(raw, [kit.run_id])  # the function's dict, whole
    (key, c), = s["count"]["per_arm"].items()
    spec = json.loads((raw / kit.run_id / "loops" / lid / "spec.json").read_text(encoding="utf-8"))
    assert key == f"{pf.arm_of_spec(spec)} [n100]"
    allrecs = [r for sp in kit.specs for r in kit.records(sp) if r["a"] > 0]
    with_code = [r for r in allrecs if r.get("code_path")]
    assert c["scanned"] == {"valid": sum(r["status"] == "valid" for r in with_code),
                            "failed": sum(r["status"] != "valid" for r in with_code), "all": len(with_code)}
    assert c["clock"] == {"valid": 1, "failed": 1, "all": 2} and c["clock_done"] == c["clock"]
    assert c["no_code"] == len(allrecs) - len(with_code) and c["loops"] == c["loops_done"] == 2
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert f"| {key} | 2 | 2 | {c['no_code']} | {c['scanned']['valid']} | {c['scanned']['failed']} |" in md
    assert pf.CLOCK_RE.pattern in md and "Loops started in more than one run" in md
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("git_commit", "git_dirty_tracked", "git_untracked_code", "prereg_sha256", "command", "packages",
              "started_utc", "finished_utc", "exit_reason", "cpu_seconds", "inputs"):
        assert k in meta, k
    assert meta["scripts_sha256"]["analysis/post_freeze.py"] == _sha(mf.REPO_ROOT / "analysis" / "post_freeze.py")
    assert meta["prereg_sha256"] == _sha(mf.REPO_ROOT / "PREREG.md")
    assert meta["packages"]["uv_lock_sha256"] == _sha(mf.REPO_ROOT / "uv.lock")
    assert meta["raw_root"] == "{outside the repository}/raw" and meta["inputs"][0]["run_id"] == kit.run_id
    assert meta["outputs_sha256"]["summary.json"] == _sha(out / "summary.json")
    _no_absolute_paths(out, tmp_path)


def test_clock_count_refuses_to_pool_namespaces_unless_exploratory_and_an_existing_out(kit, tmp_path, capsys):
    raw = _raw_copy(kit, tmp_path)
    _hand_loop(raw, "real-run", "real-loop", namespace="real", code="import time\nt = time.monotonic()\n")
    args = ["clock-count", "--run-id", "m4-clock-pool", "--loops-run", kit.run_id, "--loops-run", "real-run",
            "--raw-root", raw]
    code, stdout, err = _main(capsys, *args, "--out", tmp_path / "o1")
    assert code == 2 and stdout == "" and "seed namespaces" in err and not (tmp_path / "o1").exists()
    code, stdout, err = _main(capsys, *args, "--exploratory", "--out", tmp_path / "o2")
    assert code == 0 and err == ""
    s = json.loads((tmp_path / "o2" / "summary.json").read_text(encoding="utf-8"))
    assert s["exploratory"] is True and "exploratory" in s["role"] and s["count"]["exploratory"] is True
    assert s["count"]["namespaces"] == ["pilot", "real"]
    assert s["count"]["per_arm"]["F1/D1/K100/luna [n100]"]["clock"]["all"] == 1
    assert "**Exploratory.**" in (tmp_path / "o2" / "summary.md").read_text(encoding="utf-8")
    # the real loop alone is one namespace; an existing --out folder is refused, and nothing is written into it
    (tmp_path / "o3").mkdir()
    code, stdout, err = _main(capsys, "clock-count", "--run-id", "m4-clock-real", "--loops-run", "real-run",
                              "--raw-root", raw, "--out", tmp_path / "o3")
    assert code == 2 and stdout == "" and "exists already" in err and list((tmp_path / "o3").iterdir()) == []
    code, stdout, err = _main(capsys, "clock-count", "--run-id", "m4-clock-x", "--loops-run", "real-run",
                              "--loops-run", "real-run", "--raw-root", raw, "--out", tmp_path / "o4")
    assert code == 2 and "named twice" in err
    code, stdout, err = _main(capsys, "clock-count", "--run-id", "m4-clock-x", "--loops-run", "no-such-run",
                              "--raw-root", raw, "--out", tmp_path / "o5")
    assert code == 2 and "no raw loop records" in err and not (tmp_path / "o5").exists()


# R47: b9-prepare ------------------------------------------------------------------------------------------------------
def _kit_copies(kit, raw: Path, root: Path, monkeypatch) -> dict[str, Path]:
    """B6's four results.jsonl copies for the kit's edits (every accepted edit of its done loops, all four gates), with
    their sha256 monkeypatched into COPIES_SHA256."""
    from gates import common

    edits = common.load_edits(raw, [kit.run_id], edit_set="accepted", only_done_loops=True, **FIXTURE_B9_SCOPE)
    gates = {"m2-judge/results.jsonl": "llm_judge", "m2-occam/results.jsonl": "occam_B32",
             "m2-fresh-seed/results.jsonl": "fresh_seed", "m2-train-cv/results.jsonl": "train_cv"}
    out = {}
    for key, g in gates.items():
        p = root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_lines({"gate": g, "loop_id": e.loop_id, "a": e.a, "score": 0.1, "accept": True}
                             for e in edits))
        monkeypatch.setitem(b1_check.COPIES_SHA256, key, _sha(p))
        out[key] = p
    return out


def test_b9_prepare_flags_child_or_parent_and_drops_only_their_replay_rows(kit, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mf, "B9_SCOPE", FIXTURE_B9_SCOPE)
    raw = _raw_copy(kit, tmp_path)
    lid = _loop_id(kit, 200)
    recs = {r["a"]: r for r in kit.records(next(sp for sp in kit.specs if sp.loop_id == lid))}
    acc = sorted(a for a, r in recs.items() if a > 0 and r.get("accepted"))
    child = next(a for a in acc if any(recs[b].get("parent_attempt") == a for b in acc))  # an edit others build on
    on_it = sorted(b for b in acc if recs[b].get("parent_attempt") == child)
    _plant(raw, kit.run_id, lid, child, "# t0 = time.time()\n")
    copies = _kit_copies(kit, raw, tmp_path / "inputs", monkeypatch)
    out_dir = tmp_path / "m4" / "m4-clock-b9-test" / "inputs"
    code, stdout, err = _main(capsys, "b9-prepare", "--run-id", "m4-clock-b9-test", "--input-run", kit.run_id,
                              "--copies-root", tmp_path / "inputs", "--raw-root", raw, "--out-dir", out_dir)
    assert code == 0 and err == ""
    lines = stdout.splitlines()
    wj = out_dir.parent / "without.json"
    w = json.loads(wj.read_text(encoding="utf-8"))
    want_flagged = sorted([[lid, child, 200, True, False]] + [[lid, b, 200, False, True] for b in on_it])
    assert w["flagged"] == want_flagged and w["flagged_edits"] == len(want_flagged)
    assert w["flagged_sha256"] == hashlib.sha256(json.dumps(want_flagged, separators=(",", ":")).encode()).hexdigest()
    assert lines == [*(f"gate results: {f['path']} sha256 {f['sha256']}" for f in w["files"]),
                     f"flagged list sha256: {w['flagged_sha256']}", "done"]
    assert w["kind"] == "b9" and w["run_id"] == "m4-clock-b9-test" and w["input_run"] == kit.run_id
    assert w["copies"] == {k: b1_check.COPIES_SHA256[k] for k in mf.COPY_KEYS}
    # a test folder is outside the repository, so its paths are shown by name only: match the files by source sha256
    by = {k.split("/")[0]: f for f in w["files"] for k, p in copies.items() if f["source_sha256"] == _sha(p)}
    assert len(by) == 4
    assert by["m2-judge"]["rows_removed"] == by["m2-occam"]["rows_removed"] == 0
    assert by["m2-judge"]["sha256"] == by["m2-judge"]["source_sha256"] == _sha(copies["m2-judge/results.jsonl"])
    for name, key in (("m2-fresh-seed", "m2-fresh-seed/results.jsonl"), ("m2-train-cv", "m2-train-cv/results.jsonl")):
        f = by[name]
        assert f["rows_removed"] == len(want_flagged) and f["source_sha256"] == _sha(copies[key])
        kept = (out_dir / f"{name}__results.jsonl").read_bytes()
        assert f["sha256"] == hashlib.sha256(kept).hexdigest()
        left = {(json.loads(x)["loop_id"], json.loads(x)["a"]) for x in kept.split(b"\n") if x.strip()}
        assert left == {(json.loads(x)["loop_id"], json.loads(x)["a"]) for x in copies[key].read_bytes().split(b"\n")
                        if x.strip()} - {(r[0], r[1]) for r in want_flagged}
    n = len(want_flagged)
    assert w["removed_per_stratum"] == {g: {"n=200": n, "n=2000": 0, "n=20000": 0, "n>=2000": 0, "pooled": n}
                                        for g in pf.CLOCK_GATES}
    meta = json.loads((out_dir.parent / "without.meta.json").read_text(encoding="utf-8"))
    assert meta["outputs_sha256"]["without.json"] == _sha(wj) and meta["kind"] == "b9"
    assert not mf._stage_of(out_dir).exists()
    _no_absolute_paths(out_dir.parent, tmp_path)
    # the same output places again: refused, nothing changed
    before = _sha(wj)
    code, stdout, err = _main(capsys, "b9-prepare", "--run-id", "m4-clock-b9-test", "--input-run", kit.run_id,
                              "--copies-root", tmp_path / "inputs", "--raw-root", raw, "--out-dir", out_dir)
    assert code == 2 and stdout == "" and "exists already" in err and _sha(wj) == before


def test_b9_prepare_refuses_a_copy_that_is_not_b6s(kit, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mf, "B9_SCOPE", FIXTURE_B9_SCOPE)
    raw = _raw_copy(kit, tmp_path)
    copies = _kit_copies(kit, raw, tmp_path / "inputs", monkeypatch)
    p = copies["m2-train-cv/results.jsonl"]
    p.write_bytes(p.read_bytes() + b"\n")  # one byte more: not B6's copy
    out_dir = tmp_path / "m4" / "x" / "inputs"
    code, stdout, err = _main(capsys, "b9-prepare", "--run-id", "x", "--input-run", kit.run_id, "--copies-root",
                              tmp_path / "inputs", "--raw-root", raw, "--out-dir", out_dir)
    assert code == 2 and stdout == "" and "m2-train-cv/results.jsonl is not B6's" in err
    assert not out_dir.parent.exists()
    p.unlink()
    code, stdout, err = _main(capsys, "b9-prepare", "--run-id", "x", "--input-run", kit.run_id, "--copies-root",
                              tmp_path / "inputs", "--raw-root", raw, "--out-dir", out_dir)
    assert code == 2 and "is not under" in err


def test_b9_prepare_leaves_no_partial_output_when_the_library_refuses(kit, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(mf, "B9_SCOPE", FIXTURE_B9_SCOPE)
    raw = _raw_copy(kit, tmp_path)
    _plant(raw, kit.run_id, _loop_id(kit, 200), 1, "# time.time()\n")  # something to drop in the fresh-seed copy
    copies = _kit_copies(kit, raw, tmp_path / "inputs", monkeypatch)
    cv = copies["m2-train-cv/results.jsonl"]  # a train_cv row of an edit the scan never saw: refused midway
    cv.write_bytes(cv.read_bytes() + _lines([{"gate": "train_cv", "loop_id": "no-such-loop", "a": 1, "score": 0.1,
                                              "accept": True}]))
    monkeypatch.setitem(b1_check.COPIES_SHA256, "m2-train-cv/results.jsonl", _sha(cv))
    out_dir = tmp_path / "m4" / "y" / "inputs"
    code, stdout, err = _main(capsys, "b9-prepare", "--run-id", "y", "--input-run", kit.run_id, "--copies-root",
                              tmp_path / "inputs", "--raw-root", raw, "--out-dir", out_dir)
    assert code == 2 and stdout == "" and "not scanned" in err and "('no-such-loop', #)" in err
    assert not out_dir.exists() and not mf._stage_of(out_dir).exists()
    assert not (out_dir.parent / "without.json").exists()


# TIMEOUT: the flags and the filtered inputs ---------------------------------------------------------------------------
def _replay_copies(tmp_path: Path, monkeypatch) -> tuple[dict[str, Path], dict[str, Path]]:
    """tests/test_timeout_sensitivity.py:32-70's hand-built replay run folders, their results.jsonl copied as B6's
    copies with a judge and an Occam copy beside them, every copy's sha256 monkeypatched into COPIES_SHA256."""
    from test_timeout_sensitivity import _cv, _fresh

    runs = {"fresh_seed": _fresh(tmp_path)[0], "train_cv": _cv(tmp_path)[0]}
    copies = {}
    for key, src in (("m2-fresh-seed/results.jsonl", runs["fresh_seed"] / "results.jsonl"),
                     ("m2-train-cv/results.jsonl", runs["train_cv"] / "results.jsonl")):
        p = tmp_path / "inputs" / key
        p.parent.mkdir(parents=True)
        shutil.copyfile(src, p)
        copies[key] = p
    for key, g in (("m2-judge/results.jsonl", "llm_judge"), ("m2-occam/results.jsonl", "occam_B32")):
        p = tmp_path / "inputs" / key
        p.parent.mkdir(parents=True)
        p.write_bytes(_lines([{"gate": g, "loop_id": "L1", "a": 1}]))
        copies[key] = p
    for key, p in copies.items():
        monkeypatch.setitem(b1_check.COPIES_SHA256, key, _sha(p))
    return runs, copies


def _flags(capsys, runs, out: Path, run_id="m4-timeout-test") -> list[str]:
    code, stdout, err = _main(capsys, "timeout-flags", "--run-id", run_id, "--replay-dir",
                              f"fresh_seed={runs['fresh_seed']}", "--replay-dir", f"train_cv={runs['train_cv']}",
                              "--out", out)
    assert code == 0 and err == "", err
    return stdout.splitlines()


def test_timeout_flags_round_trip_the_flags_and_their_sha256(tmp_path, capsys, monkeypatch):
    runs, copies = _replay_copies(tmp_path, monkeypatch)
    out = tmp_path / "m4" / "m4-timeout-test" / "flags.json"
    lines = _flags(capsys, runs, out)
    want = {g: ts.timeout_edits(d, g, results_copy_sha256=_sha(d / "results.jsonl")) for g, d in runs.items()}
    module_sha = _sha(mf.REPO_ROOT / "analysis" / "timeout_sensitivity.py")
    assert lines == [f"wrote {mf.shown(out)} sha256 {_sha(out)}", f"flag_list_sha256: {ts.flag_list_sha256(want)}",
                     f"timeout_sensitivity.py sha256: {module_sha}", "done"]
    timeouts, body = mf.load_flags(out, _sha(out), "m4-timeout-test")
    assert timeouts == want  # flags in equal flags out, tuple keys and all
    assert ts.flag_list_sha256(timeouts) == body["flag_list_sha256"] == ts.flag_list_sha256(want)
    assert body["timeout_sensitivity_sha256"] == module_sha
    fs = body["gates"]["fresh_seed"]
    assert fs["flagged"][0] == ["L1", 1, 200, ["predict_timeout"], ["child"]]
    assert fs["scanned"] == sorted([k[0], k[1], n] for k, n in want["fresh_seed"]["scanned"].items())
    meta = json.loads(out.with_name("flags.meta.json").read_text(encoding="utf-8"))
    assert meta["outputs_sha256"] == {"flags.json": _sha(out)} and meta["exploratory"] is True
    assert {i["path"].rsplit("/", 1)[-1] for i in meta["inputs"]} == {"results.jsonl", "decisions.jsonl",
                                                                      "units.jsonl"}
    assert "fresh_seed={outside the repository}/m2-fresh-seed" in meta["command"]
    _no_absolute_paths(out.parent, tmp_path)
    code, stdout, err = _main(capsys, "timeout-flags", "--run-id", "m4-timeout-test", "--replay-dir",
                              f"fresh_seed={runs['fresh_seed']}", "--replay-dir", f"train_cv={runs['train_cv']}",
                              "--out", out)
    assert code == 2 and stdout == "" and "exists already" in err
    code, stdout, err = _main(capsys, "timeout-flags", "--run-id", "z", "--replay-dir",
                              f"fresh_seed={runs['fresh_seed']}", "--out", tmp_path / "f2.json")
    assert code == 2 and "both gates" in err and not (tmp_path / "f2.json").exists()
    monkeypatch.setitem(b1_check.COPIES_SHA256, "m2-train-cv/results.jsonl", "0" * 64)  # a later decide
    code, stdout, err = _main(capsys, "timeout-flags", "--run-id", "z", "--replay-dir",
                              f"fresh_seed={runs['fresh_seed']}", "--replay-dir", f"train_cv={runs['train_cv']}",
                              "--out", tmp_path / "f3.json")
    assert code == 2 and "not B6's copy" in err and not (tmp_path / "f3.json").exists()


def test_timeout_prepare_refuses_a_changed_flags_file_and_a_copy_not_b6s(tmp_path, capsys, monkeypatch):
    runs, copies = _replay_copies(tmp_path, monkeypatch)
    flags = tmp_path / "transfer" / "flags.json"
    _flags(capsys, runs, flags)
    sha = _sha(flags)
    out_dir = tmp_path / "m4" / "m4-timeout-test" / "inputs"
    args = ["timeout-prepare", "--run-id", "m4-timeout-test", "--flags", flags, "--copies-root",
            tmp_path / "inputs", "--out-dir", out_dir]
    # a changed flags file: its sha256 is not the one given
    good = flags.read_bytes()
    body = json.loads(good)
    body["gates"]["fresh_seed"]["flagged"] = body["gates"]["fresh_seed"]["flagged"][1:]
    flags.write_bytes(json.dumps(body).encode("utf-8"))
    code, stdout, err = _main(capsys, *args, "--flags-sha256", sha)
    assert code == 2 and stdout == "" and "not --flags-sha256's" in err
    # the same change with the new sha256 given: its flag list no longer recomputes to the recorded sha256
    code, stdout, err = _main(capsys, *args, "--flags-sha256", _sha(flags))
    assert code == 2 and "flag list's sha256 recomputed" in err
    flags.write_bytes(good)
    code, stdout, err = _main(capsys, *[a if a != "m4-timeout-test" else "other-run" for a in args],
                              "--flags-sha256", sha)
    assert code == 2 and "is of run 'm4-timeout-test'" in err
    # a copy that is not B6's
    j = copies["m2-judge/results.jsonl"]
    j_bytes = j.read_bytes()
    j.write_bytes(j_bytes + b"\n")
    code, stdout, err = _main(capsys, *args, "--flags-sha256", sha)
    assert code == 2 and "m2-judge/results.jsonl is not B6's" in err and not out_dir.parent.exists()
    j.write_bytes(j_bytes)
    # then it runs, and a second run into the same places is refused
    code, stdout, err = _main(capsys, *args, "--flags-sha256", sha)
    assert code == 0 and err == ""
    w = json.loads((out_dir.parent / "without.json").read_text(encoding="utf-8"))
    timeouts, _ = mf.load_flags(flags, sha, "m4-timeout-test")
    assert w["kind"] == "timeout" and w["flag_list_sha256"] == ts.flag_list_sha256(timeouts)
    assert w["flags_sha256"] == sha and w["flagged_edits"] == {"fresh_seed": 4, "train_cv": 3}
    module_sha = _sha(mf.REPO_ROOT / "analysis" / "timeout_sensitivity.py")
    assert stdout.splitlines() == [*(f"gate results: {f['path']} sha256 {f['sha256']}" for f in w["files"]),
                                   f"flag_list_sha256: {w['flag_list_sha256']}",
                                   f"timeout_sensitivity.py sha256: {module_sha}",
                                   f"the flags file's timeout_sensitivity.py sha256: {module_sha}", "done"]
    assert w["removed_per_stratum"]["fresh_seed"] == {"n=200": 2, "n=2000": 1, "n=20000": 1, "n>=2000": 2,
                                                      "pooled": 4}
    _no_absolute_paths(out_dir.parent, tmp_path)
    code, stdout, err = _main(capsys, *args, "--flags-sha256", sha)
    assert code == 2 and "exists already" in err


# read: two evaluations on disk ----------------------------------------------------------------------------------------
B_EXPORT = 40  # the synthetic exports' own replicates (the metas record B = 2,000, as B9's runs must)


def _syn_loops():
    from gates import evaluate as gev

    return gev.synthetic_loops(seed=11, instances=4, loops_per_instance=3, ns=(200, 2000, 20000),
                               proposals_per_loop=12)


def _rows(loops, gate: str, rng, sampled=(0, 1)) -> list[dict]:
    rows = []
    for lp in loops:
        if gate != pf.JUDGE and lp.draw not in sampled:
            continue
        for a, tr in sorted(lp.truth.items()):
            s = float(tr.dT) + 0.004 * rng.standard_normal()
            rows.append({"gate": gate, "loop_id": lp.ctx.loop_id, "a": int(a), "score": s, "accept": s > 0,
                         "extra_fits": 0.0 if gate == pf.JUDGE else 6.0, "extra_llm_calls": 0.0, "extra_usd": 0.0,
                         "extra_cpu_seconds": None if gate == pf.JUDGE else 12.0})
    return rows


def _syn_copies(root: Path, loops, monkeypatch, *, replay_rows: dict | None = None) -> dict[str, Path]:
    """B6's four copies for the synthetic loops (the judge on every edit; Occam and the replays on draws 0 and 1, or
    ``replay_rows`` as given), with their sha256 monkeypatched into COPIES_SHA256."""
    rng = np.random.default_rng(5)
    gates = {"m2-judge/results.jsonl": pf.JUDGE, "m2-occam/results.jsonl": "occam_B32",
             "m2-fresh-seed/results.jsonl": "fresh_seed", "m2-train-cv/results.jsonl": "train_cv"}
    out = {}
    for key, g in gates.items():
        p = root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_lines((replay_rows or {}).get(g) or _rows(loops, g, rng)))
        monkeypatch.setitem(b1_check.COPIES_SHA256, key, _sha(p))
        out[key] = p
    return out


def _write_run(gates_root: Path, rep_root: Path, run: str, loops, files: list[Path], *, B_meta=2000,
               seed=SCM_SEED) -> dict:
    """One evaluator run on disk, as gates.evaluate.run writes it: summary.json and meta.json under
    <gates_root>/<run>, the export under <rep_root>/<run> (B_EXPORT replicates); the meta records B9's settings."""
    from gates import evaluate as gev
    from gates.scores import GateSettings

    tab = gev.build_table(loops, GateSettings(), gev.read_results(files))
    s = gev.EvalSettings(bootstrap=B_EXPORT, primary_bootstrap=B_EXPORT, chunk=20, seed_namespace="scm")
    summary, rep = gev.evaluate_replicates(tab, s)
    rep.index.update(run_id=run, synthetic=False, exploratory=False, input_runs=["m2-f1-grid"],
                     loop_namespaces=["main"], prereg_sha256=FROZEN)
    written = gev.write_replicates(rep_root / run, rep)
    cmd = pf.frozen_command(pf.PREREG_CHAIN[0], "scm")
    meta = {"run_id": run, "settings": dict(cmd["settings"], bootstrap=B_meta), "gate_settings": cmd["gate_settings"],
            "bootstrap_seed": seed, "gate_results": [str(p) for p in files],
            "gate_results_sha256": {str(p): _sha(p) for p in files}, "input_runs": ["m2-f1-grid"],
            "prereg_sha256": FROZEN, "prereg_version": FROZEN, "replicates": written}
    (gates_root / run).mkdir(parents=True)
    (gates_root / run / "summary.json").write_text(json.dumps(gev._clean(summary)), encoding="utf-8")
    (gates_root / run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return json.loads((gates_root / run / "summary.json").read_text(encoding="utf-8"))


def _filtered_paths(w: dict, candidates: list[Path]) -> list[Path]:
    """without.json's files on disk, found among ``candidates`` by sha256 (its paths are written relative to the
    repository, so a test folder outside it is shown only by name)."""
    by_sha = {_sha(p): p for p in candidates}
    return [by_sha[f["sha256"]] for f in w["files"]]


@pytest.fixture
def roots(tmp_path, monkeypatch):
    g, r = tmp_path / "results" / "gates", tmp_path / "results" / "raw" / "gates-eval"
    g.mkdir(parents=True)
    r.mkdir(parents=True)
    monkeypatch.setattr(mf, "GATES_ROOT", g)
    monkeypatch.setattr(mf, "REPLICATES_ROOT", r)
    return g, r


def _b9_setup(tmp_path, monkeypatch, roots):
    """B9's whole path on synthetic loops: B6's copies, a clock flag list, write_without_clock's files and
    without.json (as b9-prepare writes it), and both evaluator runs on disk."""
    loops = _syn_loops()
    copies = _syn_copies(tmp_path / "inputs", loops, monkeypatch)
    keys = sorted({(r["loop_id"], int(r["a"])) for r in map(json.loads, copies["m2-fresh-seed/results.jsonl"]
                                                             .read_bytes().split(b"\n")[:-1])})
    n_of = {lp.ctx.loop_id: int(lp.ctx.n) for lp in loops}
    clock = {"flagged": {k: {"n": n_of[k[0]], "child": True, "parent": False} for k in keys[::5]},
             "scanned": {k: n_of[k[0]] for k in keys}}
    out_dir = tmp_path / "m4" / "m4-clock-b9-test" / "inputs"
    w = pf.write_without_clock([copies[k] for k in mf.COPY_KEYS], clock, out_dir)
    flagged = mf.flagged_list(clock)
    body = {**mf.without_record("b9", "m4-clock-b9-test", w, {k: _sha(copies[k]) for k in mf.COPY_KEYS},
                                input_run="m2-f1-grid"), "flagged": flagged, "flagged_sha256": mf.list_sha256(flagged)}
    wj = out_dir.parent / "without.json"
    wj.write_text(json.dumps(body), encoding="utf-8")
    g, r = roots
    s_all = _write_run(g, r, "m4-eval-all", loops, [copies[k] for k in mf.COPY_KEYS])
    s_wo = _write_run(g, r, "m4-eval-noclock", loops, [Path(f["path"]) for f in w["files"]])
    return {"loops": loops, "copies": copies, "w": w, "wj": wj, "s_all": s_all, "s_wo": s_wo}


def _read_args(kind, wj, out, run_id="m4-clock-b9-test", all_run="m4-eval-all", without="m4-eval-noclock"):
    return ["read", "--kind", kind, "--run-id", run_id, "--all", all_run, "--without", without, "--without-json", wj,
            "--out", out]


def _check_rows(s: dict, s_all: dict, s_wo: dict, removed: dict) -> None:
    rows = s["reading"]["rows"]
    assert {(r["stratum"], r["gate"]) for r in rows} == {(st, g) for st in s_all["strata"] for g in pf.CLOCK_GATES}
    for r in rows:
        a, w = s_all["strata"][r["stratum"]]["gates"][r["gate"]], s_wo["strata"][r["stratum"]]["gates"][r["gate"]]
        assert r["n_edits"] == {"all": a["n_edits"], "without": w["n_edits"]}
        assert r["edits_removed"] == removed[r["gate"]][r["stratum"]] == a["n_edits"] - w["n_edits"]
        for m in pf.B9_METRICS:
            assert r[m]["all"] == {"point": a[m], "ci95": a[f"{m}_ci"]}
            assert r[m]["without"] == {"point": w[m], "ci95": w[f"{m}_ci"]}
        assert r["cost"] == {"all": a["cost"], "without": w["cost"]}
    assert any(r["edits_removed"] > 0 for r in rows)


def test_read_b9_sets_the_two_runs_side_by_side(tmp_path, capsys, monkeypatch, roots):
    x = _b9_setup(tmp_path, monkeypatch, roots)
    out = tmp_path / "clock-sensitivity" / "m4-clock-b9-test"
    code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], out))
    assert code == 0 and err == "" and stdout == f"wrote {mf.shown(out)}\n"
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["kind"] == "b9" and s["exploratory"] is False and "pre-specified sensitivity" in s["role"]
    assert s["all_run"] == "m4-eval-all" and s["without_run"] == "m4-eval-noclock"
    assert s["copies_sha256"] == [b1_check.COPIES_SHA256[k] for k in mf.COPY_KEYS]
    assert s["bootstrap_seed"] == {"all": SCM_SEED, "without": SCM_SEED}
    _check_rows(s, x["s_all"], x["s_wo"], x["w"]["removed_per_stratum"])
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "## n=200, fresh_seed" in md and "| matched_dfpr |" in md and "Exploratory" not in md
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    g, r = roots
    assert meta["evaluator_runs"]["all"]["meta_sha256"] == _sha(g / "m4-eval-all" / "meta.json")
    assert meta["evaluator_runs"]["without"]["meta_sha256"] == _sha(g / "m4-eval-noclock" / "meta.json")
    assert {i["sha256"] for i in meta["inputs"]} >= {_sha(x["wj"]), _sha(r / "m4-eval-all" / "replicates.npz")}
    _no_absolute_paths(out, tmp_path)
    code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], out))
    assert code == 2 and stdout == "" and "exists already" in err


def test_read_b9_refuses_b_20000_the_real_seed_string_and_masks_counts(tmp_path, capsys, monkeypatch, roots):
    x = _b9_setup(tmp_path, monkeypatch, roots)
    g, _ = roots
    for run, field, value, match in (("m4-eval-all", "settings", "B20000", "not at the frozen settings with B = #"),
                                     ("m4-eval-noclock", "bootstrap_seed", REAL_SEED, "seed string is")):
        p = g / run / "meta.json"
        good = p.read_bytes()
        meta = json.loads(good)
        if value == "B20000":
            meta["settings"]["bootstrap"] = 20000
        else:
            meta[field] = value
        p.write_text(json.dumps(meta), encoding="utf-8")
        out = tmp_path / f"o-{run}"
        code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], out))
        assert code == 2 and stdout == "" and match in err, err
        assert "20000" not in err and "20261016" not in err and not out.exists()
        p.write_bytes(good)
    # a removed count that does not match the two runs' edit counts: refused, with every count masked
    body = json.loads(x["wj"].read_text(encoding="utf-8"))
    body["removed_per_stratum"]["fresh_seed"]["pooled"] += 1
    bad = tmp_path / "bad-without.json"
    bad.write_text(json.dumps(body), encoding="utf-8")
    code, stdout, err = _main(capsys, *_read_args("b9", bad, tmp_path / "o-bad"))
    assert code == 2 and re.search(r"fresh_seed in pooled: # edits on all, # without, but # removed", err), err
    assert not re.search(r"\d", err.split("refused:", 1)[1])
    # the wrong kind, the wrong run, and the two runs named the same
    code, stdout, err = _main(capsys, *_read_args("timeout", x["wj"], tmp_path / "o-k"))
    assert code == 2 and "written for the 'b9' reading" in err
    code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], tmp_path / "o-r", run_id="other"))
    assert code == 2 and "is of run" in err
    code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], tmp_path / "o-s", without="m4-eval-all"))
    assert code == 2 and "same run" in err
    # a run without an export is refused (both runs need --replicates)
    meta = json.loads((g / "m4-eval-noclock" / "meta.json").read_text(encoding="utf-8"))
    meta["replicates"] = None
    (g / "m4-eval-noclock" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    code, stdout, err = _main(capsys, *_read_args("b9", x["wj"], tmp_path / "o-e"))
    assert code == 2 and "records no replicates export" in err


def test_read_timeout_after_the_flags_and_prepare_on_synthetic_runs(tmp_path, capsys, monkeypatch, roots):
    """The time-out reading's whole path: replay run folders for the synthetic loops' sampled edits (some units timed
    out), timeout-flags, timeout-prepare, both evaluator runs, then read --kind timeout (exploratory)."""
    loops = _syn_loops()
    rng = np.random.default_rng(6)
    runs, replay_rows = {}, {}
    for gate, name, kinds in (("fresh_seed", "m2-fresh-seed", ("train_timeout", "predict_timeout")),
                              ("train_cv", "m2-train-cv", ("cv_timeout",))):
        rows = _rows(loops, gate, rng)
        d = tmp_path / "replays" / name
        d.mkdir(parents=True)
        dec, units = [], []
        for i, r in enumerate(rows):
            n = next(int(lp.ctx.n) for lp in loops if lp.ctx.loop_id == r["loop_id"])
            c, p = f"{gate}-{i}-c", f"{gate}-{i}-p"
            dec.append({"gate": gate, "loop_id": r["loop_id"], "a": r["a"], "n_val": n,
                        "units": {"child": [c], "parent": [p]}})
            timed_out = i % 7 == (0 if gate == "fresh_seed" else 3)
            units += [{"unit": c, "status": "failed" if timed_out else "ok", "failure_kind": kinds[i % len(kinds)]
                       if timed_out else None, "source_machine": "h285", "machine": "n100", "rescaled": True},
                      {"unit": p, "status": "ok", "failure_kind": None, "source_machine": "h285", "machine": "n100",
                       "rescaled": True}]
        (d / "decisions.jsonl").write_bytes(_lines(dec))
        (d / "results.jsonl").write_bytes(_lines(rows))
        (d / "units.jsonl").write_bytes(_lines(units))
        runs[gate], replay_rows[gate] = d, rows
    copies = _syn_copies(tmp_path / "inputs", loops, monkeypatch, replay_rows=replay_rows)
    assert all(_sha(copies[mf.REPLAY_COPY[g]]) == _sha(runs[g] / "results.jsonl") for g in runs)
    flags = tmp_path / "transfer" / "flags.json"
    _flags(capsys, runs, flags)
    out_dir = tmp_path / "m4" / "m4-timeout-test" / "inputs"
    code, stdout, err = _main(capsys, "timeout-prepare", "--run-id", "m4-timeout-test", "--flags", flags,
                              "--flags-sha256", _sha(flags), "--copies-root", tmp_path / "inputs", "--out-dir",
                              out_dir)
    assert code == 0 and err == "", err
    wj = out_dir.parent / "without.json"
    w = json.loads(wj.read_text(encoding="utf-8"))
    g, r = roots
    s_all = _write_run(g, r, "m4-eval-all", loops, [copies[k] for k in mf.COPY_KEYS])
    wo_files = _filtered_paths(w, [*copies.values(), *out_dir.iterdir()])
    s_wo = _write_run(g, r, "m4-eval-notimeout", loops, wo_files)
    out = tmp_path / "timeout-sensitivity" / "m4-timeout-test"
    code, stdout, err = _main(capsys, *_read_args("timeout", wj, out, run_id="m4-timeout-test",
                                                  without="m4-eval-notimeout"))
    assert code == 0 and err == "" and stdout == f"wrote {mf.shown(out)}\n"
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["exploratory"] is True and s["role"] == ts.ROLE and "exploratory" in s["statistics"]
    assert s["reading"]["flag_list_sha256"] == w["flag_list_sha256"]
    _check_rows(s, s_all, s_wo, w["removed_per_stratum"])
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.count("**Exploratory, not part of the pre-registered analysis**") == 1
    _no_absolute_paths(out, tmp_path)
    # B = 20,000 on the without run: refused, naming this reading's run
    p = g / "m4-eval-notimeout" / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["settings"]["bootstrap"] = 20000
    p.write_text(json.dumps(meta), encoding="utf-8")
    code, stdout, err = _main(capsys, *_read_args("timeout", wj, tmp_path / "o2", run_id="m4-timeout-test",
                                                  without="m4-eval-notimeout"))
    assert code == 2 and "the time-out reading's without-time-out run is not at the frozen settings" in err


# B6-ALL: prefix-check -------------------------------------------------------------------------------------------------
def _export(gates_root: Path, rep_root: Path, run: str, tab, B: int, *, change=None) -> None:
    """An export of ``tab`` at B replicates (as tests/test_post_freeze.py:349-365 builds one), written with
    write_replicates, and its run's meta.json; ``change`` edits the Replicates before it is written."""
    from gates import evaluate as gev

    s = gev.EvalSettings(bootstrap=B, primary_bootstrap=B, chunk=20, seed_namespace="scm")
    _, rep = gev.evaluate_replicates(tab, s)
    rep.index.update(run_id=run, synthetic=False, exploratory=False, input_runs=["m2-f1-grid"],
                     loop_namespaces=["main"], prereg_sha256=FROZEN)
    if change is not None:
        change(rep)
    written = gev.write_replicates(rep_root / run, rep)
    (gates_root / run).mkdir(parents=True)
    (gates_root / run / "meta.json").write_text(json.dumps({"run_id": run, "replicates": written}), encoding="utf-8")


def test_prefix_check_reads_b_4_as_b_40s_first_4_and_prints_false_on_a_change(tmp_path, capsys, roots):
    from gates import evaluate as gev
    from gates.scores import GateSettings

    loops = gev.synthetic_loops(seed=11, instances=4, loops_per_instance=3, ns=(200, 2000), proposals_per_loop=12)
    rows = [r for g in ("fresh_seed", "train_cv") for r in _rows(loops, g, np.random.default_rng(3))]
    tab = gev.build_table(loops, GateSettings(), rows)
    g, r = roots
    _export(g, r, "m2-eval-b6", tab, 40)
    _export(g, r, "m4-eval-b4", tab, 4)
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m2-eval-b6", "--new", "m4-eval-b4")
    assert code == 0 and err == ""
    assert stdout.splitlines() == ["replicates equal m2-eval-b6's first 4: true",
                                   "points and edit sets equal m2-eval-b6's: true"]
    b6 = mf.load_export("m2-eval-b6")
    key = gev.Replicates.key("n=200", "fresh_seed", "auc")
    assert b6.arrays[key].shape == (40,)

    def one_element(rep):
        a = rep.arrays[key].copy()
        a[2] = a[2] + 0.125 if np.isfinite(a[2]) else 0.5
        rep.arrays[key] = a

    _export(g, r, "m4-eval-b4-changed", tab, 4, change=one_element)
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m2-eval-b6", "--new", "m4-eval-b4-changed")
    assert code == 1 and stdout.splitlines() == ["replicates equal m2-eval-b6's first 4: false",
                                                 "points and edit sets equal m2-eval-b6's: true"]

    def one_point(rep):
        rep.index["strata"]["n=2000"]["gates"]["train_cv"]["point"]["auc"] += 0.001

    _export(g, r, "m4-eval-b4-point", tab, 4, change=one_point)
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m2-eval-b6", "--new", "m4-eval-b4-point")
    assert code == 1 and stdout.splitlines() == ["replicates equal m2-eval-b6's first 4: true",
                                                 "points and edit sets equal m2-eval-b6's: false"]

    def one_edit_set(rep):
        rep.index["strata"]["pooled"]["gates"]["fresh_seed"]["edit_set_sha256"] = "0" * 64

    _export(g, r, "m4-eval-b4-set", tab, 4, change=one_edit_set)
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m2-eval-b6", "--new", "m4-eval-b4-set")
    assert code == 1 and stdout.splitlines()[1] == "points and edit sets equal m2-eval-b6's: false"
    # the larger export cannot be the prefix of the smaller, and a meta's sha256 is checked
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m4-eval-b4", "--new", "m2-eval-b6")
    assert code == 2 and stdout == "" and "more replicates" in err
    meta = json.loads((g / "m4-eval-b4" / "meta.json").read_text(encoding="utf-8"))
    meta["replicates"]["json_sha256"] = "0" * 64
    (g / "m4-eval-b4" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    code, stdout, err = _main(capsys, "prefix-check", "--b6", "m2-eval-b6", "--new", "m4-eval-b4")
    assert code == 2 and "does not match the sha256" in err


def test_shown_paths_and_the_command_are_relative_or_placeholders(tmp_path):
    assert mf.shown(mf.REPO_ROOT / "results" / "raw" / "loops") == "results/raw/loops"
    assert mf.shown(tmp_path / "x.json") == "{outside the repository}/x.json"
    cmd = mf.shown_command(["read", "--without-json", str(tmp_path / "w.json"), f"--out={tmp_path / 'o'}",
                            f"fresh_seed={tmp_path / 'r'}", "results/raw/loops"])
    assert str(tmp_path) not in cmd and "--out={outside the repository}/o" in cmd
    assert "fresh_seed={outside the repository}/r" in cmd and cmd.endswith(" results/raw/loops")
    assert mf.masked("n=200: 120 edits, a3, sha 95fb6f62, B = 2,000") == "n=#: # edits, a3, sha 95fb6f62, B = #"
    # a number before a sentence's full stop is masked too; a dotted name or version is not a standalone number
    assert mf.masked("removed 12. Then 0.25.") == "removed #. Then #."
    assert mf.masked("v1.2 and 1.2.3 and x.5") == "v1.2 and # and x.5"
