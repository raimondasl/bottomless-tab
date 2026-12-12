"""The TabICL family-fit anchor (PREREG section 5.1): ``anchor/run_anchor.py`` (the host driver, main environment) and
``anchor/fit_predict.py`` (the model side's file protocol), with a stub model and a synthetic seed, and
``anchor/report.py`` (R33's export and combine) on synthetic lines. tabicl and torch are never imported: they are not
in the main environment at all, which a test checks. Synthetic data only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from analysis import g3_screen as gs
from analysis import loop_summary as ls
from analysis import post_freeze as pf
from anchor import fit_predict as fp
from anchor import report as rp
from anchor import run_anchor as ra
from bottomless import draws, pcache, risk
from bottomless.generator import GeneratorConfig, generate
from bottomless.seeds import REPO_ROOT, fingerprint

ROWS, CHUNK = 2000, 500  # private rows and chunk size of the synthetic instance (4 chunks)
R_REF, T_START = 0.40, 0.60  # the synthetic reference pair


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("anchor")
    key_hex = hashlib.sha256(b"bottomless anchor test seed (synthetic)").hexdigest()  # 32 bytes, not the master seed
    seed_file = root / "test_seed"
    seed_file.write_text(key_hex + "\n")
    key = bytes.fromhex(key_hex)
    inst = generate(key, "anchor-test-0", GeneratorConfig(n_classes=2))
    proot = root / "pcache"
    pcache.build(inst, key, "private", rows=ROWS, chunk=1000, root=proot)
    return {"root": root, "seed_file": seed_file, "key": key, "inst": inst, "proot": proot}


def _ref_root(tmp_path, inst, **over):
    run = tmp_path / "ref" / "ref-hpo-test"
    run.mkdir(parents=True)
    pair = {"pair": "x", "namespace": "main", "instance_id": inst.instance_id, "draw": 0,
            "card_hash": inst.card_hash(), "status": "ok", "R_ref": R_REF, "R_ref_se": 0.001, "T_start": T_START,
            "T_start_se": 0.002, "n_private": ROWS, "ref_entry": "tpe:lgbm", "headroom": T_START - R_REF, **over}
    (run / "pairs-main-w0.jsonl").write_text(json.dumps(pair) + "\n")
    return tmp_path / "ref"


def _factory(calls=None):
    def make(seed):
        if calls is not None:
            calls.append(seed)
        return LogisticRegression(max_iter=2000, random_state=int(seed))
    return make


def _session(s, tmp_path, ref_root, *, runner=None, prober=None, loader=None, chunks_per_session=1, **kw):
    """One driver session with the stub model run in process (the file protocol of the model side)."""
    runner = runner or (lambda work, secs: fp.predict_session(work, _factory(), max_seconds=secs,
                                                              max_chunks=chunks_per_session))
    loader = loader or (lambda inst: pcache.load(inst, s["key"], "private", rows=ROWS, root=s["proot"]))
    return ra.run(run_id="anchor-test", key_file=s["seed_file"], instances=[s["inst"]], out=tmp_path / "out",
                  work_root=tmp_path / "work", ref_root=ref_root, ref_runs=None, max_seconds=600.0, runner=runner,
                  prober=prober or (lambda: {"ok": True, "stub": True}), private_loader=loader,
                  expect_fingerprint=fingerprint(s["key"]), chunk_rows=CHUNK, command="test", **kw)


def test_resumable_end_to_end_with_a_stub_model(setup, tmp_path):
    s, inst = setup, setup["inst"]
    ref_root = _ref_root(tmp_path, inst)
    out, work = tmp_path / "out", tmp_path / "work" / "anchor-test" / inst.instance_id
    first = _session(s, tmp_path, ref_root)  # one chunk per session: not finished
    assert first["finished"] == [] and first["notes"] == [{"instance_id": inst.instance_id, "unfinished": 1}]
    assert ra.read_jsonl(out / "instances.jsonl") == [] and (work / "inputs.npz").is_file()
    rows = ra.status("anchor-test", tmp_path / "work", out.parent)
    assert rows[0]["chunks_done"] == 1 and rows[0]["chunks_total"] == 4 and rows[0]["seconds_per_1000_rows"] >= 0
    for _ in range(3):
        last = _session(s, tmp_path, ref_root)
    assert last["finished"] == [inst.instance_id]
    (line,) = ra.read_jsonl(out / "instances.jsonl")
    # by hand: the stub refitted on draw 0's training rows, on the private rows, scored against the oracle's P
    train = draws.draw(inst, s["key"], "main", 0).train
    seed = draws.seed(s["key"], "main", inst.instance_id, 0, ra.SEED_PURPOSE)
    X, P, _ = pcache.load(inst, s["key"], "private", rows=ROWS, root=s["proot"])
    F = LogisticRegression(max_iter=2000, random_state=seed).fit(train.X, train.y).predict_proba(X)
    Fc = np.vstack([np.load(fp.chunk_path(work, i), allow_pickle=False) for i in range(4)])
    assert np.allclose(Fc, F, rtol=0, atol=1e-12)
    Q = np.clip(F, 1e-6, 1.0)
    Q = Q / Q.sum(1, keepdims=True)
    t = float(np.mean(-(P * np.log(Q)).sum(1)))
    assert line["T_anchor"] == pytest.approx(t, abs=1e-10)
    assert line["criterion4"] == pytest.approx((R_REF - t) / (T_START - R_REF), abs=1e-9)
    assert line["criterion4_quantity"] == "(R_ref - T_anchor) / (T_start - R_ref)"
    assert line["R_ref"] == R_REF and line["T_start"] == T_START and line["n_train"] == 3000
    assert line["n_private"] == ROWS and line["sessions"] == 4 and line["probe_max_diff"] <= ra.PROBE_TOL
    assert line["seed"] == seed and line["draw"] == 0 and line["namespace"] == "main"
    assert not (work / "inputs.npz").exists() and fp.chunk_path(work, 3).is_file()  # rows removed, results kept
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["descriptive"] and meta["decides_nothing"] and meta["instances_finished"] == 1
    assert meta["model_requested"]["checkpoint_sha256"] == fp.CHECKPOINT_SHA256 and meta["sessions"] == 4
    assert meta["paid_calls"] == 0 and meta["n_val"] is None and meta["draw"] == 0
    text = json.dumps(meta) + (out / "summary.md").read_text(encoding="utf-8")
    assert s["seed_file"].name not in text and s["key"].hex() not in text  # the seed's path and value never recorded
    assert "decides nothing" in (out / "summary.md").read_text(encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("a finished instance is not refitted, reloaded or rescored")

    again = _session(s, tmp_path, ref_root, runner=boom, loader=boom)  # restart: the finished instance is skipped
    assert again["finished"] == [] and len(ra.read_jsonl(out / "instances.jsonl")) == 1
    assert len(ra.read_jsonl(out / "sessions.jsonl")) == 5


def test_fits_that_differ_between_sessions_are_refused(setup, tmp_path):
    s, inst = setup, setup["inst"]
    ref_root = _ref_root(tmp_path, inst)
    n = []

    def drifting(work, secs):  # a fit that is not reproducible: another regularisation in every session
        n.append(1)
        fp.predict_session(work, lambda seed: LogisticRegression(C=10.0 ** -len(n), max_iter=2000), max_seconds=secs,
                           max_chunks=2)

    _session(s, tmp_path, ref_root, runner=drifting)
    with pytest.raises(ra.AnchorError, match="not reproducible"):
        _session(s, tmp_path, ref_root, runner=drifting)
    assert ra.read_jsonl(tmp_path / "out" / "instances.jsonl") == []


def test_refusals_before_any_fit(setup, tmp_path):
    s, inst = setup, setup["inst"]
    calls = []
    runner = lambda work, secs: calls.append(work)  # noqa: E731
    # no reference pair: skipped and noted, not finished, nothing fitted
    empty = tmp_path / "noref"
    empty.mkdir()
    out = _session(s, tmp_path, empty, runner=runner)
    assert out["notes"] == [{"instance_id": inst.instance_id, "skipped": "reference pair: pending"}] and calls == []
    # a pair scored on another number of private rows would not pair with T_anchor
    with pytest.raises(ra.AnchorError, match="private rows"):
        _session(s, tmp_path, _ref_root(tmp_path / "a", inst, n_private=10 ** 6), runner=runner)
    ref_root = _ref_root(tmp_path / "b", inst)
    with pytest.raises(ra.AnchorError, match="probe failed"):  # the anchor environment is not PREREG's
        _session(s, tmp_path, ref_root, runner=runner, prober=lambda: {"ok": False, "pin_problems": ["x"]})
    with pytest.raises(ra.AnchorError, match="fingerprint"):  # a key that is not the project's master seed
        ra.run(run_id="x", key_file=s["seed_file"], instances=[inst], out=tmp_path / "o", work_root=tmp_path / "w",
               ref_root=ref_root, ref_runs=None, max_seconds=60, runner=runner, prober=lambda: {"ok": True})
    assert calls == []
    # a work folder prepared with other settings is refused
    X, _, _ = pcache.load(inst, s["key"], "private", rows=ROWS, root=s["proot"])
    ra.prepare_work(inst, s["key"], tmp_path / "wf", X, CHUNK)
    with pytest.raises(ra.AnchorError, match="other rows or settings"):
        ra.prepare_work(inst, s["key"], tmp_path / "wf", X, CHUNK * 2)


def test_criterion4_is_prereg_quantity():
    assert ra.criterion4(0.40, 0.35, 0.60) == pytest.approx(0.25)  # beats the reference by a quarter of the headroom
    assert ra.criterion4(0.40, 0.50, 0.60) == pytest.approx(-0.5)
    assert ra.criterion4(0.40, 0.30, 0.40) is None and ra.criterion4(0.40, 0.30, 0.39) is None
    assert ra.QUANTITY == "(R_ref - T_anchor) / (T_start - R_ref)"


def test_pins_follow_prereg_and_stay_out_of_the_main_environment():
    """PREREG section 5.1: tabicl 2.2.0, torch 2.14.1, huggingface-hub 1.33.0, the checkpoint's name, revision and
    sha256; the anchor's environment is separate from uv.lock, the sandbox image and HOST_PACKAGES."""
    proj = tomllib.loads((REPO_ROOT / "anchor" / "pyproject.toml").read_text(encoding="utf-8"))
    assert sorted(proj["project"]["dependencies"]) == sorted(f"{k}=={v}" for k, v in fp.PINS.items())
    assert fp.PINS == {"tabicl": "2.2.0", "torch": "2.14.1", "huggingface-hub": "1.33.0"}
    prereg = (REPO_ROOT / "PREREG.md").read_text(encoding="utf-8")
    for s in (fp.CHECKPOINT_NAME, fp.CHECKPOINT_REPO, fp.CHECKPOINT_REVISION, fp.CHECKPOINT_SHA256, "tabicl==2.2.0",
              "torch==2.14.1", "huggingface-hub==1.33.0"):
        assert s in prereg, s
    main_proj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    for name in ("tabicl", "torch", "huggingface-hub"):
        assert f'name = "{name}"' not in lock and name not in main_proj
    assert importlib.util.find_spec("tabicl") is None and importlib.util.find_spec("torch") is None
    from harness.config import HOST_PACKAGES

    assert not {"tabicl", "torch", "huggingface-hub"} & set(HOST_PACKAGES)
    assert "torch" not in sys.modules and "tabicl" not in sys.modules  # importing the anchor's files loads neither


def test_pins_ok_and_the_command_never_installs():
    good = {"tabicl": "2.2.0", "torch": "2.14.1", "huggingface-hub": "1.33.0"}
    assert fp.pins_ok(good) == [] and fp.pins_ok({**good, "torch": "2.14.1+cpu"}) == []
    assert any("tabicl" in w for w in fp.pins_ok({**good, "tabicl": "2.2.1"}))
    assert any("huggingface-hub" in w for w in fp.pins_ok({**good, "huggingface-hub": None}))
    cmd = ra.anchor_command("probe", "--checkpoint", "c")
    assert cmd[:2] == ["uv", "run"] and "--no-sync" in cmd and cmd[cmd.index("--project") + 1] == str(ra.ANCHOR_DIR)
    assert not {"sync", "lock", "pip", "install", "add"} & set(cmd)
    assert ra.masked_args(["run", "--seed-file", "C:/secret/seed", "--run-id", "x"]) == \
        ["run", "--seed-file", "<seed file>", "--run-id", "x"]
    assert ra.masked_args(["--seed-file=/s"]) == ["--seed-file=<seed file>"]


def test_cli_needs_the_seed_file_and_the_no_timed_run_statement(tmp_path):
    with pytest.raises(SystemExit):
        ra.main(["run", "--run-id", "x"])  # no --seed-file: argparse refuses
    with pytest.raises(SystemExit, match="timed run"):
        ra.main(["run", "--run-id", "x", "--seed-file", str(tmp_path / "seed")])


def test_checkpoint_check_and_probe_without_tabicl(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())  # the probe switches the hub off in its own process
    with pytest.raises(SystemExit, match="no checkpoint"):
        fp.check_checkpoint(tmp_path / "missing.ckpt")
    bad = tmp_path / "bad.ckpt"
    bad.write_bytes(b"not the checkpoint")
    with pytest.raises(SystemExit, match="sha256"):
        fp.check_checkpoint(bad)
    pr = fp.probe(bad)  # in the main environment tabicl and torch are absent: the probe fails, and says why
    assert not pr["ok"] and not pr["checkpoint_ok"] and "import_error" in pr and pr["pin_problems"]
    assert "torch" not in sys.modules and "tabicl" not in sys.modules


def test_full_proba_maps_classes_and_refuses_bad_rows():
    class Stub:
        classes_ = np.array([0, 2])

        def __init__(self, F):
            self.F = F

        def predict_proba(self, X):
            return self.F

    X = np.zeros((2, 3))
    out = fp.full_proba(Stub(np.array([[0.2, 0.8], [1.0, 0.0]])), X, 3)
    assert np.array_equal(out, [[0.2, 0.0, 0.8], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="not probabilities"):
        fp.full_proba(Stub(np.array([[0.2, 0.7], [1.0, 0.0]])), X, 3)
    with pytest.raises(ValueError, match="classes"):
        fp.full_proba(type("S", (Stub,), {"classes_": np.array([0, 3])})(np.ones((2, 2)) / 2), X, 3)


def test_the_twelve_admitted_cards_load_and_others_are_refused():
    insts = ra.load_instances(ra.ADMITTED)
    assert [i.instance_id for i in insts] == list(ra.ADMITTED) and len(set(ra.ADMITTED)) == 12
    assert all(i.task == "classification" for i in insts)
    with pytest.raises(ra.AnchorError, match="admitted"):
        ra.load_instances(["pool-001"])
    assert ls.REF_HPO_ROOT == REPO_ROOT / "results" / "ref-hpo"  # the driver's default reference records


def test_assemble_checks_every_chunk(tmp_path):
    info = {"n_private": 4, "chunk_rows": 2, "n_classes": 2}
    fp.save_npy(fp.chunk_path(tmp_path, 0), np.array([[0.5, 0.5], [0.1, 0.9]]))
    fp.save_npy(fp.chunk_path(tmp_path, 1), np.array([[0.5, 0.6], [0.1, 0.9]]))
    with pytest.raises(risk.InvalidPrediction):
        ra.assemble(tmp_path, info)


# anchor/report.py (R33): export and combine, on synthetic lines only ------------------------------------------------
FAKE_CKPT = r"C:\Users\synthetic-person\bottomless\private\anchor\checkpoint\tabicl-classifier-v2-20260212.ckpt"
N100_RUN, H285_RUNS = "anchor-tabicl-n100-test", ("anchor-h285-w1-test", "anchor-h285-w2-test")
UNDEFINED_ID = "pool-035"  # its synthetic headroom is not positive, so criterion 4 is undefined there
REPORT_ID = "m4-anchor-tabicl-test"


def _seed_of(iid: str) -> int:
    """A distinctive 10-digit stand-in for an instance's TabICL seed (not derived from any key)."""
    return 1_900_000_013 + 7_919 * int(iid.split("-")[1])


def _synthetic_line(inst, k: int) -> dict:
    """A line shaped as ``run_anchor.finish`` writes it, with made-up numbers."""
    iid = inst.instance_id
    r_ref = 0.30 + 0.011 * k
    t_start = r_ref - 0.01 if iid == UNDEFINED_ID else r_ref + 0.10 + 0.003 * k
    t = r_ref + 0.02 - 0.004 * k
    q = ra.criterion4(r_ref, t, t_start)

    def h(s):
        return hashlib.sha256(f"{iid}:{s}".encode()).hexdigest()

    seed = _seed_of(iid)
    return {"instance_id": iid, "card_hash": inst.card_hash(), "namespace": "main", "draw": 0, "n_train": 3000,
            "n_private": 10 ** 6, "metric": "log_loss (exact, oracle P)", "T_anchor": t, "T_anchor_se": 0.0004,
            "R_ref": r_ref, "R_ref_se": 0.0003, "T_start": t_start, "T_start_se": 0.0005,
            "headroom": t_start - r_ref, "anchor_minus_ref": t - r_ref, "criterion4": q,
            "criterion4_quantity": ra.QUANTITY,
            "criterion4_undefined": None if q is not None else "the headroom T_start - R_ref is not positive",
            "ref_source": "ref-hpo-test/pairs-main-w0.jsonl", "ref_entry": "tpe:lgbm", "seed": seed,
            "seed_purpose": ra.SEED_PURPOSE, "chunk_rows": ra.CHUNK_ROWS, "train_X_sha256": h("X"),
            "train_y_sha256": h("y"), "private_X_sha256": h("P"), "proba_sha256": h("F"), "pcache_err_max": 1e-13,
            "sessions": 2, "probe_max_diff": 3e-7, "fit_seconds": [12.5, 12.75], "predict_seconds": 3600.5,
            "cpu_seconds_model_side": 3700.25,
            "params": {"model_path": repr(FAKE_CKPT), "checkpoint_version": repr(fp.CHECKPOINT_NAME),
                       "allow_auto_download": "False", "device": "'cpu'", "random_state": repr(seed),
                       "n_estimators": "8"},
            "environment": {"versions": {"python": "3.12.15", "numpy": "2.5.3", "tabicl": "2.2.0",
                                         "torch": "2.14.1+cpu", "huggingface-hub": "1.33.0"},
                            "pin_problems": [], "platform": "SyntheticOS-1.0", "checkpoint": fp.CHECKPOINT_SHA256,
                            "checkpoint_ok": True, "tabicl_kwargs_missing": [], "torch_threads": 1,
                            "torch_cuda_build": None, "ok": True, "debug_note": "/home/synthetic-person/x"},
            "finished_utc": f"2026-11-{14 + k % 10:02d}T00:00:00+00:00"}


def _write_run(root, rid: str, lines: list[dict], **meta_over):
    d = root / rid
    d.mkdir(parents=True)
    (d / "instances.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    meta = {"experiment": ra.EXPERIMENT, "run_id": rid, "prereg_version": pf.FROZEN_PREREG_SHA256,
            "instances_finished": len(lines), "sessions": 1, **meta_over}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "sessions.jsonl").write_text(json.dumps({"started_utc": "2026-11-14T00:00:00+00:00", "command":
                                                  "uv run python anchor/run_anchor.py run --seed-file <seed file>"})
                                      + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def cards():
    return {i.instance_id: i for i in ra.load_instances(ra.ADMITTED)}


@pytest.fixture
def runs(tmp_path, cards):
    """The N100's 7 instances under one run id, the 285H's 5 under two (three workers may have used several)."""
    root = tmp_path / "anchor-tabicl"
    lines = {iid: _synthetic_line(cards[iid], k) for k, iid in enumerate(ra.ADMITTED)}
    _write_run(root, N100_RUN, [lines[i] for i in ra.ADMITTED[:7]])
    _write_run(root, H285_RUNS[0], [lines[i] for i in ra.ADMITTED[7:10]])
    _write_run(root, H285_RUNS[1], [lines[i] for i in ra.ADMITTED[10:]])
    return root, lines


def _parts(tmp_path, root) -> list[tuple]:
    raw = tmp_path / "raw"
    a = rp.export([N100_RUN], "n100", raw / "part-n100.jsonl", root)
    b = rp.export(list(H285_RUNS), "h285", raw / "part-h285.jsonl", root)
    assert (a["instances"], b["instances"]) == (7, 5)
    return [(a["path"], a["sha256"]), (b["path"], b["sha256"])]


def _tampered(path, change, name="tampered.jsonl") -> tuple:
    """A copy of a part with ``change`` applied to its lines, and the copy's own sha256 (so only the content is
    wrong)."""
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    change(lines)
    new = path.with_name(name)
    new.write_bytes(b"".join(rp.canonical_line(x) for x in lines))
    return new, hashlib.sha256(new.read_bytes()).hexdigest()


def _all_bytes(*folders_or_files) -> bytes:
    out = b""
    for p in folders_or_files:
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            if f.is_file():
                out += f.read_bytes()
    return out


def test_report_combines_a_7_plus_5_split(tmp_path, runs):
    root, src = runs
    parts = _parts(tmp_path, root)
    out = tmp_path / "out" / REPORT_ID
    r = rp.combine(REPORT_ID, parts, out)
    assert r["instances"] == 12 and sorted(p.name for p in out.iterdir()) == sorted(rp.OUT_FILES)
    lines = ra.read_jsonl(out / "instances.jsonl")
    assert [x["instance_id"] for x in lines] == sorted(ra.ADMITTED)
    assert {x["instance_id"] for x in lines if x["machine"] == "n100"} == set(ra.ADMITTED[:7])
    assert {x["source_run_id"] for x in lines if x["machine"] == "h285"} == set(H285_RUNS)
    for x in lines:  # the anchor's values pass through unchanged
        for k in ("T_anchor", "R_ref", "T_start", "criterion4", "card_hash", "fit_seconds", "proba_sha256"):
            assert x[k] == src[x["instance_id"]][k]
    assert next(x for x in lines if x["instance_id"] == UNDEFINED_ID)["criterion4"] is None
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["experiment"] == "anchor-tabicl" and meta["run_id"] == REPORT_ID and meta["instances_finished"] == 12
    assert meta["descriptive"] is True and meta["decides_nothing"] is True and meta["generated_by"] == "anchor/report.py"
    assert meta["paid_calls"] == 0 and meta["cost_usd"] == 0 and meta["prereg_version"] == pf.FROZEN_PREREG_SHA256
    assert meta["prereg_sha256"] == hashlib.sha256((REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()
    assert meta["git"] == ls.git_info() and meta["checkpoint_sha256"] == fp.CHECKPOINT_SHA256
    assert [(p["machine"], len(p["instances"]), p["source_run_id"]) for p in meta["parts"]] == \
        [("n100", 7, [N100_RUN]), ("h285", 5, sorted(H285_RUNS))]
    assert [p["sha256"] for p in meta["parts"]] == [s for _, s in parts]
    assert all(p["path"] == f"<outside the checkout>/{Path(q).name}" for p, (q, _) in zip(meta["parts"], parts))
    assert meta["cpu_seconds_model_side_finished"] == round(sum(x["cpu_seconds_model_side"] for x in src.values()), 1)
    assert [m["machine"] for m in meta["model_returned"]] == ["n100", "h285"]
    for m in meta["model_returned"]:  # one probe per part here, as export keeps it
        (env,) = m["environments"]
        assert env["checkpoint"] == fp.CHECKPOINT_SHA256 and env["versions"]["torch"] == "2.14.1+cpu"
        assert "debug_note" not in env
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["role"] == "descriptive" and summary["exploratory"] is False and summary["decides_nothing"]
    assert summary["reading"] == "R33" and len(summary["instances"]) == 12
    assert {s: len(v) for s, v in summary["strata"].items()} == {"two-step": 7, "one-step": 5}
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "decides nothing" in md and "What this does not show" in md and "| pool-009 | two-step | n100 |" in md


def test_report_refuses_a_duplicate_a_missing_or_a_non_admitted_instance(tmp_path, runs):
    root, src = runs
    dup = tmp_path / "dup"
    _write_run(dup, "r", [src["pool-000"], src["pool-000"]])
    with pytest.raises(rp.ReportError, match="twice"):
        rp.export(["r"], "n100", tmp_path / "x.jsonl", dup)
    _write_run(root, "s", [src["pool-000"]])
    with pytest.raises(rp.ReportError, match="twice"):  # across a machine's run ids
        rp.export(["s", N100_RUN], "n100", tmp_path / "x.jsonl", root)
    with pytest.raises(rp.ReportError, match="no anchor run folder"):
        rp.export([N100_RUN], "n100", tmp_path / "x.jsonl", dup)
    other = tmp_path / "other"
    _write_run(other, "r", [{**src["pool-000"], "instance_id": "pool-001"}])
    with pytest.raises(rp.ReportError, match="not among"):
        rp.export(["r"], "n100", tmp_path / "x.jsonl", other)
    assert not (tmp_path / "x.jsonl").exists()
    parts = _parts(tmp_path, root)
    with pytest.raises(rp.ReportError, match=r"missing: \['pool-003'"):  # the 285H's part not given
        rp.combine(REPORT_ID, parts[:1], tmp_path / "o1")
    with pytest.raises(rp.ReportError, match="twice"):
        rp.combine(REPORT_ID, [parts[0], *parts], tmp_path / "o2")

    def swap(lines):
        lines[0]["instance_id"] = "pool-001"

    with pytest.raises(rp.ReportError, match=r"not admitted: \['pool-001'\]"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], swap)], tmp_path / "o3")
    assert not any((tmp_path / f"o{i}").exists() for i in (1, 2, 3))


def test_report_refuses_a_card_hash_or_a_part_sha256_mismatch(tmp_path, runs):
    root, src = runs
    bad = tmp_path / "bad"
    _write_run(bad, "r", [{**src["pool-000"], "card_hash": "0" * 64}])
    with pytest.raises(rp.ReportError, match="card_hash"):
        rp.export(["r"], "n100", tmp_path / "x.jsonl", bad)
    parts = _parts(tmp_path, root)

    def wrong_card(lines):
        lines[1]["card_hash"] = "f" * 64

    with pytest.raises(rp.ReportError, match="card_hash"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], wrong_card)], tmp_path / "o1")
    with pytest.raises(rp.ReportError, match="sha256"):
        rp.combine(REPORT_ID, [parts[0], (parts[1][0], "0" * 64)], tmp_path / "o2")
    edited, _ = _tampered(parts[1][0], lambda lines: None, name="edited.jsonl")
    edited.write_bytes(edited.read_bytes().replace(b'"T_anchor":', b'"T_anchor": ', 1))  # one byte more
    with pytest.raises(rp.ReportError, match="sha256"):
        rp.combine(REPORT_ID, [parts[0], (edited, parts[1][1])], tmp_path / "o3")
    with pytest.raises(rp.ReportError, match="PATH=SHA256"):
        rp.parse_part("part.jsonl")


def test_report_refuses_another_namespace_or_draw_and_parts_from_one_machine(tmp_path, runs):
    """PREREG.md:320's scope is main draw 0; the parts are one per machine, each from one machine."""
    root, src = runs
    for i, over in enumerate([{"namespace": "holdout"}, {"draw": 1}, {"draw": True}]):
        d = tmp_path / f"scope{i}"
        _write_run(d, "r", [{**src["pool-000"], **over}])
        with pytest.raises(rp.ReportError, match="main draw 0"):
            rp.export(["r"], "n100", tmp_path / "x.jsonl", d)
    assert not (tmp_path / "x.jsonl").exists()
    parts = _parts(tmp_path, root)

    def draw1(lines):
        lines[0]["draw"] = 1

    def namespace(lines):
        lines[0]["namespace"] = "holdout"

    for i, change in enumerate((draw1, namespace)):
        with pytest.raises(rp.ReportError, match="main draw 0"):
            rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], change)], tmp_path / f"o{i}")

    def mixed(lines):  # one line of the 285H's part says n100
        lines[0]["machine"] = "n100"

    with pytest.raises(rp.ReportError, match="several machines"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], mixed)], tmp_path / "o2")
    as_n100 = rp.export(list(H285_RUNS), "n100", tmp_path / "raw" / "part-h285-as-n100.jsonl", root)
    with pytest.raises(rp.ReportError, match="same machine"):  # the 12 instances once each, but both parts n100
        rp.combine(REPORT_ID, [parts[0], (as_n100["path"], as_n100["sha256"])], tmp_path / "o3")
    assert not any((tmp_path / f"o{i}").exists() for i in range(4))


def test_report_refuses_a_criterion4_recompute_mismatch(tmp_path, runs):
    root, _ = runs
    parts = _parts(tmp_path, root)

    def nudge(by):
        def change(lines):
            x = next(x for x in lines if x["criterion4"] is not None)
            x["criterion4"] += by
        return change

    with pytest.raises(rp.ReportError, match="recomputed differs"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], nudge(1e-9))], tmp_path / "o1")
    rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], nudge(1e-13), "ok.jsonl")], tmp_path / "o2")  # within

    def undefined_given_a_value(lines):
        next(x for x in lines if x["instance_id"] == UNDEFINED_ID)["criterion4"] = 0.1

    with pytest.raises(rp.ReportError, match="recomputed is undefined"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], undefined_given_a_value)], tmp_path / "o3")

    def defined_given_none(lines):
        next(x for x in lines if x["instance_id"] != UNDEFINED_ID)["criterion4"] = None

    with pytest.raises(rp.ReportError, match="recomputed is defined"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], defined_given_none)], tmp_path / "o4")


def test_report_refuses_parts_whose_pins_or_quantity_differ(tmp_path, runs):
    root, _ = runs
    parts = _parts(tmp_path, root)

    def torch(lines):
        lines[0]["environment"]["versions"]["torch"] = "2.14.0"

    def checkpoint(lines):
        lines[0]["environment"]["checkpoint"] = "a" * 64

    def quantity(lines):
        for x in lines:
            x["criterion4_quantity"] = "(R_ref - T_anchor) / T_start"

    for i, (change, what) in enumerate([(torch, "torch version"), (checkpoint, "checkpoint"),
                                        (quantity, "criterion4_quantity differs")]):
        with pytest.raises(rp.ReportError, match=what):
            rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], change)], tmp_path / f"o{i}")

    def not_prereg(lines):  # equal on every line, but not the quantity render() states
        for x in lines:
            x["criterion4_quantity"] = "R_ref - T_anchor"

    q_parts = [_tampered(p, not_prereg, name=f"q{i}.jsonl") for i, (p, _) in enumerate(parts)]
    with pytest.raises(rp.ReportError, match="run_anchor.QUANTITY"):
        rp.combine(REPORT_ID, q_parts, tmp_path / "o5")

    # equal on every line, but not PREREG's checkpoint or pins: refused (None == None no longer passes)
    def no_env(lines):
        for x in lines:
            x["environment"] = None

    def other_ckpt(lines):
        for x in lines:
            x["environment"]["checkpoint"] = "a" * 64

    def old_torch(lines):
        for x in lines:
            x["environment"]["versions"]["torch"] = "2.14.0"

    for i, (change, what) in enumerate([(no_env, "checkpoint sha256 is not PREREG's"),
                                        (other_ckpt, "checkpoint sha256 is not PREREG's"),
                                        (old_torch, "not PREREG's pins")]):
        both = [_tampered(p, change, name=f"e{i}-{j}.jsonl") for j, (p, _) in enumerate(parts)]
        with pytest.raises(rp.ReportError, match=what):
            rp.combine(REPORT_ID, both, tmp_path / f"o{6 + i}")

    def unredacted(lines):
        lines[0]["params"]["random_state"] = "12345"

    with pytest.raises(rp.ReportError, match="not redacted"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], unredacted)], tmp_path / "o9")

    def seed_back(lines):
        lines[0]["seed"] = 12345

    with pytest.raises(rp.ReportError, match="not an export line"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], seed_back)], tmp_path / "o10")

    def env_field_back(lines):
        lines[0]["environment"]["import_error"] = "ImportError: no tabicl"

    with pytest.raises(rp.ReportError, match="environment holds fields"):
        rp.combine(REPORT_ID, [parts[0], _tampered(parts[1][0], env_field_back)], tmp_path / "o11")


def test_report_drops_model_path_and_seed_from_every_output_byte(tmp_path, runs):
    root, src = runs
    parts = _parts(tmp_path, root)
    out = tmp_path / "out"
    rp.combine(REPORT_ID, parts, out)
    blob = _all_bytes(tmp_path / "raw", out)
    for needle in ("synthetic-person", FAKE_CKPT, repr(FAKE_CKPT), json.dumps(FAKE_CKPT), "private\\anchor",
                   "private/anchor", '"seed":', '"seed": '):
        assert needle.encode() not in blob, needle
    for iid in ra.ADMITTED:
        assert str(_seed_of(iid)).encode() not in blob
    for f in [p for p, _ in parts] + [out / "instances.jsonl"]:
        for x in ra.read_jsonl(f):
            assert "seed" not in x and x["params"]["model_path"] == rp.MODEL_PATH
            assert x["params"]["random_state"] == rp.RANDOM_STATE and fp.CHECKPOINT_SHA256 in rp.MODEL_PATH
            assert "debug_note" not in x["environment"] and x["environment"]["versions"]["tabicl"] == "2.2.0"
            assert x["ref_source"] == "ref-hpo-test/pairs-main-w0.jsonl" and x["ref_entry"] == "tpe:lgbm"
    for f in sorted(out.iterdir()) + [p for p, _ in parts]:  # the privacy screen's path patterns find nothing
        text = f.read_text(encoding="utf-8")
        docs = [json.loads(x) for x in text.splitlines() if x.strip()] if f.suffix == ".jsonl" else \
            [json.loads(text)] if f.suffix == ".json" else [text]
        for d in docs:
            assert not [s for _, s in rp._strings(d) if any(r.search(s) for r in gs.PATH_RES)], f.name


def test_report_redaction_of_ref_fields_and_stray_paths(tmp_path, runs):
    _, src = runs
    line = src["pool-000"]
    inside = str(REPO_ROOT / "results" / "ref-hpo" / "x" / "pairs-main-w0.jsonl")
    assert rp.redact({**line, "ref_source": inside}, "n100", "r")["ref_source"] == \
        "results/ref-hpo/x/pairs-main-w0.jsonl"
    assert "ref_source" not in rp.redact({**line, "ref_source": FAKE_CKPT}, "n100", "r")  # absolute, outside: dropped
    with pytest.raises(rp.ReportError, match=r"params\.cache_dir"):
        rp.redact({**line, "params": {**line["params"], "cache_dir": repr("/home/someone/.cache")}}, "n100", "r")
    with pytest.raises(rp.ReportError, match="seed's digits"):
        rp.redact({**line, "params": {**line["params"], "note": f"seed {line['seed']}"}}, "n100", "r")
    with pytest.raises(rp.ReportError, match="lacks"):
        rp.redact({k: v for k, v in line.items() if k != "proba_sha256"}, "n100", "r")
    for over, what in [({"prereg_version": "0" * 64}, "prereg_version"), ({"run_id": "other"}, "meta.json")]:
        d = tmp_path / what.replace(".", "_")
        _write_run(d, "r", [line], **over)
        with pytest.raises(rp.ReportError, match=what):
            rp.export(["r"], "n100", tmp_path / "x.jsonl", d)
    d = tmp_path / "nosessions"
    _write_run(d, "r", [line])
    (d / "r" / "sessions.jsonl").unlink()
    with pytest.raises(rp.ReportError, match="no session"):
        rp.export(["r"], "n100", tmp_path / "x.jsonl", d)
    with pytest.raises(rp.ReportError, match="--machine"):
        rp.export(["r"], "laptop", tmp_path / "x.jsonl", d)
    with pytest.raises(rp.ReportError, match="not run ids"):
        rp.export(["../r"], "n100", tmp_path / "x.jsonl", d)


def test_report_summary_md_is_render_on_the_same_lines(tmp_path, runs):
    root, _ = runs
    out = tmp_path / "out"
    rp.combine(REPORT_ID, _parts(tmp_path, root), out)
    lines = ra.read_jsonl(out / "instances.jsonl")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.startswith(ra.render(REPORT_ID, lines, meta))  # render() unchanged, then the climb-type table
    assert md == rp.render_combined(REPORT_ID, lines, meta, rp.climb_types())
    table = [x for x in ra.render(REPORT_ID, lines, meta).splitlines() if x.startswith("| pool-")]
    assert len(table) == 12 and all(x in md.splitlines() for x in table)
    assert "| pool-035 | one-step | h285 | undefined |" in md and "## Measured climb type (descriptive)" in md


def test_report_climb_types_are_prereg_measured_strata():
    """PREREG.md:280-298: the cards' measured climb type; 7 two-step and 5 one-step; pool-009 measured two-step."""
    prereg = (REPO_ROOT / "PREREG.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\s*\| (pool-\d{3}) \| [^|]+ \| [^|]+ \| \**([a-z-]+)\** \| [0-9.]+ \|$", prereg, re.M))
    assert table == rp.climb_types() and sorted(table) == sorted(ra.ADMITTED)
    assert sum(v == "two-step" for v in table.values()) == 7 and table["pool-009"] == "two-step"


def test_report_outputs_are_byte_identical_on_a_rerun(tmp_path, runs):
    root, _ = runs
    parts = _parts(tmp_path, root)
    again = rp.export([N100_RUN], "n100", tmp_path / "again" / "part-n100.jsonl", root)
    assert again["sha256"] == parts[0][1] and again["path"].read_bytes() == parts[0][0].read_bytes()
    a, b = tmp_path / "a", tmp_path / "b"
    rp.combine(REPORT_ID, parts, a)
    rp.combine(REPORT_ID, parts, b)
    for name in ("instances.jsonl", "summary.md", "summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert b"\r" not in (a / "instances.jsonl").read_bytes() + (a / "summary.md").read_bytes()
    times = ("started_utc", "finished_utc")  # meta.json's UTC times (RULES) are the only difference
    ma, mb = (json.loads((x / "meta.json").read_text(encoding="utf-8")) for x in (a, b))
    assert {k: v for k, v in ma.items() if k not in times} == {k: v for k, v in mb.items() if k not in times}
    with pytest.raises(rp.ReportError, match="exists"):
        rp.combine(REPORT_ID, parts, a)
    with pytest.raises(rp.ReportError, match="exists"):
        rp.export([N100_RUN], "n100", parts[0][0], root)


def test_report_cli_prints_fixed_lines_only(tmp_path, runs, capsys):
    root, _ = runs
    raw, err = tmp_path / "raw", tmp_path / "raw" / "export.err"
    for machine, ids in (("n100", [N100_RUN]), ("h285", list(H285_RUNS))):
        argv = ["export", *[x for r in ids for x in ("--run-id", r)], "--machine", machine,
                "--out", str(raw / f"part-{machine}.jsonl"), "--err", str(err), "--anchor-root", str(root)]
        assert rp.main(argv) == 0
    cap = capsys.readouterr()
    assert cap.err == "" and not err.exists()
    lines = cap.out.splitlines()
    shas = [x.split(": ")[1] for x in lines if x.startswith("part sha256: ")]
    assert len(lines) == 8 and len(shas) == 2 and str(tmp_path) not in cap.out
    assert all(re.fullmatch(r"wrote .+|part sha256: [0-9a-f]{64}|instances: (7|5)|done", x) for x in lines)
    assert [x for x in lines if x.startswith("wrote ")] == \
        [f"wrote {rp.OUTSIDE}/part-{m}.jsonl" for m in ("n100", "h285")]  # a path outside the checkout: its name
    parts = [f"{raw / 'part-n100.jsonl'}={shas[0]}", f"{raw / 'part-h285.jsonl'}={shas[1]}"]
    out = tmp_path / "out" / REPORT_ID
    argv = ["combine", "--run-id", REPORT_ID, "--part", parts[0], "--part", parts[1], "--out", str(out),
            "--err", str(tmp_path / "raw" / "combine.err")]
    assert rp.main(argv) == 0
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert lines[:4] == [f"wrote {rp.OUTSIDE}/{n}" for n in rp.OUT_FILES] and lines[-2:] == ["instances: 12", "done"]
    assert str(tmp_path) not in printed
    assert re.fullmatch(r"instances\.jsonl sha256: [0-9a-f]{64}", lines[4]) and len(lines) == 7
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["command"].startswith(f"uv run python anchor/report.py combine --run-id {REPORT_ID} --part "
                                      f"<outside the checkout>/part-n100.jsonl={shas[0]}")
    assert not [s for _, s in rp._strings(meta) if str(tmp_path) in s or str(tmp_path.name) in s]
    assert str(tmp_path) not in (out / "summary.md").read_text("utf-8")
    assert rp.main(argv) == 2  # an existing --out: refused, the reason in --err only
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == rp.REFUSED + "\n"
    assert "exists" in (tmp_path / "raw" / "combine.err").read_text(encoding="utf-8")
    bad = ["combine", "--run-id", REPORT_ID, "--part", parts[0], "--out", str(tmp_path / "o"), "--err",
           str(tmp_path / "raw" / "missing.err")]
    assert rp.main(bad) == 2 and not (tmp_path / "o").exists()
    assert "missing" in (tmp_path / "raw" / "missing.err").read_text(encoding="utf-8")
    assert capsys.readouterr().out == ""
