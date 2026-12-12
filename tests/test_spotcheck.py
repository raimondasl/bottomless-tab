"""analysis/spotcheck.py, PREREG section 5.3's spot check, on synthetic records only (``spotcheck_fakes``: two
scripted F1 loops of the public test key, prefix-scored as the grid is, run by the loop harness on the fake sandbox).
The spot check itself runs the real ``SandboxEvaluator`` behind the fake docker CLI of ``test_loop_infra``, whose
containers fit and predict as entry.py would (``spotcheck_fakes.container``). No real loop record, master seed,
Docker or network is used.

- a pass: T1, SE1, T2, SE2 against an independent numpy computation, set 1 bitwise its record's, the held per-row
  losses float64, both programs run for the instance whose final incumbent is the starter, the kept tree, the grid's
  streams and the starter caches byte-identical afterwards, no container mounting a kept folder, the sets' own roots
  gone; the same with three workers (a deadlock fails the test instead of hanging it);
- ``check-kept``: false for a changed model byte, a missing kept folder, an edited train.py, an extra file, and each
  pinned field (science hash, image id, key fingerprint, card hash); true for LF and CRLF train.py; on a refusal or
  an error its false comes with its own exit code;
- "fail": a loop not done, an edited final_incumbent, a loop outside the run-id list, a recorded T one ulp off (the
  incumbent's record, the starter's record 0 and loop.json's T_0), a mismatched set-2 P (the other instance still
  passing), a kept model byte or a pinned field found by ``run``, records not scored on every private row, a starter
  not at its seed, a live lock on the source run, a record of an unexpected shape (that instance only);
- "incomplete": one instance's invalid output leaves only that instance incomplete (the session goes on, and a later
  one runs only its units), time-outs, a docker_down pause, infrastructure after the retries; a resume runs only the
  unfinished units, after a crash and after a hard kill's leftovers; set 2 fed set 1's inputs is an error; the trees
  stay byte-identical on every path;
- leaks: stdout holds the status lines only; the committed meta.json holds no time, duration or CPU field and the held
  values' sha256; refusals before anything runs, all but the lock's and the params' before any loop record is read
  (``inspect_loop`` patched to raise; the cards' and the spot-check P caches' included, a missing card with the P
  cache's line), a second session with other settings refused by the params check, stderr naming the check only (no
  lock holder's times), the full text held;
- the docstring: when the root is searched for a program (the 285H's wording), and what the checks trust (approval
  page section 17, item 1).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from analysis import spotcheck
from analysis.post_freeze import FROZEN_PREREG_SHA256
from bottomless import draws, pcache
from harness import evaluator, mounts, records, runner, sandbox, streams
from loop_fakes import Crash, bypass_sandbox_gates
from spotcheck_fakes import (IIDS, KEY, PRIV, RUN, build_source, clone, container, kept_dir, layout, loop_dir,
                             make_data, read_records, roots, settings, tree_hash, user_names, write_records)
from test_loop_infra import FakeDocker

A, B = IIDS
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
RUN_ID = "sc-run"
TREES = ("LOCAL/mnt/a", "LOCAL/mnt/s", "raw")  # the kept tree, the grid's streams, the records and starter caches
HELD_LINE = "(the full text is in the held error file)"
REPO = Path(__file__).resolve().parents[1]
# The spot check runs under the frozen PREREG only (``spotcheck.check_prereg``: an amended PREREG needs the script's
# review first), and since the before-M3 amendment the repository's PREREG.md is the amended text. Each spot check here
# names PREREG.md's frozen bytes, read from the freeze commit and committed in a repository of their own
# (``frozen_prereg``), as the PREREG check requires.
FREEZE_COMMIT = "57e84515a7630780bbf390c5478e24b87bd20c49"  # "m1: PREREG frozen (2026-10-18)"
FROZEN_PREREG: Path | None = None  # kw's PREREG.md: ``frozen_prereg``, set by the ``docker`` fixture


@pytest.fixture(scope="module")
def data():
    return make_data()


@pytest.fixture(scope="module")
def src(data, tmp_path_factory):
    return build_source(tmp_path_factory.mktemp("scsrc"), data)


def _have_freeze_commit() -> bool:
    p = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{FREEZE_COMMIT}:PREREG.md"], capture_output=True)
    return p.returncode == 0


def _git(repo: Path, *a: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


@pytest.fixture(scope="module")
def frozen_prereg(tmp_path_factory) -> Path:
    """PREREG.md's frozen bytes (sha256 ``FROZEN_PREREG_SHA256``), read from the freeze commit and committed unchanged
    in a repository of their own; the tests that use it are skipped when the freeze commit is not in this clone."""
    if not _have_freeze_commit():
        pytest.skip(f"{FREEZE_COMMIT[:12]} is not in this clone")
    raw = subprocess.run(["git", "-C", str(REPO), "show", f"{FREEZE_COMMIT}:PREREG.md"], capture_output=True,
                         check=True).stdout
    assert hashlib.sha256(raw).hexdigest() == FROZEN_PREREG_SHA256
    repo = tmp_path_factory.mktemp("frozen-prereg")
    (repo / "PREREG.md").write_bytes(raw)
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", "PREREG.md")
    _git(repo, "commit", "-q", "-m", "frozen")
    return repo / "PREREG.md"


@pytest.fixture
def docker(monkeypatch, frozen_prereg):
    """The fake docker CLI, the paid-run gate and image check passed (``loop_fakes.bypass_sandbox_gates``), the
    leak words without the user's names (every test folder lies under the home folder), and the frozen PREREG as the
    PREREG.md ``kw`` names (``frozen_prereg``)."""
    monkeypatch.setattr(sys.modules[__name__], "FROZEN_PREREG", frozen_prereg)
    fd = FakeDocker(behave=container)
    monkeypatch.setattr(sandbox, "subprocess", fd)
    monkeypatch.setattr(sandbox, "POLL_S", 0.01)
    monkeypatch.setattr(sandbox, "WATCH_S", 0.02)
    bypass_sandbox_gates(monkeypatch.setattr)
    real, users = mounts.leak_words, user_names()
    monkeypatch.setattr(mounts, "leak_words", lambda extra=(): [w for w in real(extra) if w not in users])
    return fd


def kw(root: Path, data, tmp: Path, *, settings_over=None, roots_over=None, **over) -> dict:
    base = dict(settings=settings(Path(root) / "config.json", **(settings_over or {})),
                roots=roots(root, **(roots_over or {})), data=data, git=CLEAN, raw_root=Path(tmp) / "held",
                out_root=Path(tmp) / "committed", pcache_root=Path(root) / "spotp", prereg_path=FROZEN_PREREG)
    return {**base, **over}


def spot(root: Path, data, tmp: Path, *args, **over) -> int:
    return spotcheck.main(["run", "--prereg-version", FROZEN_PREREG_SHA256, "--run-id", RUN_ID, *args],
                          **kw(root, data, tmp, **over))


def kept(root: Path, data, tmp: Path, **over) -> int:
    k = kw(root, data, tmp, **over)
    k = {n: v for n, v in k.items() if n not in ("out_root", "pcache_root")}
    return spotcheck.main(["check-kept", "--prereg-version", FROZEN_PREREG_SHA256, "--run-id", RUN_ID], **k)


def held(tmp: Path) -> dict:
    return json.loads((Path(tmp) / "held" / RUN_ID / "values.json").read_text(encoding="utf-8"))


def units_of(tmp: Path, iid: str) -> list[dict]:
    return [u for u in held(tmp)["units"] if u["instance_id"] == iid]


def creates(fake: FakeDocker) -> list[list[str]]:
    return [c for c in fake.calls if c[1] == "create"]


def mount_args(cmd: list[str]) -> list[str]:
    return [cmd[i + 1] for i, x in enumerate(cmd) if x == "--mount"]


def unit_of_container(cmd: list[str], unit_ids) -> str:
    """The unit a container belonged to: its name holds the first 8 hex digits of its job label's sha256."""
    name = cmd[cmd.index("--name") + 1]
    loop8 = name.split("-")[2]
    hits = [u for u in unit_ids for w in spotcheck.SETS
            if hashlib.sha256(spotcheck.job_label(u, w).encode()).hexdigest()[:8] == loop8]
    assert len(hits) == 1, name
    return hits[0]


def independent(P: np.ndarray, F: np.ndarray) -> tuple[float, float]:
    """The exact log-loss of each row and its mean and Monte Carlo SE, written out with numpy alone."""
    Q = np.clip(F, 1e-6, 1.0)
    Q = Q / Q.sum(axis=1, keepdims=True)
    rows = -(P * np.log(Q)).sum(axis=1)
    return float(rows.mean()), float(rows.std(ddof=1) / np.sqrt(rows.size))


def trees(root: Path) -> dict:
    return {t: tree_hash(Path(root) / t) for t in TREES}


def assert_untouched(root: Path, before: dict) -> None:
    """The kept tree, the grid's streams and the starter caches byte-identical; the sets' own roots and every work
    folder gone."""
    assert trees(root) == before
    mnt = (Path(root) / "LOCAL" / "mnt").resolve()
    assert sorted(p.name for p in mnt.iterdir()) == ["a", "s", "w"]
    assert list((mnt / "w").iterdir()) == []


def stream_of(iid: str) -> str:
    """An instance's stream folder name (each set's root holds one by this name)."""
    return streams.stream_name("pilot", iid, 0, streams.permutation(KEY, "pilot", iid, 0, layout().n_rows))


# the pass ---------------------------------------------------------------------------------------------------------
def test_a_pass_matches_an_independent_computation_and_touches_nothing(src, data, tmp_path, docker, capsys):
    before = trees(src.root)
    assert spot(src.root, data, tmp_path) == 0
    assert capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    assert_untouched(src.root, before)  # kept tree, grid streams, starter caches, records; the sets' roots gone
    mnt = (src.root / "LOCAL" / "mnt").resolve()
    srcs = [m.split("src=")[1].split(",dst=")[0] for c in creates(docker) for m in mount_args(c)]
    assert srcs and not any(Path(s).resolve().is_relative_to(mnt / "a") for s in srcs)  # no kept folder mounted
    own = [mnt / mounts.opaque_id(RUN_ID, "spotcheck", w) / "s" for w in spotcheck.SETS]
    data_srcs = [m.split("src=")[1].split(",dst=")[0] for c in creates(docker) for m in mount_args(c)
                 if m.endswith("dst=/data,readonly") and c[-1] == "predict"]
    assert data_srcs and all(any(Path(s).resolve().is_relative_to(r) for r in own) for s in data_srcs)
    assert {r for s in data_srcs for r in own if Path(s).resolve().is_relative_to(r)} == set(own)  # each set's own
    v = held(tmp_path)
    assert v["statuses"] == {A: "pass", B: "pass"} and v["failed_units"] == []
    for iid in IIDS:
        inst, recs = data.instance(iid), read_records(src.root, iid)
        X1, P1, _ = data.private(inst)
        X2, P2, _ = pcache.load(inst, KEY, "spotcheck", rows=PRIV, root=src.root / "spotp")
        assert np.array_equal(X2, draws.private_inputs(inst, KEY, "spotcheck", rows=PRIV))
        a = src.final[iid]
        for u in units_of(tmp_path, iid):
            if u["a"] > 0:
                model = pickle.loads((kept_dir(src.root, iid, a) / "model" / "model.pkl").read_bytes())
            else:  # the starter's host twin, fitted on the draw's training rows
                from bottomless.references import starters

                tr = draws.draw(inst, KEY, "pilot", 0).train
                model = starters()["logistic"](0).fit(tr.X[:data.layout.train], tr.y[:data.layout.train])
            T1, SE1 = independent(P1, model.predict_proba(X1))
            T2, SE2 = independent(P2, model.predict_proba(X2))
            assert np.allclose([u["T1"], u["SE1"], u["T2"], u["SE2"]], [T1, SE1, T2, SE2], rtol=1e-12, atol=0)
            assert u["T1"] == recs[u["a"]]["T_ll"] and u["set1_equal"] and u["pass"]  # bitwise its record's
            if u["a"] == 0:
                assert u["T1"] == json.loads((loop_dir(src.root, iid) / "loop.json").read_text())["T_0"]
                assert u["pred_max_abs_diff_starter_cache"] == 0.0
            else:
                assert u["pred_max_abs_diff_record"] == 0.0  # the record's stored predictions, re-predicted
            if u["a"] == a:  # the final incumbent's own per-row losses are kept
                assert u["t_ll_max_abs_diff_incumbent_npz"] == 0.0
            assert abs(u["T2"] - u["T1"]) <= 3 * np.hypot(u["SE1"], u["SE2"])
            with np.load(tmp_path / "held" / RUN_ID / u["arrays"], allow_pickle=False) as z:  # held float64
                assert sorted(z.files) == ["t_ll_set1", "t_ll_set2"]
                assert all(z[k].dtype == np.float64 and z[k].shape == (PRIV,) for k in z.files)
    # the instance whose final incumbent is the starter runs both programs, each a fit and two predicts
    ids_b = [u["unit"] for u in units_of(tmp_path, B)]
    per_unit = {}
    for c in creates(docker):
        uid = unit_of_container(c, [u["unit"] for u in held(tmp_path)["units"]])
        per_unit.setdefault(uid, []).append(c[-1])
    assert len(ids_b) == 2 and all(sorted(per_unit[u]) == ["predict", "predict", "train"] for u in ids_b)
    ids_a = {u["a"]: u["unit"] for u in units_of(tmp_path, A)}
    assert sorted(per_unit[ids_a[0]]) == ["predict", "predict", "train"]
    assert per_unit[ids_a[src.final[A]]] == ["predict"] * 4  # stages A and B on each set, no fit
    # leaks: stdout held the status lines only (above); the committed files hold no time, duration, CPU total, unit
    # id, kept-model hash or attempt index, and they hold the held values' sha256
    out = tmp_path / "committed" / RUN_ID
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    texts = [(out / n).read_bytes() for n in ("meta.json", "summary.md")]
    assert all(b"\r\n" not in t for t in texts)  # LF line endings
    assert not [k for k in keys(meta) if re.search(r"(^|_)(utc|seconds|cpu|started|finished|duration|wait)(_|$)", k)]
    values = (tmp_path / "held" / RUN_ID / "values.json").read_bytes()
    assert meta["values_sha256"] == hashlib.sha256(values).hexdigest()
    assert (tmp_path / "held" / RUN_ID / "values.json.sha256").read_text().split()[0] == meta["values_sha256"]
    model = kept_dir(src.root, A, src.final[A]) / "model" / "model.pkl"
    hidden = [u["unit"] for u in v["units"]] + [kept_dir(src.root, A, src.final[A]).name, "final_incumbent",
                                                "a0000", f"a{src.final[A]:04d}", "starter_cache",
                                                hashlib.sha256(model.read_bytes()).hexdigest()]
    assert not [s for s in hidden if any(s.encode() in t for t in texts)]
    assert [sorted(i) for i in meta["instances"]] == [["card_hash", "instance_id", "status"]] * 2
    assert [i["status"] for i in meta["instances"]] == ["pass", "pass"] and meta["exit_reason"] == "completed"
    summary = texts[1].decode()
    assert "    test-spot-a: pass\n    test-spot-b: pass\n" in summary
    assert "1 − (1 − 2Φ(−3))^4 = 1.1%" in summary and "both sets share" in summary
    assert meta["prereg_version"] == FROZEN_PREREG_SHA256 and meta["redteam"]["redteam_run_id"] == "fake-redteam"


def test_check_kept_then_run_under_the_same_run_id(src, data, tmp_path, docker, capsys):
    """The operator's order (S2): ``check-kept`` first, then ``run`` with the same run id and held folder."""
    before = trees(src.root)
    assert kept(src.root, data, tmp_path) == 0
    assert capsys.readouterr().out == "true\n"
    assert spot(src.root, data, tmp_path) == 0
    assert capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    assert (tmp_path / "held" / RUN_ID / "check-kept.json").exists()
    assert held(tmp_path)["statuses"] == {A: "pass", B: "pass"}
    assert_untouched(src.root, before)


def test_three_workers_pass_without_a_deadlock(src, data, tmp_path, docker, capsys):
    """Three workers on three CPU slots (conftest's N100 profile): each unit takes its draws' slots before its own,
    and an instance's streams are released once both its units finished. A nested slot would hang; the join limit
    turns that into a failure."""
    root = clone(src.root, tmp_path / "src")
    before, res = trees(root), {}
    t = threading.Thread(target=lambda: res.update(rc=spot(root, data, tmp_path, "--workers", "3")), daemon=True)
    t.start()
    t.join(240)
    assert not t.is_alive(), "three workers hung"
    assert res["rc"] == 0 and capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    assert_untouched(root, before)
    assert len(held(tmp_path)["units"]) == 4


def keys(obj):
    if isinstance(obj, dict):
        for k, val in obj.items():
            yield k
            yield from keys(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from keys(val)


def test_the_rule_and_the_false_alarm_figure():
    from scipy import stats

    bound = 3 * np.hypot(0.01, 0.02)
    assert spotcheck.within_bound(0.5, 0.01, 0.5 + bound, 0.02) and spotcheck.within_bound(0.5, 0.01, 0.5 - bound, 0.02)
    assert not spotcheck.within_bound(0.5, 0.01, 0.5 + bound * (1 + 1e-9), 0.02)
    p = spotcheck.false_alarm(24)
    assert p == pytest.approx(1 - (1 - 2 * stats.norm.cdf(-3)) ** 24, rel=1e-12)
    assert round(p, 3) == 0.063 and round(100 * p) == 6


def recs_path(*steps):
    """Records of attempts 0..len(steps), each step accepted (True) or not, with the parents and incumbents the loop
    writes; and the final incumbent."""
    recs, inc = [{"a": 0, "accepted": True, "incumbent_after": 0, "parent_attempt": None}], 0
    for a, acc in enumerate(steps, start=1):
        recs.append({"a": a, "accepted": acc, "parent_attempt": inc, "incumbent_after": a if acc else inc})
        inc = a if acc else inc
    return recs, inc


def test_the_final_incumbent_is_cross_checked_three_ways():
    recs, inc = recs_path(False, True, False, True, False)
    info = {"final_incumbent": inc, "accepted": 2}
    assert inc == 4 and spotcheck.final_incumbent(recs, info) == 4
    assert spotcheck.final_incumbent(recs_path(False, False)[0], {"final_incumbent": 0, "accepted": 0}) == 0
    assert spotcheck.final_incumbent(recs, {**info, "final_incumbent": 2}) is None  # loop.json differs
    assert spotcheck.final_incumbent(recs, {**info, "accepted": 3}) is None  # loop.json's accepted count differs
    assert spotcheck.final_incumbent(recs, {**info, "final_incumbent": True}) is None
    for a, change in ((5, {"incumbent_after": 2}), (3, {"parent_attempt": 0}), (4, {"accepted": False})):
        bad = [dict(r) for r in recs]
        bad[a].update(change)  # the last record's incumbent_after; the walk; the last accepted record
        assert spotcheck.final_incumbent(bad, info) is None, (a, change)


def test_the_held_and_committed_folders_are_checked_against_gitignore():
    from bottomless.seeds import REPO_ROOT

    raw, out = REPO_ROOT / "results" / "raw" / "spotcheck" / "x", REPO_ROOT / "results" / "spotcheck" / "x"
    spotcheck.check_outputs(raw, out)
    with pytest.raises(SystemExit, match="not gitignored"):
        spotcheck.check_outputs(out, out)
    with pytest.raises(SystemExit, match="is gitignored"):
        spotcheck.check_outputs(raw, raw)
    assert (spotcheck.RAW_ROOT, spotcheck.OUT_ROOT) == (raw.parent, out.parent)
    assert spotcheck.held_ok(raw) and not spotcheck.held_ok(out)  # the error file is never written into `out`


def test_the_approved_selection_is_the_grid_s_draw_0_n_2000_loops():
    s = spotcheck.SpotSettings()
    cfg, specs = spotcheck.load_loops(s)
    assert len(specs) == 12 and len({x.instance_id for x in specs}) == 12
    assert all(x.loop_id == f"main-{x.instance_id}-d0-n2000-F1-D1-K100-luna-flex" for x in specs)
    assert s.run_ids == ("m2-f1-grid",) and cfg.machine == "h285" and s.se_multiple == 3.0
    assert all(spotcheck.plan_m(x, streams.FULL_LAYOUT) == 200_000 for x in specs)  # stage A at m_n, then B


# check-kept -------------------------------------------------------------------------------------------------------
def test_check_kept_is_true_for_lf_and_crlf_and_false_for_a_changed_kept_folder(src, data, tmp_path, docker,
                                                                                capsys):
    assert kept(src.root, data, tmp_path / "orig") == 0 and capsys.readouterr().out == "true\n"
    a = src.final[A]
    text = (kept_dir(src.root, A, a) / "work" / "train.py").read_bytes().replace(b"\r\n", b"\n")

    def flip(d: Path) -> None:
        b = bytearray((d / "model" / "model.pkl").read_bytes())
        b[len(b) // 2] ^= 1
        (d / "model" / "model.pkl").write_bytes(bytes(b))

    cases = {"lf": (lambda d: (d / "work" / "train.py").write_bytes(text), True),
             "crlf": (lambda d: (d / "work" / "train.py").write_bytes(text.replace(b"\n", b"\r\n")), True),
             "flip": (flip, False), "gone": (shutil.rmtree, False),
             "edit": (lambda d: (d / "work" / "train.py").write_bytes(text + b"# edited\n"), False),
             "extra": (lambda d: (d / "work" / "notes.txt").write_bytes(b"x"), False),
             "extra-top": (lambda d: (d / "extra.bin").write_bytes(b"x"), False)}
    for name, (change, want) in cases.items():
        root = clone(src.root, tmp_path / name)
        change(kept_dir(root, A, a))
        rc = kept(root, data, tmp_path / f"{name}-out")
        assert (rc, capsys.readouterr().out) == ((0, "true\n") if want else (1, "false\n")), name
        why = json.loads((tmp_path / f"{name}-out" / "held" / RUN_ID / "check-kept.json").read_text())
        assert bool(why["loops"][loop_dir(root, A).name]["kept"]) is not want, name  # why is held
    root = clone(src.root, tmp_path / "pinned")  # each pinned field that is not the current one
    spec_path = loop_dir(root, B) / "spec.json"
    spec = json.loads(spec_path.read_text())
    for field, why in (("science_hash", "the science hash differs from the current one"),
                       ("image_id", "the image id is not the approved one"),
                       ("key_fingerprint", "the key fingerprint is not this session's"),
                       ("card_hash", "the card hash differs from the current card")):
        spec_path.write_text(json.dumps({**spec, field: "0" * 64}))
        out = tmp_path / f"pinned-{field}"
        assert kept(root, data, out) == 1 and capsys.readouterr().out == "false\n", field
        loops = json.loads((out / "held" / RUN_ID / "check-kept.json").read_text())["loops"]
        assert loops[loop_dir(root, B).name] == {"loop": [], "kept": [], "pinned": [why]}, field
    assert not creates(docker)  # check-kept starts no container


def test_check_kept_s_false_on_an_error_has_its_own_exit_code(src, data, tmp_path, docker, capsys, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("an unexpected failure")

    monkeypatch.setattr(spotcheck, "inspect_loop", boom)
    assert kept(src.root, data, tmp_path) == spotcheck.EXIT_ERROR == 3
    out, err = capsys.readouterr()
    assert out == "false\n"  # the one line rule 5 asks for, but not the check's answer:
    assert err == ("error: the full text is in the held error file (check-kept did not check, so its false is no "
                   "answer)\n")
    assert "an unexpected failure" in (tmp_path / "held" / RUN_ID / "errors.log").read_text(encoding="utf-8")


# fail and incomplete ------------------------------------------------------------------------------------------------
def problems(tmp: Path) -> dict:
    return {iid: [p for kind in v["problems"].values() for p in kind] for iid, v in held(tmp)["instances"].items()}


def test_a_loop_not_done_and_an_edited_final_incumbent_fail(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    for iid, change in ((A, {"done": False}), (B, {"final_incumbent": 1})):
        p = loop_dir(root, iid) / "loop.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), **change}))
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: fail\n"
    assert problems(tmp_path) == {A: ["the loop is not done"], B: ["the final incumbent does not cross-check"]}
    assert not creates(docker) and held(tmp_path)["units"] == []  # no unit of a loop that fails runs


def test_a_loop_outside_the_run_list_or_in_two_runs_fails(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    other = root / "raw" / "other-run" / "loops"
    other.mkdir(parents=True)
    loop_dir(root, A).rename(other / loop_dir(root, A).name)  # A's loop is under a run outside the list
    shutil.copytree(loop_dir(root, B), root / "raw" / "replaced" / "loops" / loop_dir(root, B).name)
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: pass\n"
    assert problems(tmp_path)[A] == ["not a loop of the run-id list"]
    assert spot(root, data, tmp_path / "two", settings_over={"run_ids": ("grid-run", "replaced")}) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: fail\n"
    assert problems(tmp_path / "two")[B] == ["a loop of more than one run of the run-id list (a replacement)"]


def test_a_recorded_t_one_ulp_off_or_a_live_lock_fails_the_instance(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    recs = read_records(root, A)
    a = src.final[A]
    recs[a]["T_ll"] = float(np.nextafter(recs[a]["T_ll"], np.inf))
    write_records(root, A, recs)
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: pass\n"
    by = {u["a"]: u for u in units_of(tmp_path, A)}
    assert by[a]["set1_equal"] is False and by[a]["test_pass"] is True and by[0]["pass"] is True
    lock = loop_dir(root, B) / "lock.json"
    assert records.take_lock(lock, purpose="loop")  # this live process holds B's loop
    try:
        assert spot(root, data, tmp_path / "lock") == 1
    finally:
        records.release_lock(lock)
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: fail\n"
    assert problems(tmp_path / "lock")[B] == ["a live process holds the loop or its run"]


def test_the_starter_s_set_1_t_is_checked_against_record_0_and_loop_json(src, data, tmp_path, docker, capsys):
    """Rule 8, the starter: its set-1 T must be record 0's T_ll and loop.json's T_0, bitwise. A's loop.json T_0 is one
    ulp up (its starter fails, its incumbent passes); B's record 0 T_ll is one ulp up (B's final incumbent is the
    starter, so both its units fail)."""
    root = clone(src.root, tmp_path / "src")
    p = loop_dir(root, A) / "loop.json"
    info = json.loads(p.read_text())
    p.write_text(json.dumps({**info, "T_0": float(np.nextafter(info["T_0"], np.inf))}))
    recs = read_records(root, B)
    recs[0]["T_ll"] = float(np.nextafter(recs[0]["T_ll"], np.inf))
    write_records(root, B, recs)
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: fail\n"
    assert problems(tmp_path) == {A: [], B: []}  # the loops hold together: the set-1 checks failed
    by_a = {u["program"]: u for u in units_of(tmp_path, A)}
    assert by_a["starter"]["set1_equal"] is False and by_a["incumbent"]["pass"] is True
    assert [u["set1_equal"] for u in units_of(tmp_path, B)] == [False, False]
    assert all(u["test_pass"] for u in held(tmp_path)["units"])


def test_loop_state_failures_found_by_run(src, data, tmp_path, docker, capsys):
    """Each fails its own instance before any unit: a kept model byte, a non-string artifact_path, a pinned field,
    records not scored on every private row, a starter not at its seed, a record of an unexpected shape and a live
    lock on the source run."""
    def flip(root: Path) -> None:
        p = kept_dir(root, A, src.final[A]) / "model" / "model.pkl"
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 1
        p.write_bytes(bytes(b))

    def edit_record(root: Path, iid: str, a: int, **change) -> None:
        recs = read_records(root, iid)
        recs[a].update(change)
        write_records(root, iid, recs)

    def edit_spec(root: Path, iid: str, **change) -> None:
        p = loop_dir(root, iid) / "spec.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), **change}))

    seed_b = read_records(src.root, B)[0]["fit_seed"]
    cases = {
        "kept-and-pinned": (lambda r: (flip(r), edit_record(r, A, src.final[A], artifact_path=5),
                                       edit_spec(r, B, card_hash="0" * 64)),
                            {A: ["the record's artifact_path is not the kept folder",
                                 "model.pkl's sha256 is not the record's artifact_sha256"],
                             B: ["the card hash differs from the current card"]}),
        "rows-and-seed": (lambda r: (edit_record(r, A, src.final[A], T_rows=300),
                                     edit_record(r, B, 0, fit_seed=seed_b + 1)),
                          {A: ["a program's record is not a valid accepted one scored on every private row"],
                           B: ["index 0 is not the starter at its per-draw fit seed"]}),
        "shape-and-run-lock": (lambda r: ((loop_dir(r, A) / "loop.json").write_text("[1]"),
                                          records.take_lock(r / "raw" / RUN / "run.lock", purpose="loop run")),
                               {A: ["the records cannot be checked (AttributeError)"],
                                B: ["a live process holds the loop or its run"]}),
    }
    for name, (change, want) in cases.items():
        root = clone(src.root, tmp_path / name)
        change(root)
        before = trees(root)
        try:
            rc = spot(root, data, tmp_path / f"{name}-out")
            after = trees(root)
        finally:
            records.release_lock(root / "raw" / RUN / "run.lock")
        assert rc == 1 and capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: fail\n", name
        assert problems(tmp_path / f"{name}-out") == want, name
        assert after == before, name
    assert not creates(docker)  # no unit of a loop that fails runs


def test_a_spec_without_its_pinned_limits_fails_its_own_instance_only(src, data, tmp_path, docker, capsys):
    for name, drop in (("limits", "limits"), ("factor", "machine_time_factor")):
        root = clone(src.root, tmp_path / name)
        p = loop_dir(root, A) / "spec.json"
        p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != drop}))
        assert kept(root, data, tmp_path / f"{name}-k") == 1 and capsys.readouterr().out == "false\n", name
        assert spot(root, data, tmp_path / f"{name}-r") == 1, name
        assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: pass\n", name
        assert problems(tmp_path / f"{name}-r")[A] == [
            "spec.json does not pin the limits or machine factor its units run under"], name


def test_a_mismatched_set_2_p_fails_its_instance_only(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    d = pcache.set_dir(data.instance(A), "spotcheck", root / "spotp")
    for rec_path in sorted(d.glob("chunk_*.json")):  # P with its classes swapped, re-sealed so that it loads
        rec = json.loads(rec_path.read_text())
        npy = d / f"chunk_{rec['index']:05d}.npy"
        P = np.ascontiguousarray(np.load(npy)[:, ::-1])
        np.save(npy, P)
        rec_path.write_text(json.dumps({**rec, "p_sha256": hashlib.sha256(P.tobytes()).hexdigest()}))
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: fail\ntest-spot-b: pass\n"
    assert all(u["set1_equal"] and not u["test_pass"] for u in units_of(tmp_path, A))
    assert problems(tmp_path)[A] == []  # the loop holds together: the test itself failed


def test_one_instance_s_invalid_output_leaves_only_that_instance_incomplete(src, data, tmp_path, docker, capsys):
    """A container's own failure is the unit's alone: the session goes on, the other instance passes, and a later
    session runs only the failed units."""
    root = clone(src.root, tmp_path / "src")
    before, sa = trees(root), stream_of(A)

    def short_for_a(c):
        out = container(c)
        if c.mode == "predict" and sa in str(c.mounts.get("/data", "")):
            p = c.mounts["/out"] / "pred.npy"
            np.save(p, np.load(p)[:-1], allow_pickle=False)  # one row short: invalid output
        return out

    docker.behave = short_for_a
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: incomplete\ntest-spot-b: pass\n"
    v = held(tmp_path)
    assert [u["instance_id"] for u in v["units"]] == [B, B]
    failed = v["failed_units"]
    assert sorted(u["instance_id"] for u in failed) == [A, A]
    assert {u["failure_kind"] for u in failed} == {"invalid_output"} and {u["status"] for u in failed} == {"failed"}
    assert json.loads((tmp_path / "committed" / RUN_ID / "meta.json").read_text())["exit_reason"] == "completed"
    assert_untouched(root, before)
    n = len(docker.calls)
    docker.behave = container
    assert spot(root, data, tmp_path) == 0
    assert capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    ids_a = {u["unit"] for u in failed}
    again = {unit_of_container(c, ids_a | {u["unit"] for u in v["units"]}) for c in docker.calls[n:]
             if c[1] == "create"}
    assert again == ids_a  # only the failed units ran again
    assert {u["unit"] for u in units_of(tmp_path, A)} == ids_a and len(held(tmp_path)["units"]) == 4
    assert_untouched(root, before)


def test_a_time_out_or_docker_down_leaves_the_instances_incomplete(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    before = trees(root)
    docker.behave = lambda c: {"hang": True} if c.mode == "predict" else container(c)
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: incomplete\ntest-spot-b: incomplete\n"
    v = held(tmp_path)
    assert v["units"] == [] and len(v["failed_units"]) == 4  # every unit tried, none finished
    assert {u["failure_kind"] for u in v["failed_units"]} == {"predict_timeout"}
    assert_untouched(root, before)
    docker.behave, docker.create_fail = container, 3  # three launch failures trip the breaker: docker_down
    assert spot(root, data, tmp_path / "down") == 1
    out, err = capsys.readouterr()
    assert out == "test-spot-a: incomplete\ntest-spot-b: incomplete\n"
    meta = json.loads((tmp_path / "down" / "committed" / RUN_ID / "meta.json").read_text())
    assert meta["exit_reason"] == "paused: docker"
    v, out_dir = held(tmp_path / "down"), tmp_path / "down" / "committed" / RUN_ID
    assert v["units"] == [] and v["failed_units"] == [] and re.fullmatch(r"[0-9a-f]{32}", v["salt"])
    assert v["salt"] not in out + err  # this session's own salt
    assert all(v["salt"] not in f.read_text(encoding="utf-8") for f in out_dir.iterdir())
    docker.create_fail = 3
    assert spot(root, data, tmp_path / "down") == 1
    out, err = capsys.readouterr()
    salt = held(tmp_path / "down")["salt"]
    assert salt != v["salt"] and salt not in out + err and v["salt"] not in out + err
    assert all(salt not in f.read_text(encoding="utf-8") for f in out_dir.iterdir())
    assert json.loads((out_dir / "meta.json").read_text())["values_sha256"] != meta["values_sha256"]
    assert_untouched(root, before)


def test_infrastructure_after_the_retries_pauses_the_session(src, data, tmp_path, docker, capsys, monkeypatch):
    root = clone(src.root, tmp_path / "src")
    before, calls = trees(root), []

    def infra(self, h, stage, m):
        calls.append(stage)
        return evaluator.EvalResult("predict", "infra", "stream_invalid", "a stand-in stream fault")

    monkeypatch.setattr(evaluator.SandboxEvaluator, "predict", infra)
    assert spot(root, data, tmp_path) == 1
    assert capsys.readouterr().out == "test-spot-a: incomplete\ntest-spot-b: incomplete\n"
    assert len(calls) == evaluator.MAX_INFRA_RETRIES + 1  # the first unit's evaluation, launched afresh each time
    meta = json.loads((tmp_path / "committed" / RUN_ID / "meta.json").read_text())
    assert meta["exit_reason"] == "paused: infrastructure" and held(tmp_path)["units"] == []
    assert_untouched(root, before)


def test_a_resume_runs_only_the_unfinished_units(src, data, tmp_path, docker, capsys):
    root = clone(src.root, tmp_path / "src")
    before, started = trees(root), []

    def crash_at_fifth(c):
        started.append(c)
        if len(started) == 5:
            raise Crash("a hard kill mid-run")
        return container(c)

    docker.behave = crash_at_fifth
    with pytest.raises(Crash):
        spot(root, data, tmp_path)
    capsys.readouterr()
    assert_untouched(root, before)
    first = [r["unit"] for r in records.read_jsonl(tmp_path / "held" / RUN_ID / "units.jsonl")]
    assert len(first) == 1
    n = len(docker.calls)
    docker.behave = container
    assert spot(root, data, tmp_path) == 0
    assert capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    final = [r["unit"] for r in records.read_jsonl(tmp_path / "held" / RUN_ID / "units.jsonl")]
    assert len(final) == len(set(final)) == 4 and final[0] == first[0]
    again = {unit_of_container(c, final) for c in docker.calls[n:] if c[1] == "create"}
    assert again == set(final) - set(first)  # the finished unit ran no container again
    sessions = json.loads((tmp_path / "held" / RUN_ID / "meta.json").read_text())["sessions"]
    assert [s["exit_reason"] for s in sessions] == ["error", "completed"]
    assert_untouched(root, before)


def test_a_resume_after_a_hard_kill_s_leftovers(src, data, tmp_path, docker, capsys, monkeypatch):
    """What a real kill leaves (no ``finally``): both sets' roots with their streams and leases, the run lock and the
    leases of a dead process, and a new process's empty lease counts. The next session completes and removes them."""
    from gates import common

    root = clone(src.root, tmp_path / "src")
    before, started = trees(root), []

    def crash_at_fifth(c):
        started.append(c)
        if len(started) == 5:
            raise Crash("a hard kill mid-run")
        return container(c)

    docker.behave = crash_at_fifth
    with monkeypatch.context() as mp:  # what a hard kill skips
        mp.setattr(spotcheck, "_remove_set_roots", lambda sets, ev: None)
        mp.setattr(common.Draws, "release_all", lambda self, delete: [])
        mp.setattr(common.GateRun, "finish", lambda self, reason, **k: records.close_jsonl(self.units_path))
        with pytest.raises(Crash):
            spot(root, data, tmp_path)
    capsys.readouterr()
    mnt = (root / "LOCAL" / "mnt").resolve()
    own = {mounts.opaque_id(RUN_ID, "spotcheck", w) for w in spotcheck.SETS}
    assert own <= {p.name for p in mnt.iterdir()}  # the sets' roots are left
    me = records.self_identity()
    dead = {"pid": me["pid"], "created": me["created"] + 1}
    leases = [p for name in own for p in (mnt / name).rglob("leases/*.json")]
    assert leases
    for p in leases:
        p.write_text(json.dumps({**json.loads(p.read_text()), **dead}))
    lock = tmp_path / "held" / RUN_ID / "run.lock"
    lock.write_text(json.dumps({**json.loads(lock.read_text()), **dead}))
    with streams._USERS_LOCK:  # a new process starts with no lease counts
        streams._USERS.clear()
    docker.behave = container
    assert spot(root, data, tmp_path) == 0
    assert capsys.readouterr().out == "test-spot-a: pass\ntest-spot-b: pass\n"
    assert len(held(tmp_path)["units"]) == 4
    assert_untouched(root, before)


def test_an_unexpected_error_goes_to_the_held_error_file_only(src, data, tmp_path, docker, capsys, monkeypatch):
    root = clone(src.root, tmp_path / "src")
    before = trees(root)

    def boom(*a, **k):
        raise RuntimeError("an unexpected failure that names the value 0.1234")

    monkeypatch.setattr(spotcheck.loopscore, "score_stream", boom)
    assert spot(root, data, tmp_path) == spotcheck.EXIT_ERROR
    out, err = capsys.readouterr()
    assert out == "test-spot-a: incomplete\ntest-spot-b: incomplete\n" and "0.1234" not in out + err
    assert err == "error: the full text is in the held error file\n"
    assert "0.1234" in (tmp_path / "held" / RUN_ID / "errors.log").read_text(encoding="utf-8")
    assert_untouched(root, before)


def test_set_2_fed_set_1_s_inputs_is_an_error(src, data, tmp_path, docker, capsys, monkeypatch):
    """If set 2's draws read the private set (a regression in ``SpotData``), both sets score the same rows and every
    test would pass: the unit stops instead."""
    root = clone(src.root, tmp_path / "src")
    monkeypatch.setattr(spotcheck.SpotData, "private", lambda self, inst: self.data.private(inst))
    assert spot(root, data, tmp_path) == spotcheck.EXIT_ERROR
    assert capsys.readouterr().out == "test-spot-a: incomplete\ntest-spot-b: incomplete\n"
    assert "set 2's inputs are set 1's" in (tmp_path / "held" / RUN_ID / "errors.log").read_text(encoding="utf-8")
    assert held(tmp_path)["units"] == [] and not creates(docker)


# refusals -----------------------------------------------------------------------------------------------------------
NO_TIME = re.compile(r"\d{4}-\d\d-\d\d|\d\d:\d\d|\d{6,}")  # an ISO date, a clock time or a long number


def test_refusals_come_before_anything_is_written_or_started(src, data, tmp_path, docker, capsys, monkeypatch):
    def no_read(*a, **k):
        raise AssertionError("a loop record was read before a refusal")

    monkeypatch.setattr(spotcheck, "inspect_loop", no_read)  # rule 10: these refusals come before any record is read

    def refused(what: str, *args, root: Path = src.root, **over) -> str:
        """The refusal's stderr is the check's fixed line; its full text is the only file written."""
        t = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        rc = spot(root, data, t, *args, **over)
        out, err = capsys.readouterr()
        assert (rc, out) == (2, ""), err
        assert err == f"refused: {spotcheck.REFUSALS[what]} {HELD_LINE}\n" and not NO_TIME.search(err)
        written = sorted(p.relative_to(t).as_posix() for p in t.rglob("*") if p.is_file())
        assert len(written) == 1 and re.fullmatch(r"held/[^/]+/errors\.log", written[0]), written
        assert not creates(docker)
        return (t / written[0]).read_text(encoding="utf-8")

    assert "not clean" in refused("git", git={**CLEAN, "git_dirty_tracked": True})
    assert "not clean" in refused("git", git={**CLEAN, "git_untracked_code": None})
    assert "this machine is the n100" in refused("machine", roots_over={"host": "n100"})
    assert "--prereg-version" in refused("prereg", "--prereg-version", "0" * 64)
    draft = tmp_path / "PREREG.md"
    draft.write_bytes(FROZEN_PREREG.read_bytes())  # the frozen bytes, but not a committed file
    assert "not committed" in refused("prereg", prereg_path=draft)
    assert "names ['bottomless']" in refused("mount", roots_over={"mount": tmp_path / "bottomless-mnt"})
    assert "loop run's" in refused("run_id", "--run-id", "grid-run")
    assert "--workers" in refused("workers", "--workers", "4")
    # the cards and the spot-check P caches too come before any record is read (section 15, item 8: the swap)
    empty = tmp_path / "no-spot-p"
    empty.mkdir()
    assert "spot-check P cache does not load" in refused("spot_cache", pcache_root=empty)
    damaged = clone(src.root, tmp_path / "damaged")
    (pcache.set_dir(data.instance(A), "spotcheck", damaged / "spotp") / "manifest.json").write_text("{not json")
    assert "JSONDecodeError" in refused("spot_cache", root=damaged)
    with monkeypatch.context() as mp:
        mp.setattr(spotcheck.loopscore, "ORACLE_MAX_ERR", -1.0)
        assert "oracle error estimate is above" in refused("spot_cache")
    with monkeypatch.context() as mp:  # runner.CardData.instance's refusal, on the fixture's data
        real_instance = data.instance

        def card_mismatch(iid):
            if iid == B:
                raise runner.RunRefused(f"{iid}: card hash does not match its admission record")
            return real_instance(iid)

        mp.setattr(data, "instance", card_mismatch)
        assert "card hash does not match" in refused("other")

        def card_missing(iid):  # a card file that is missing: read in the cache check's one call, so its line
            if iid == B:
                raise FileNotFoundError(iid)
            return real_instance(iid)

        mp.setattr(data, "instance", card_missing)
        assert "the spot-check P cache does not load (FileNotFoundError)" in refused("spot_cache")

    def refuse(why):
        def f(*a, **k):
            raise runner.RunRefused(why)
        return f

    monkeypatch.setattr(runner, "check_image", refuse("the image differs"))
    assert "the image differs" in refused("sandbox")
    bypass_sandbox_gates(monkeypatch.setattr)
    monkeypatch.setattr(runner, "redteam_gate", refuse("no current red-team record"))
    assert "no current red-team record" in refused("sandbox")
    rc = kept(src.root, data, tmp_path / "kept")
    out, err = capsys.readouterr()
    assert (rc, out) == (2, "false\n")  # check-kept's one line, with its own exit code and no answer
    assert err == (f"refused: {spotcheck.REFUSALS['sandbox']} (check-kept did not check, so its false is no answer; "
                   f"the full text is in the held error file)\n")


def test_a_run_held_by_a_live_session_refuses_without_the_holder_s_times(src, data, tmp_path, docker, capsys):
    lock = tmp_path / "held" / RUN_ID / "run.lock"
    assert records.take_lock(lock, purpose="gate run", run_id=RUN_ID, gate="spotcheck")
    try:
        rc = spot(src.root, data, tmp_path)
    finally:
        records.release_lock(lock)
    out, err = capsys.readouterr()
    assert (rc, out) == (2, "") and err == f"refused: {spotcheck.REFUSALS['lock']} {HELD_LINE}\n"
    assert not NO_TIME.search(err)
    assert "taken_utc" in (tmp_path / "held" / RUN_ID / "errors.log").read_text(encoding="utf-8")  # held only
    assert not creates(docker)


def test_a_second_session_with_other_settings_refuses_by_the_params_check(src, data, tmp_path, docker, capsys):
    """``GateRun.start``'s params refusal, which comes after the loop records are read, as the lock's does: a second
    session under the same run id with another SE multiple refuses with exit 2 and the check's fixed line, starts no
    container and leaves the held values as they were (the 285H's review of #159, Nov 4, 15:15 UTC, point (m))."""
    assert spot(src.root, data, tmp_path) == 0
    capsys.readouterr()
    before, n = held(tmp_path), len(creates(docker))
    rc = spot(src.root, data, tmp_path, settings_over={"se_multiple": 4.0})
    out, err = capsys.readouterr()
    assert (rc, out) == (2, "") and err == f"refused: {spotcheck.REFUSALS['params']} {HELD_LINE}\n"
    assert not NO_TIME.search(err)
    assert "other settings or sources" in (tmp_path / "held" / RUN_ID / "errors.log").read_text(encoding="utf-8")
    assert len(creates(docker)) == n and held(tmp_path) == before


# the docstring ------------------------------------------------------------------------------------------------------
def test_the_docstring_says_when_the_root_is_searched_and_what_the_checks_trust():
    text = " ".join(spotcheck.__doc__.split())
    assert ("Windows looks in the current folder before the system path, unless the environment sets "
            "``NoDefaultCurrentDirectoryInExePath``." in text)
    assert ("Such a job takes its environment from Windows' stored settings, not from the launching shell, and neither "
            "the 285H nor the N100 stores the variable there, so the job searches the root even when that shell sets "
            "it." in text)
    assert ("``check-kept``, run in the foreground from the root, looks up ``git`` and ``docker`` by name too, and "
            "searches the root only when its shell does not set the variable." in text)
    assert "``_ignored``'s ``check-ignore`` and ``gates.prereg``'s, among others" in text and "the same way" not in text
    assert ("``cmd.exe`` tries each extension in ``PATHEXT``; Python's own start (``subprocess`` without a shell) adds "
            "only ``.exe``." in text)
    assert ("The same holds for ``bottomless.detach`` itself, run in the foreground from the root: it starts "
            "``powershell`` (for ``start`` and ``alive()``, which ``stop`` and ``status`` also call) and "
            "``taskkill`` (for ``stop``) by name." in text)
    assert ("The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git ignores. "
            "Everything else is trusted, not checked, for example: the venv (its ``Scripts`` folder, first on ``PATH`` "
            "under ``uv run``, and its packages), uv's Python folder, every folder on ``PATH`` up to and including "
            "those that hold ``git``, ``uv``, ``docker`` and ``powershell``, and PowerShell's module folders. A "
            "program, script or module placed in any of them can run in place of the one the code means, whatever "
            "``NoDefaultCurrentDirectoryInExePath`` says, and a package there can change the code that runs "
            "(approval page section 17, item 1)." in text)
    assert "Only a held ``set_root_left`` event records it" not in text
