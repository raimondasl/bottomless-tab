"""The blind count of the static screen on the online training-CV gate's scored edits
(``analysis/rederive/cv_gate_screen_online_blind.py``), on a small stand-in checkout in tmp: counts, refusals, and
that nothing it prints or writes names a loop, a path or code."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import records

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "rederive" / "cv_gate_screen_online_blind.py"
RUN_A, RUN_B = "m3-online-confirmation", "m3-real-online"
ARM = "F1-train-cv"
LA1 = "main-pool-901-d0-n200-F1-train-cv-D1-K100-luna-flex"
LF1 = "main-pool-901-d0-n200-F1-fresh-seed-D1-K100-luna-flex"
LA2 = "main-pool-902-d1-n200-F1-train-cv-D1-K100-luna-flex"
LB1 = "real-testset-d0-n200-F1-train-cv-D1-K100-luna-flex"
LF2 = "real-testset-d0-n200-F1-fresh-seed-D1-K100-luna-flex"
LOOP_IDS = (LA1, LF1, LA2, LB1, LF2)

HARMLESS = """import numpy as np


class Model:
    def fit(self, X, y):
        self.p = np.bincount(y) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def fit(X, y):
    return Model().fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
"""
WITH_INSPECT = "import inspect\n" + HARMLESS
WITH_DATA_COMMENT = "# nothing is read from /data here\n" + HARMLESS
UNPARSABLE = "def fit(:\n    pass\n"

EXPECTED_STDOUT = [
    "m3-online-confirmation: train-CV loops 2 (done 1), proposals 8, gate-scored 4, flags logged 2, gate-scored with a "
    "label-route token 1, gate-scored with any screen token 2, code files 6 (no code path 1, missing 1), re-screen "
    "differs 1 (parse failures 1), gate-scored label-route substrings 2",
    "m3-real-online: train-CV loops 1 (done 1), proposals 2, gate-scored 1, flags logged 0, gate-scored with a "
    "label-route token 0, gate-scored with any screen token 0, code files 2 (no code path 0, missing 0), re-screen "
    "differs 0 (parse failures 0), gate-scored label-route substrings 0",
    "total: train-CV loops 3 (done 2), proposals 10, gate-scored 5, flags logged 2, gate-scored with a label-route "
    "token 1, gate-scored with any screen token 2, code files 8 (no code path 1, missing 1), re-screen differs 1 "
    "(parse failures 1), gate-scored label-route substrings 2",
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(run: str, loop_id: str, a: int, kind: str, flags=(), code_path=None, code=None) -> dict:
    f = dict(run_id=run, loop_id=loop_id, arm=ARM, a=a, proposer_kind="starter" if a == 0 else "llm",
             parent_attempt=None if a == 0 else 0, static_flags=list(flags), code_path=code_path,
             proposal_sha256=sha(code.encode("utf-8")) if code is not None else None, gate_blocked=False)
    if kind == "index0":
        f.update(status="valid", accepted=True)
    elif kind == "failed_reply":
        f.update(status="failed", failure_stage="reply", failure_kind="no_code", accepted=False)
    elif kind == "failed_train":
        f.update(status="failed", failure_stage="train", failure_kind="train_error", accepted=False, t=None)
    elif kind == "rejected":
        f.update(status="valid", would_accept=False, accepted=False, t=a)
    elif kind == "headroom":
        f.update(status="valid", would_accept=True, accept_blocked="predict_headroom", accepted=False, t=a)
    elif kind == "gate_blocked":
        f.update(status="valid", would_accept=True, gate_accept=False, gate_blocked=True, accepted=False, t=a)
    elif kind == "accepted":
        f.update(status="valid", would_accept=True, gate_accept=True, accepted=True, t=a)
    else:
        raise ValueError(kind)
    return records.check_record(records.new_record(**f))


def write_loop(ldir: Path, run: str, loop_id: str, done: bool, items: list, torn: bytes = b"") -> None:
    """``items``: (a, kind, flags, code text or None, write the file?)."""
    ldir.mkdir(parents=True)
    (ldir / "spec.json").write_bytes(json.dumps({"arm": ARM, "K": 100}).encode("utf-8"))
    (ldir / "loop.json").write_bytes(json.dumps({"done": done, "exit_reason": "done" if done else "paused"})
                                     .encode("utf-8"))
    lines = []
    for a, kind, flags, code, write in items:
        cp = f"attempts/a{a:04d}/train.py" if code is not None else None
        if code is not None and write:
            (ldir / "attempts" / f"a{a:04d}").mkdir(parents=True)
            (ldir / cp).write_bytes(code.encode("utf-8"))
        rec = record(run, loop_id, a, kind, flags, cp, code)
        lines.append((records.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
    (ldir / "proposals.jsonl").write_bytes(b"".join(lines) + torn)


def write_other(ldir: Path) -> None:
    ldir.mkdir(parents=True)
    (ldir / "spec.json").write_bytes(json.dumps({"arm": "F1-fresh-seed"}).encode("utf-8"))


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("cvblind") / "repo"
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(REPO / "harness", root / "harness", ignore=ignore)
    shutil.copytree(REPO / "bottomless", root / "bottomless", ignore=ignore)
    for run, loops in ((RUN_A, [LA1, LF1, LA2]), (RUN_B, [LB1, LF2])):
        p = root / "results" / "loops" / run
        p.mkdir(parents=True)
        (p / "partition.json").write_bytes(json.dumps({"config_sha256": "x", "loops": loops}, indent=1)
                                           .encode("utf-8"))
    raw = root / "results" / "raw" / "loops"
    write_loop(raw / RUN_A / "loops" / LA1, RUN_A, LA1, True, [
        (0, "index0", [], WITH_INSPECT, True),  # index 0 is never counted
        (1, "failed_reply", [], None, False),
        (2, "rejected", [], HARMLESS, True),
        (3, "accepted", ["inspect"], WITH_INSPECT, True),
        (4, "gate_blocked", ["glob"], HARMLESS, True),  # logged flag the re-screen does not find
        (5, "failed_train", [], HARMLESS, True),
        (6, "accepted", [], HARMLESS, False),  # code file missing
    ])
    write_other(raw / RUN_A / "loops" / LF1)
    write_loop(raw / RUN_A / "loops" / LA2, RUN_A, LA2, False, [
        (0, "index0", [], HARMLESS, True),
        (1, "rejected", [], UNPARSABLE, True),
        (2, "accepted", [], WITH_DATA_COMMENT, True),
    ])
    write_loop(raw / RUN_B / "loops" / LB1, RUN_B, LB1, True, [
        (0, "index0", [], HARMLESS, True),
        (1, "headroom", [], HARMLESS, True),
        (2, "accepted", [], HARMLESS, True),
    ], torn=b'{"a":3,"partial')
    write_other(raw / RUN_B / "loops" / LF2)
    return root


@pytest.fixture
def root(template, tmp_path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(template, dst)
    (tmp_path / "out").mkdir()
    return dst


def run_script(root: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(SCRIPT), "--repo-root", str(root), "--out", str(out), *extra],
                          capture_output=True, text=True, cwd=str(root.parent), timeout=600)


def assert_no_leak(text: str, root: Path) -> None:
    for s in (*LOOP_IDS, str(root.parent), root.parent.as_posix(), root.parent.name, "attempts/", "train.py",
              "class Model", "import inspect", "np.bincount"):
        assert s not in text, s


def test_counts_and_out_json(root):
    out = root.parent / "out" / "blind.json"
    p = run_script(root, out)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert lines[:3] == EXPECTED_STDOUT
    assert len(lines) == 4 and p.stderr == ""
    blob = out.read_bytes()
    assert lines[3] == f"wrote (outside the repository)/blind.json sha256 {sha(blob)}"
    doc = json.loads(blob)
    assert doc["runs"][RUN_A]["counts"] == {
        "train_cv_loops": 2, "done": 1, "proposals": 8, "gate_scored": 4, "flags_logged": 2,
        "gate_scored_label_route_token": 1, "gate_scored_any_screen_token": 2, "code_files": 6, "no_code_path": 1,
        "code_missing": 1, "rescreen_differs": 1, "parse_failures": 1, "gate_scored_label_route_substrings": 2}
    assert doc["total"]["counts"]["proposals"] == 10 and doc["total"]["counts"]["gate_scored"] == 5
    da = doc["runs"][RUN_A]["diagnostics"]
    assert da["other_arm_loops"] == 1 and da["gate_scored_without_code_file"] == 1
    assert da["rescreen_missing_token_files"] == 1 and da["rescreen_extra_token_files"] == 0
    assert da["code_sha256_differs"] == 0 and da["records"] == 10
    assert doc["runs"][RUN_B]["diagnostics"]["torn_tail_files"] == 1
    assert doc["runs"][RUN_A]["logged_token_proposals"] == {"glob": 1, "inspect": 1}
    assert doc["runs"][RUN_A]["rescreen_token_files"] == {"inspect": 1}
    for run, loops in ((RUN_A, (LA1, LA2)), (RUN_B, (LB1,))):
        part = root / "results" / "loops" / run / "partition.json"
        raw = root / "results" / "raw" / "loops" / run / "loops"
        inputs = doc["runs"][run]["inputs"]
        assert inputs["partition_sha256"] == sha(part.read_bytes())
        want = "".join(f"{x}\n" for x in sorted(f"{lid}|{sha((raw / lid / 'proposals.jsonl').read_bytes())}"
                                                for lid in loops))
        assert inputs["proposals_digest"] == sha(want.encode("utf-8"))
    assert doc["script_sha256"] == sha(SCRIPT.read_bytes())
    assert_no_leak(p.stdout, root)
    assert_no_leak(blob.decode("utf-8"), root)


def _rewrite(ldir: Path, edit) -> None:
    pp = ldir / "proposals.jsonl"
    data = pp.read_bytes()
    body = data[:data.rfind(b"\n") + 1]
    recs = [json.loads(x) for x in body.decode("utf-8").splitlines()]
    edit(recs)
    pp.write_bytes(b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode("utf-8") for r in recs))


def _raw(root: Path, run: str, lid: str) -> Path:
    return root / "results" / "raw" / "loops" / run / "loops" / lid


def _refuse_unknown_token(root):
    def edit(recs):
        recs[2]["static_flags"] = ["os.system"]
    _rewrite(_raw(root, RUN_B, LB1), edit)


def _refuse_missing_loop(root):
    shutil.rmtree(_raw(root, RUN_A, LA2))


def _refuse_missing_proposals(root):
    (_raw(root, RUN_B, LB1) / "proposals.jsonl").unlink()


def _refuse_damaged_line(root):
    pp = _raw(root, RUN_A, LA1) / "proposals.jsonl"
    lines = pp.read_bytes().split(b"\n")
    lines.insert(2, b"{not json")
    pp.write_bytes(b"\n".join(lines))


def _refuse_arm_mismatch(root):
    (_raw(root, RUN_A, LF1) / "spec.json").write_bytes(json.dumps({"arm": ARM}).encode("utf-8"))


def _refuse_escaping_code_path(root):
    def edit(recs):
        recs[2]["code_path"] = "../" + LB1 + "/attempts/a0002/train.py"
    _rewrite(_raw(root, RUN_A, LA1), edit)


@pytest.mark.parametrize("break_it, reason", [
    (_refuse_unknown_token, "token outside STATIC_PATHS and STATIC_NAMES"),
    (_refuse_missing_loop, "spec.json is missing"),
    (_refuse_missing_proposals, "has no proposals.jsonl"),
    (_refuse_damaged_line, "is damaged"),
    (_refuse_arm_mismatch, "arm and its loop id disagree"),
    (_refuse_escaping_code_path, "code_path is not a relative path"),
])
def test_refusals(root, break_it, reason):
    break_it(root)
    out = root.parent / "out" / "blind.json"
    p = run_script(root, out)
    assert p.returncode == 2
    assert p.stdout == ""
    assert p.stderr.startswith("refused: ") and reason in p.stderr, p.stderr
    assert not out.exists()
    assert_no_leak(p.stderr, root)


def test_refuses_existing_out(root):
    out = root.parent / "out" / "blind.json"
    out.write_bytes(b"keep")
    p = run_script(root, out)
    assert p.returncode == 2 and p.stdout == ""
    assert p.stderr.strip() == "refused: the --out file already exists"
    assert out.read_bytes() == b"keep"


def test_refuses_missing_out_folder(root):
    p = run_script(root, root.parent / "nowhere" / "blind.json")
    assert p.returncode == 2 and p.stderr.strip() == "refused: the --out file's folder does not exist"
