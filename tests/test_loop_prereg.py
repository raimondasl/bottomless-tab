"""The runner's PREREG version (PREREG section 12, freeze list row 59, design §8.2), on the fake sandbox.

``run --prereg-version`` takes the sha256 of the frozen PREREG.md, or a prefix of at least 12 hex digits, checked as
the gate commands check it (``gates.prereg``); every loop's spec.json and the meta start block record the full hash as
``prereg_version``, and nothing else in the spec or the experiment key changes. Without the flag the field stays null,
as in every run before the freeze. A draft, a wrong hash, a short or empty one and a file changed after its commit
are refused before the session makes any folder (and on the command line before the master key is read). A loop
keeps the version it started under: resuming it under none or under another frozen version is a ``SpecMismatch``.
Each test builds its own small git repository holding a committed PREREG.md.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace

import pytest

from harness import config, records, runner
from loop_fakes import config_dict, roots

FROZEN = "# PREREG: Bottomless\n\nFrozen text.\n"
DRAFT = "# PREREG: Bottomless (DRAFT)\n\nDraft text, not frozen.\n"


def _git(repo, *a) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


def _commit(repo, name: str, text: str) -> str:
    """Commit ``text`` as ``repo/name``; returns its sha256 (the version string)."""
    (repo / name).write_bytes(text.encode())
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "--allow-empty", "-m", f"{name}")
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "core.autocrlf", "false")
    return r


def _loop(rts, run_id: str) -> tuple[dict, dict, dict]:
    """The run's one loop: its spec.json, its meta start block entry and the meta start block."""
    meta = records.read_json(rts.committed / run_id / "meta.json")["start"]
    (loop_id, entry), = meta["loops"].items()
    return records.read_json(rts.raw / run_id / "loops" / loop_id / "spec.json"), entry, meta


def test_a_run_records_the_full_hash_and_nothing_else_changes(loop_data, tmp_path, repo):
    sha = _commit(repo, "PREREG.md", FROZEN)
    rts = replace(roots(tmp_path), prereg=repo / "PREREG.md")
    cfg = config.parse_config(config_dict(K=2))
    out = runner.Session(cfg, "null", runner.Options(fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done"
    cfg_path = tmp_path / "m1-test.json"
    cfg_path.write_text(json.dumps(config_dict(K=2)), encoding="utf-8")
    argv = ["run", "--config", str(cfg_path), "--run-id", "set", "--fake-sandbox", "--prereg-version", sha[:12]]
    assert runner.main(argv, roots=rts, data=loop_data) == 0  # the command line, with a 12-digit prefix
    spec0, entry0, meta0 = _loop(rts, "null")
    spec1, entry1, meta1 = _loop(rts, "set")
    assert spec0["prereg_version"] is None and meta0["prereg_version"] is None  # pre-PREREG: null, as before
    assert spec1["prereg_version"] == entry1["prereg_version"] == meta1["prereg_version"] == sha  # the full hash
    assert {k for k in set(spec0) | set(spec1) if spec0.get(k, "<absent>") != spec1.get(k, "<absent>")} == \
        {"prereg_version"}
    assert entry0["experiment_key_id"] == entry1["experiment_key_id"]  # not keyed (config.KEY_EXCLUDED)


@pytest.mark.parametrize("case", ["draft", "wrong hash", "draft's hash", "short prefix", "not hex", "empty",
                                  "changed after its commit", "untracked"])
def test_a_version_that_names_no_frozen_prereg_is_refused_before_anything_is_made(loop_data, tmp_path, repo,
                                                                                    monkeypatch, case):
    sha = _commit(repo, "PREREG.md", FROZEN)
    draft = _commit(repo, "DRAFT.md", DRAFT)
    path = repo / ("DRAFT.md" if case == "draft" else "PREREG.md")
    version = {"draft": draft, "wrong hash": "0" * 64, "draft's hash": draft, "short prefix": sha[:11],
               "not hex": "z" * 64, "empty": ""}.get(case, sha)
    if case == "changed after its commit":
        path.write_bytes((FROZEN + "Edited.\n").encode())
        version = hashlib.sha256(path.read_bytes()).hexdigest()
    if case == "untracked":
        path = repo / "NEW.md"
        path.write_bytes(FROZEN.encode())
    rts = replace(roots(tmp_path), prereg=path)
    cfg = config.parse_config(config_dict(K=2))
    with pytest.raises(runner.RunRefused, match="prereg"):
        runner.Session(cfg, "r", runner.Options(fake_sandbox=True, prereg_version=version), rts, loop_data).run()
    assert not (rts.raw / "r").exists() and not (rts.committed / "r").exists()
    monkeypatch.setattr(runner, "CardData", lambda: pytest.fail("the master key was read"))
    cfg_path = tmp_path / "m1-test.json"
    cfg_path.write_text(json.dumps(config_dict(K=2)), encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="prereg"):
        runner.main(["run", "--config", str(cfg_path), "--run-id", "r", "--fake-sandbox", "--prereg-version", version],
                    roots=rts)
    assert not (rts.raw / "r").exists() and not (rts.committed / "r").exists()


def test_a_loop_keeps_the_version_it_started_under(loop_data, tmp_path, repo):
    sha = _commit(repo, "PREREG.md", FROZEN)
    rts = replace(roots(tmp_path), prereg=repo / "PREREG.md")
    cfg = config.parse_config(config_dict(K=2))

    def session(version: str | None, **kw) -> dict:
        return runner.Session(cfg, "r", runner.Options(fake_sandbox=True, prereg_version=version, **kw), rts,
                              loop_data).run()

    def mismatch(version: str | None) -> None:
        out = session(version)
        (info,) = out["loops"].values()
        assert out["exit_reason"] == "error" and info["error"] == "SpecMismatch"
        errors = [r for r in records.read_jsonl(rts.committed / "r" / "sessions.jsonl") if r["type"] == "error"]
        assert errors[-1]["error"] == "SpecMismatch" and "prereg_version" in errors[-1]["message"]

    assert session(sha, max_minutes=0.0)["exit_reason"] == "time limit"  # index 0 committed, the loop not done
    spec, _, meta = _loop(rts, "r")
    assert spec["prereg_version"] == meta["prereg_version"] == sha
    mismatch(None)  # resumed with no version
    amended = _commit(repo, "PREREG.md", FROZEN + "Amendment 1.\n")  # a dated amendment: a new version string
    with pytest.raises(runner.RunRefused, match="prereg"):  # the gates' check: only the committed file's hash
        session(sha)
    mismatch(amended)  # resumed under the amended version
    assert _commit(repo, "PREREG.md", FROZEN) == sha  # the file as the loop started under it
    assert session(sha[:16])["exit_reason"] == "done"  # resumed under its own version (a prefix of it)
    spec, entry, meta = _loop(rts, "r")
    assert spec["prereg_version"] == entry["prereg_version"] == meta["prereg_version"] == sha
