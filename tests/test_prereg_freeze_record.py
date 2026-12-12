"""The PREREG freeze record (analysis/prereg_freeze_record.py): the committed record recomputes exactly, and the
script refuses what it should.

The recomputation writes into a temporary folder and compares, with every committed record under
``results/prereg-freeze/``, only the values PREREG freezes (``frozen``): the template versions and their constants and
parts, the science hash of each M2 proposer kind and the red-team hash, the gates' tree id, file and runner hashes,
prompt version and printed list, the gate settings and settings.json byte for byte, and the four analysis files'
sha256. A change to any of them makes the first test fail: a frozen value has moved, which PREREG treats as a dated
amendment. The science and red-team hashes moved by the before-M3 amendment (PREREG section 11, entry 34) are
compared with the values it records (``AMENDED_SCIENCE``, ``AMENDED_REDTEAM``) instead; the record keeps the
frozen ones. Values recorded for reference only (the infra, draw-cache and scripted hashes, the code manifest and file
lists, the h285 profile's factor at the code commit) are not compared, so an infra-only change such as the M2 configs
does not fail it. A ``gates/`` file a dated amendment has changed (``AMENDED_GATES``) is compared at the code commit
instead: the record still holds its frozen hash, and its current hash, and the runner hashes that read it, are not
compared.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from pathlib import Path

import pytest

from analysis import prereg_freeze_record as pfr

REPO = Path(__file__).resolve().parent.parent
RECORDS = sorted((REPO / "results" / "prereg-freeze").glob("*/record.json"))


def _have_code_commit() -> bool:
    p = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{pfr.CODE_COMMIT}^{{commit}}"],
                       capture_output=True)
    return p.returncode == 0


needs_commit = pytest.mark.skipif(not _have_code_commit(), reason=f"{pfr.CODE_COMMIT[:12]} is not in this clone")


def _clean_state() -> dict:
    return {"git_commit": "0" * 40, "git_dirty_tracked": False, "tracked_changes": [], "git_untracked_code": False,
            "untracked_code": [], "code_commit": pfr.CODE_COMMIT, "code_commit_is_ancestor": True,
            "identical_to_code_commit": {p: True for p in pfr.IDENTITY_PATHS}, "identity_command": "x",
            "gates_tree_id_at_head": "x"}


def frozen(rec: dict) -> dict:
    """The values PREREG freezes (sections 5.4, 7.2 and 8), out of a record."""
    tv, ch, g = rec["template_versions"], rec["code_hashes"], rec["gates"]
    return {"template_versions": {k: tv[k] for k in ("rows", "constants", "template_parts",
                                                     "factor_not_hashed_285h_0292_vs_0303")},
            "science_hash": {k: ch["science_hash"][k] for k in ch["m2_proposer_kinds"]},
            "redteam_hash": ch["redteam_hash"],
            "gates": {k: g[k] for k in ("tree_id", "files_sha256", "prompt_version", "runner_code_sha256",
                                        "unfrozen_list_sha256")},
            "settings": rec["settings"], "settings_json_sha256": rec["settings_json_sha256"],
            "analysis_sha256": rec["analysis"]["sha256"]}


# gates/ files changed after the freeze by a dated amendment (PREREG section 11: a gates/ change is a dated amendment
# naming its files, with gates.unfrozen's settings and the SCM outputs shown unchanged on a synthetic export)
AMENDED_GATES = {"gates/common.py": "B13 and C (decisions 2026-10-27); the before-M3 amendment (the real-data path)",
                 "gates/judge.py": "B13 (decisions 2026-10-27); the before-M3 amendment (the real-data path)",
                 "gates/occam.py": "B13 and C (decisions 2026-10-27); the before-M3 amendment (the real-data path)",
                 "gates/paid.py": "C (decisions 2026-10-27)",
                 "gates/evaluate.py": "the before-M3 amendment (the real-data path)",
                 "gates/replay.py": "the before-M3 amendment (the real-data path)"}
# the science and red-team hashes the before-M3 amendment records (PREREG section 11, entry 34, 2026-11-16): the
# code has them since #186 (aedeeba); the committed freeze record keeps the frozen ones (PREREG section 5.4)
AMENDED_SCIENCE = {"llm": "4395d93eb58229df35437bda8421411bd8b94839558d261eaecf43b636e7c059",
                   "c2": "a40543e58f59b93b805ea15b2b9a25d7ee85864614e4223ed3425d1cf9717607",
                   "c3-random": "4858fa566e4979dd584cdf43f639605f1ca9c945820ccd5f00193f199a426933",
                   "c3-tpe": "4858fa566e4979dd584cdf43f639605f1ca9c945820ccd5f00193f199a426933",
                   "c5": "0fb80f0ff40eb62ee155be79b642a55baf8e803827492ac2ec68af873a7aaaf6"}
AMENDED_REDTEAM = "07ab8f48e672f73a70f3b6ecd2403ae62e82ce1df76e07eb0304eabf0e29d97e"


def _at_code_commit(path: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{pfr.CODE_COMMIT}:{path}"], capture_output=True,
                          check=True).stdout


def unamended(f: dict) -> dict:
    """``frozen``'s values without the amended files' current hashes and the runner hashes that read them."""
    g = f["gates"]
    runners = {k: v for k, v in g["runner_code_sha256"].items()
               if k == "gates.evaluate" or not {f"gates/{m}" for m in pfr.RUNNER_CODE[k]} & set(AMENDED_GATES)}
    runners["gates.evaluate"] = {p: h for p, h in runners["gates.evaluate"].items() if p not in AMENDED_GATES}
    files = {p: h for p, h in g["files_sha256"].items() if p not in AMENDED_GATES}
    return {**f, "gates": {**g, "files_sha256": files, "runner_code_sha256": runners}}


def _hashes(obj):
    """Every 40- or 64-hex-digit string in ``obj``."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _hashes(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _hashes(v)
    elif isinstance(obj, str) and len(obj) in (40, 64) and all(c in "0123456789abcdef" for c in obj):
        yield obj


@needs_commit
def test_the_committed_record_recomputes(tmp_path):
    assert RECORDS, "no committed prereg-freeze record"
    fresh = pfr.build(tmp_path / "r", run_id="test", state=pfr.git_checks(), command="test")
    fresh_settings = (tmp_path / "r" / "settings.json").read_bytes()
    for path in RECORDS:
        committed = json.loads(path.read_text(encoding="utf-8"))
        c, f = unamended(frozen(committed)), unamended(frozen(fresh))
        assert f["science_hash"] == AMENDED_SCIENCE and f["redteam_hash"] == AMENDED_REDTEAM  # entry 34's values
        assert c["science_hash"] != AMENDED_SCIENCE and c["redteam_hash"] != AMENDED_REDTEAM  # the record's frozen ones
        assert {k: v for k, v in c.items() if k not in ("science_hash", "redteam_hash")} == \
            {k: v for k, v in f.items() if k not in ("science_hash", "redteam_hash")}
        g = committed["gates"]  # the amended files: the record's hashes are their bytes at the code commit
        for p in AMENDED_GATES:
            want = hashlib.sha256(_at_code_commit(p)).hexdigest()
            assert g["files_sha256"][p] == g["runner_code_sha256"]["gates.evaluate"][p] == want
        for name, mods in pfr.RUNNER_CODE.items():
            h = hashlib.sha256()
            for m in mods:
                h.update(_at_code_commit(f"gates/{m}"))
            assert g["runner_code_sha256"][name] == h.hexdigest()
        assert (path.parent / "settings.json").read_bytes() == fresh_settings
        assert sorted(committed["code_hashes"]["m2_proposer_kinds"]) == ["c2", "c3-random", "c3-tpe", "c5", "llm"]


def test_the_summary_states_every_frozen_hash():
    """summary.md is the readable statement of the frozen values: every frozen hash of record.json appears in it
    (the template parts' own hashes, which only record.json lists, aside)."""
    assert RECORDS, "no committed prereg-freeze record"
    for path in RECORDS:
        rec = json.loads(path.read_text(encoding="utf-8"))
        md = (path.parent / "summary.md").read_text(encoding="utf-8")
        f = frozen(rec)
        want = set(_hashes({k: v for k, v in f.items() if k != "settings"})) - \
            set(_hashes(f["template_versions"]["template_parts"]))
        missing = sorted(h for h in want if h not in md)
        assert not missing, missing


def test_the_committed_record_was_made_on_a_clean_tree_identical_to_the_code_commit():
    assert RECORDS, "no committed prereg-freeze record"
    for path in RECORDS:
        rec = json.loads(path.read_text(encoding="utf-8"))
        st = rec["generated_at"]
        assert st["git_dirty_tracked"] is False and st["git_untracked_code"] is False
        assert st["code_commit"] == pfr.CODE_COMMIT == rec["code_commit"]["commit"]
        assert st["code_commit_is_ancestor"] is True
        assert st["identical_to_code_commit"] == {p: True for p in pfr.IDENTITY_PATHS}
        assert st["gates_tree_id_at_head"] == rec["gates"]["tree_id"]
        meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
        assert meta["git_dirty"] is False and meta["git_commit"] == st["git_commit"]
        for name in ("record.json", "settings.json", "summary.md"):
            assert meta["outputs_sha256"][name] == hashlib.sha256((path.parent / name).read_bytes()).hexdigest()


def test_the_settings_hash_is_the_files_and_the_summary_states_it():
    assert RECORDS, "no committed prereg-freeze record"
    for path in RECORDS:
        rec = json.loads(path.read_text(encoding="utf-8"))
        raw = (path.parent / "settings.json").read_bytes()
        assert rec["settings_json_sha256"] == hashlib.sha256(raw).hexdigest()
        assert raw == pfr.canonical(json.loads(raw.decode("utf-8")))  # canonical form
        assert json.loads(raw.decode("utf-8")) == rec["settings"]
        assert rec["settings_json_sha256"] in (path.parent / "summary.md").read_text(encoding="utf-8")


GATE_SETTINGS_FILES = {"gates.occam run": "m2-occam-settings.json", "gates.judge run": "m2-judge-settings.json"}


def test_the_committed_gate_settings_files_give_the_frozen_settings():
    """The record's gap (summary.md, "Gaps"): gates.occam run and gates.judge run take a --settings file, and a
    confirmatory run's meta.json settings_sha256 must equal the recorded one. The two committed files under
    harness/configs/gates/ (#67, 2026-10-26) hold the record's settings object of each command, in canonical JSON, and
    the command's own reader (settings_from_json) and common.settings_hash give the frozen settings_sha256."""
    from gates import common, judge, occam

    readers = {"gates.occam run": occam.settings_from_json, "gates.judge run": judge.settings_from_json}
    assert RECORDS, "no committed prereg-freeze record"
    for path in RECORDS:
        settings = json.loads((path.parent / "settings.json").read_text(encoding="utf-8"))
        for cmd, name in GATE_SETTINGS_FILES.items():
            raw = (REPO / "harness" / "configs" / "gates" / name).read_bytes()
            obj = json.loads(raw.decode("utf-8"))
            assert raw == pfr.canonical(obj) and obj == settings[cmd]["settings"], name
            s = readers[cmd](obj)
            assert common.settings_dict(s) == settings[cmd]["settings"], name
            assert common.settings_hash(s) == settings[cmd]["settings_sha256"], name
    # beside them only M3's real-data settings files, which tests/test_m3_gate_settings.py pins to these with
    # gates.common.REAL_SETTINGS applied
    names = sorted(p.name for p in (REPO / "harness" / "configs" / "gates").iterdir())
    assert sorted(n for n in names if n.startswith("m2-")) == sorted(GATE_SETTINGS_FILES.values())
    assert sorted(n for n in names if not n.startswith("m2-")) == sorted(
        f"m3-real-{g}-settings.json" for g in ("judge", "occam", "fresh-seed", "train-cv"))


def test_the_record_holds_what_prereg_names():
    assert RECORDS, "no committed prereg-freeze record"
    rec = json.loads(RECORDS[-1].read_text(encoding="utf-8"))
    rows = {(r["machine"], r["machine_time_factor"], r["accept_predict_headroom"]): r
            for r in rec["template_versions"]["rows"]}
    assert set(rows) == {("n100", None, None), ("n100", None, 0.8), ("h285", 0.292, None), ("h285", 0.292, 0.8)}
    assert rows[("n100", None, 0.8)]["base_template_version"] == rows[("n100", None, None)]["template_version"]
    assert rows[("h285", 0.292, 0.8)]["base_template_version"] == rows[("h285", 0.292, None)]["template_version"]
    assert all(v["equal"] for v in rec["template_versions"]["factor_not_hashed_285h_0292_vs_0303"].values())
    assert sorted(rec["code_hashes"]["science_hash"]) == sorted(("llm", "c2", "c3-random", "c3-tpe", "c5"))
    assert rec["gates"]["prompt_version"]["PROMPT_VERSION"].startswith("f90abca04714c88a")
    assert set(rec["settings"]) == {"gates.evaluate --seed-namespace scm", "gates.evaluate --seed-namespace real",
                                    "gates.replay run --gate fresh-seed", "gates.replay run --gate train-cv",
                                    "gates.occam run", "gates.judge run"}
    assert set(rec["analysis"]["sha256"]) == set(pfr.ANALYSIS_FILES)
    assert all(rec["settings_round_trip"].values())


def test_the_script_hashes_as_each_runner_records():
    """The runners' own calls, so the record's code_sha256 and template versions are the ones a run records."""
    from gates import evaluate, judge, occam, replay
    from harness import runner

    for mod, files in ((replay, pfr.RUNNER_CODE["gates.replay (fresh-seed and train-cv)"]),
                       (occam, pfr.RUNNER_CODE["gates.occam"]), (judge, pfr.RUNNER_CODE["gates.judge"])):
        call = "common.code_hash(" + ", ".join(f'"{n}"' for n in files) + ")"
        assert call in inspect.getsource(mod.run), (mod.__name__, call)
    src = inspect.getsource(evaluate.run)
    assert '"code_sha256": {f"gates/{p.name}": _sha_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}' in src
    assert '"settings": settings.to_json(), "gate_settings": gate_settings.to_json()' in src
    assert "settings=EvalSettings(bootstrap=B, edit_flag=a.edit_flag, seed_namespace=a.seed_namespace)" in \
        inspect.getsource(evaluate.main)
    pin = inspect.getsource(runner.pin_specs)
    assert "template_version=prompt.spec_template_version(s.accept_predict_headroom," in pin
    assert "base_template_version=config.base_template_version(s.accept_predict_headroom," in pin
    assert "science_hash=config.science_hash(s.proposer.kind)" in pin


def test_main_refuses_an_existing_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(pfr, "OUT", tmp_path)
    (tmp_path / "r").mkdir()
    monkeypatch.setattr(pfr, "git_checks", _clean_state)
    with pytest.raises(pfr.Refused, match="exists"):
        pfr.main(["--run-id", "r"])


@pytest.mark.parametrize("change, match", [
    ({"git_dirty_tracked": True, "tracked_changes": [" M harness/prompt.py"]}, "tracked changes"),
    ({"git_untracked_code": True, "untracked_code": ["gates/x.py"]}, "untracked code"),
    ({"code_commit_is_ancestor": False}, "not an ancestor"),
    ({"identical_to_code_commit": {**{p: True for p in pfr.IDENTITY_PATHS}, "gates": False}}, "byte-identical"),
])
def test_main_refuses_a_tree_that_is_not_the_code_commit(tmp_path, monkeypatch, change, match):
    monkeypatch.setattr(pfr, "OUT", tmp_path)
    monkeypatch.setattr(pfr, "git_checks", lambda: {**_clean_state(), **change})
    with pytest.raises(pfr.Refused, match=match):
        pfr.main(["--run-id", "r"])
    assert not (tmp_path / "r").exists()


@needs_commit
def test_main_writes_the_four_files_on_a_clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(pfr, "OUT", tmp_path)
    monkeypatch.setattr(pfr, "git_checks", _clean_state)
    assert pfr.main(["--run-id", "r"]) == 0
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == ["meta.json", "record.json", "settings.json",
                                                                   "summary.md"]
    meta = json.loads((tmp_path / "r" / "meta.json").read_text(encoding="utf-8"))
    assert meta["git_commit"] == "0" * 40 and meta["prereg_version"] is None and meta["exit_reason"] == "done"
    with pytest.raises(pfr.Refused, match="exists"):
        pfr.main(["--run-id", "r"])
