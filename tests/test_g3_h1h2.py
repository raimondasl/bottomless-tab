"""analysis/g3_h1h2.py, G3's H1/H2 module, on generated loops only: G2's own generator (``h1h2.synthetic_runs``) on
small copies of the committed run configs (fewer instances and draws), written into tmp folders. No record of a real
run is read. The fixtures stand in for the frozen and the amended PREREG, the statement file, the git state and the
freeze record, as ``tests/test_h1h2.py`` does for G2's runner, so every check is reached.

- the module's primary points, intervals, replicate hashes and mixed blocks equal G2's ``interim --synthetic`` (and
  G2's real ``interim``) on the same loops, so checks 2 and 3 print true; with real fits at B = 20,000 too;
- a held file changed in one value, or a meta with one hash changed, prints false and ends in "stop and ask:
  g2-mismatch", the file still written; G2's folder checked before it is read;
- the version check's accept and refuse cases;
- the output file's schema and its arrays' round trip (NaN included);
- the reading without truncated loops;
- the console carries only the fixed lines; exceptions, warnings and stray text reach errors.txt only;
- a dry run's id and argument rules; one thread in a fresh process.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_h1h2 as G
from analysis import h1h2 as H
from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import mixed_model as mm
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parents[1]
B_TEST = 32
MARK = "sentinel-outcome"
INST = (f"{MARK}-000", f"{MARK}-001", f"{MARK}-002")  # every loop id carries the sentinel (console checks)
DRAWS = (0, 1)
COMMIT = "c" * 40
FILE_KEYS = {"format", "run_id", "synthetic", "prereg_sha256", "prereg_route", "statement", "commit", "input_runs",
             "read_K", "B", "loop_list_sha256", "g2", "checks", "readings"}
BOOT_KEYS = {"computed", "point", "B", "undefined_rule", "unit", "seed_parts", "replicates", "replicates_sha256",
             "summary", "fields"}
MIXED_KEYS = {"computed", "status", "point", "se", "df", "why", "fields", "diagnostics"}


# fixtures -------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Env:
    tmp: Path
    frozen: str
    amended: str
    frozen_md: Path
    amended_md: Path


def small_configs(tmp: Path, instances=INST, draws=DRAWS) -> dict:
    """Copies of the committed m2 configs with fewer instances and draws (everything else as committed)."""
    out = {}
    for run, name in ((H.LUNA_RUN, "m2-f1-grid.json"), (H.CONTROLS_RUN, "m2-controls.json")):
        obj = json.loads((REPO / "harness" / "configs" / name).read_text(encoding="utf-8"))
        for g in obj["groups"]:
            g["instances"] = list(instances)
            g["draws"] = list(draws)
        p = tmp / "configs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        out[run] = p
    return out


def git_clean(**over) -> dict:
    return {"git_commit": COMMIT, "git_dirty_tracked": False, "git_untracked_code": False, "dirty_reasons": [],
            "untracked_code": [], **over}


def _write(p: Path, text: str) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setup_env(tmp: Path, monkeypatch, instances=INST, draws=DRAWS) -> Env:
    configs = small_configs(tmp, instances, draws)
    monkeypatch.setattr(H, "CONFIGS", configs)
    n = len(instances) * len(draws)
    monkeypatch.setattr(H, "DESIGN_COUNTS", {"luna": 3 * n, "tpe": n, "c2": n})
    frozen_md, amended_md = tmp / "prereg-frozen" / "PREREG.md", tmp / "prereg-amended" / "PREREG.md"
    fsha = _write(frozen_md, "# PREREG: Bottomless\n\nFrozen text.\n")
    asha = _write(amended_md, "# PREREG: Bottomless\n\nFrozen text, amended by dated amendments.\n")
    # G2's runner: the frozen PREREG (its loops are pinned with it, h1h2._pin)
    monkeypatch.setattr(H, "PREREG_PATH", frozen_md)
    monkeypatch.setattr(H, "FROZEN_PREREG", fsha)
    monkeypatch.setattr(H, "PREREG_CHECK_GIT", False)
    # this module: the frozen file by default; the amended one where a test says so
    monkeypatch.setattr(G, "PREREG_PATH", frozen_md)
    monkeypatch.setattr(G, "FROZEN_PREREG", fsha)
    monkeypatch.setattr(G, "AMENDED_PREREG", asha)
    monkeypatch.setattr(G, "PREREG_CHECK_GIT", False)
    monkeypatch.setattr(G, "STATEMENT_CHECK_GIT", False)
    monkeypatch.setattr(G, "CHECKOUT", tmp / "checkout")  # where a statement file must lie
    record = tmp / "freeze" / "record.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"analysis": {"sha256": H.frozen_files()}}), encoding="utf-8")
    monkeypatch.setattr(H, "FREEZE_RECORD_FILE", record)
    monkeypatch.setattr(H, "_git_state", lambda: git_clean())
    monkeypatch.setattr(H, "OUT_ROOT", tmp / "g2-out")
    monkeypatch.setattr(H, "SYNTHETIC_ROOT", tmp / "g2-syn")
    monkeypatch.setattr(H, "STATES_ROOT", tmp / "g2-states")
    monkeypatch.setattr(G, "OUT_ROOT", tmp / "g3-out")
    monkeypatch.setattr(H, "PRIMARY_B", B_TEST)
    monkeypatch.setattr(G, "PRIMARY_B", B_TEST)
    monkeypatch.setattr(ls, "RAW_ROOT", tmp / "decoy-raw")  # the real roots: never read here
    monkeypatch.setattr(ls, "COMMITTED_ROOT", tmp / "decoy-committed")
    return Env(tmp, fsha, asha, frozen_md, amended_md)


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    return setup_env(tmp_path, monkeypatch)


# H1's log-link fit takes seconds; on the same rows it is computed once (as tests/test_h1h2.py does). The B = 20,000
# test uses the real function throughout.
H1_MIXED = mm.h1_mixed
_FITS: dict = {}


def _h1_mixed_once(rs, **kw):
    key = json.dumps([[r["namespace"], r["instance_id"], r["draw"], r["n_val"], r["K"], inf.arm_of(r), repr(r["O"]),
                       repr(r["sigma0"]), r.get("loop_id")] for r in rs] + [sorted(kw.items())])
    if key not in _FITS:
        _FITS[key] = H1_MIXED(rs, **kw)
    return _FITS[key]


@pytest.fixture(autouse=True)
def _one_fit_per_rows(monkeypatch):
    monkeypatch.setattr(mm, "h1_mixed", _h1_mixed_once)


# running the two programs ---------------------------------------------------------------------------------------------
def call_g2(capsys, argv) -> tuple[int, str, str]:
    code = H.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def call(capsys, argv) -> tuple[int, str, str]:
    code = G.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


@dataclasses.dataclass
class G2Run:
    folder: Path
    sha: str
    lines: list
    syn: Path | None = None


def g2_dry(e: Env, capsys, rid: str = "dry-g2", B: int = B_TEST) -> G2Run:
    """G2's own dry run: its generated loops under g2-syn/<rid>, its outputs under g2-out/<rid>."""
    code, out, err = call_g2(capsys, ["interim", "--synthetic", "--run-id", rid, "--bootstrap", str(B)])
    assert code == 0 and err == "", out
    folder = e.tmp / "g2-out" / rid
    return G2Run(folder, pf._sha_file(folder / H.PRIMARY_FILE), out.splitlines(), e.tmp / "g2-syn" / rid)


def generated(e: Env, name: str = "gen", options=None) -> Path:
    base = e.tmp / name
    H.synthetic_runs(base, options=options)
    return base


def g2_real(e: Env, capsys, base: Path) -> G2Run:
    """G2's real interim (under the stand-in frozen PREREG) on loops in ``base``, under G2's real run id."""
    argv = ["interim", "--input-run", H.LUNA_RUN, "--input-run", H.CONTROLS_RUN, "--prereg-version", e.frozen,
            "--run-id", G.G2_RUN_ID, "--commit", COMMIT, "--raw-root", str(base / "raw"),
            "--committed-root", str(base / "committed")]
    code, out, err = call_g2(capsys, argv)
    assert code == 0 and err == "", out
    folder = e.tmp / "g2-out" / G.G2_RUN_ID
    return G2Run(folder, pf._sha_file(folder / H.PRIMARY_FILE), out.splitlines())


def dry_argv(syn: Path, rid: str = "dry-g3", g2: G2Run | None = None, B: int = B_TEST, committed: bool = True,
             *extra) -> list[str]:
    a = ["run", "--run-id", rid, "--raw-root", str(syn / "raw")]
    if committed:
        a += ["--committed-root", str(syn / "committed")]
    if g2 is not None:
        a += ["--g2-dir", str(g2.folder), "--g2-h1h2-sha256", g2.sha]
    return [*a, "--bootstrap", str(B), *extra]


def real_argv(e: Env, base: Path, g2: G2Run, rid: str = "g3-run", version: str | None = None, *extra) -> list[str]:
    return ["run", "--run-id", rid, "--prereg-version", version or e.frozen, "--commit", COMMIT,
            "--g2-dir", str(g2.folder), "--g2-h1h2-sha256", g2.sha, "--raw-root", str(base / "raw"),
            "--committed-root", str(base / "committed"), *extra]


def out_dir(e: Env, rid: str) -> Path:
    return e.tmp / "g3-out" / rid  # G.OUT_ROOT as setup_env sets it (never the checkout's results/)


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fixed_patterns() -> list[re.Pattern]:
    states = [re.escape(t.format(**H.DESIGN_COUNTS)) + ": (true|false)" for t in H.STATE_LINES]
    return [re.compile(p) for p in (*states, r"loop list sha256: [0-9a-f]{64}",
                                    r"g2 replicate hashes match: (true|false)",
                                    r"g2 points and mixed fits match: (true|false)",
                                    r"h1h2_g3\.json sha256: [0-9a-f]{64}", "done",
                                    "refused: (" + "|".join(map(re.escape, G.REFUSALS)) + ")",
                                    "stop and ask: (" + "|".join(map(re.escape, G.STOPS)) + ")",
                                    re.escape(G.ERRORS_NOT_WRITTEN))]


def assert_fixed(out: str, err: str) -> None:
    """Only fixed lines on stdout, nothing on stderr, and no loop id (they carry the sentinel) on the console."""
    assert err == ""
    pats = fixed_patterns()
    for line in out.splitlines():
        assert any(p.fullmatch(line) for p in pats), line
    assert MARK not in out.lower()


def state_lines_true() -> list[str]:
    return [f"{t.format(**H.DESIGN_COUNTS)}: true" for t in H.STATE_LINES]


def rebuilt_sha(values) -> str:
    """An array rebuilt from the file's JSON list as the interface says (null -> NaN), hashed as G2 hashes."""
    arr = np.array([np.nan if v is None else v for v in values], dtype="<f8")
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


# constants ------------------------------------------------------------------------------------------------------------
def test_the_constants_are_the_approved_values():
    assert G.FROZEN_PREREG == pf.FROZEN_PREREG_SHA256 == H.FROZEN_PREREG == \
        "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
    assert G.PREREG_PATH == REPO / "PREREG.md" and G.CHECKOUT == REPO
    assert G.PREREG_CHECK_GIT is True and G.STATEMENT_CHECK_GIT is True
    assert G.AMENDED_PREREG == "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
    assert G.THREAD_ENV == H.THREAD_ENV
    from analysis import h1h2_launch

    assert G.G2_RUN_ID == h1h2_launch.INTERIM_RUN_ID == "m2-h1h2-interim"
    assert G.PRIMARY_B == 20_000 == inf.PRIMARY_BOOTSTRAP
    assert G.FORMAT == "bottomless-g3-h1h2-v1" and G.RESULT_FILE == "h1h2_g3.json"
    assert G.OUT_ROOT == REPO / "results" / "raw" / "g3-h1h2"
    # interface section 9: units and seed strings
    seeds = {t: "/".join(["20261016", *map(str, H.BOOT[t]["seed_parts"])]) for t in H.TESTS}
    assert seeds == {"h1_slope": "20261016/inference/h1-slope", "h2_share": "20261016/inference/h2-share",
                     "tpe_contrast": "20261016/inference/paired/O_SU/1.0/h2-tpe"}
    assert G.UNIT == {"h1_slope": "cell", "h2_share": "loop", "tpe_contrast": "cell"}


# checks 2 and 3 true: the recomputation is G2's -----------------------------------------------------------------------
def _compare_with_g2(body: dict, g2: G2Run, meta: dict) -> None:
    """The file's primary reading against G2's held h1h2.json and meta.json: points, intervals, fields, the mixed
    blocks, and each replicate array's sha256."""
    held, g2meta = load(g2.folder / H.PRIMARY_FILE), load(g2.folder / H.META_FILE)
    hashes = g2meta["bootstrap"]["replicates_sha256"]["primary"]
    for t in H.TESTS:
        b, gb = body["readings"]["primary"]["tests"][t]["bootstrap"], held["tests"][t]["bootstrap"]
        assert b["computed"] is gb["computed"] is True
        assert b["point"] == gb["point"]
        for k in ("point", "ci95", "ci90", "B", "undefined", "undefined_share", "undefined_rule"):
            assert b["summary"][k] == gb[k], (t, k)
        assert b["fields"] == gb["fields"]
        assert b["B"] == gb["B"] == len(b["replicates"])
        ev = H.BOOT_FIELDS[t][0]
        assert b["replicates_sha256"] == hashes[f"{t}.{ev}"]["sha256"] == rebuilt_sha(b["replicates"])
        m, gm = body["readings"]["primary"]["tests"][t]["mixed"], held["tests"][t]["mixed"]
        assert m["status"] == gm["status"] and m["fields"] == gm["fields"]
        if gm["status"] == "fitted":
            assert (m["point"], m["se"], m["df"], m["why"]) == (gm["point"], gm["se"], gm["df"], None)
            assert m["diagnostics"] == gm["diagnostics"]
        else:
            assert (m["point"], m["se"], m["df"], m["why"], m["diagnostics"]) == (None, None, None, gm["why"], None)
    assert meta["bootstrap"]["replicates_sha256"]["primary"] == hashes


def test_a_dry_run_equals_g2s_synthetic_run_and_both_checks_print_true(env, capsys):
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 0, out
    assert_fixed(out, err)
    d = out_dir(env, "dry-g3")
    sha = pf._sha_file(d / G.RESULT_FILE)
    loop_list = next(x for x in g2.lines if x.startswith("loop list sha256: "))
    assert out.splitlines() == [*state_lines_true(), loop_list, "g2 replicate hashes match: true",
                                "g2 points and mixed fits match: true", f"h1h2_g3.json sha256: {sha}", "done"]
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)
    assert body["checks"] == {"replicates_match_g2": True, "points_match_g2": True}
    assert body["g2"] == {"run_id": "dry-g2", "h1h2_sha256": g2.sha,
                          "meta_sha256": pf._sha_file(g2.folder / H.META_FILE)}
    _compare_with_g2(body, g2, meta)
    # G2's sensitivity reading is "without truncated loops" too when its check says so; then the two agree
    sens, g2meta = load(g2.folder / H.SENSITIVITY_FILE), load(g2.folder / H.META_FILE)
    assert sens["truncated_loops_equal_truncated_reads"] is True
    assert meta["bootstrap"]["replicates_sha256"]["without_truncated_loops"] == \
        g2meta["bootstrap"]["replicates_sha256"]["sensitivity"]
    for t in H.TESTS:
        assert body["readings"]["without_truncated_loops"]["tests"][t]["bootstrap"]["point"] == \
            sens["tests"][t]["bootstrap"]["point"]
    assert meta["outputs_sha256"] == {G.RESULT_FILE: sha} and meta["exit_reason"] == "done"


def test_a_dry_run_at_b_20000_with_real_fits_equals_g2s(tmp_path, monkeypatch, capsys):
    """B = 20,000 and the real H1 fit throughout (no cached fit), on two instances and one draw."""
    e = setup_env(tmp_path, monkeypatch, instances=INST[:2], draws=(0,))
    monkeypatch.setattr(mm, "h1_mixed", H1_MIXED)
    g2 = g2_dry(e, capsys, B=20_000)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2, B=20_000))
    assert code == 0, out
    assert_fixed(out, err)
    assert out.splitlines()[5:7] == ["g2 replicate hashes match: true", "g2 points and mixed fits match: true"]
    d = out_dir(e, "dry-g3")
    body = load(d / G.RESULT_FILE)
    assert body["B"] == 20_000
    _compare_with_g2(body, g2, load(d / G.META_FILE))
    for t in H.TESTS:
        assert len(body["readings"]["primary"]["tests"][t]["bootstrap"]["replicates"]) == 20_000


def test_a_real_run_equals_g2s_real_run_on_the_frozen_route(env, capsys):
    base = generated(env)
    g2 = g2_real(env, capsys, base)
    code, out, err = call(capsys, real_argv(env, base, g2))
    assert code == 0, out
    assert_fixed(out, err)
    lines = out.splitlines()
    assert lines[:4] == state_lines_true()
    assert lines[4] == next(x for x in g2.lines if x.startswith("loop list sha256: "))
    assert lines[5:7] == ["g2 replicate hashes match: true", "g2 points and mixed fits match: true"]
    assert lines[-1] == "done" and len(lines) == 9
    d = out_dir(env, "g3-run")
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)
    assert (body["synthetic"], body["prereg_sha256"], body["prereg_route"], body["statement"], body["commit"]) == \
        (False, env.frozen, "frozen", None, COMMIT)
    assert body["g2"]["run_id"] == G.G2_RUN_ID
    _compare_with_g2(body, g2, meta)
    assert (meta["prereg_route"], meta["checks_skipped"], meta["git_checked"], meta["commit"]) == \
        ("frozen", [], True, COMMIT)
    assert meta["g2"]["h1h2_sha256"] == g2.sha


def test_undefined_replicates_and_a_failed_or_fitted_h1_fit_still_match_g2(env, capsys, monkeypatch):
    """G2's option ``h1_negative``: luna's mean optimism at n = 20,000 is below zero, so H1's slope has no point and
    its replicates are undefined (null in the file, NaN when rebuilt), and the checks still print true."""
    monkeypatch.setattr(H, "SYNTHETIC_OPTIONS", {"h1_negative": True})
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 0, out
    assert_fixed(out, err)
    d = out_dir(env, "dry-g3")
    body = load(d / G.RESULT_FILE)
    b = body["readings"]["primary"]["tests"]["h1_slope"]["bootstrap"]
    assert b["point"] is None and None in b["replicates"] and b["summary"]["undefined_share"] > 0
    assert b["undefined_rule"] == "against"
    assert rebuilt_sha(b["replicates"]) == b["replicates_sha256"]
    _compare_with_g2(body, g2, load(d / G.META_FILE))


# checks 2 and 3 false -------------------------------------------------------------------------------------------------
def _rewrite_g2(g2: G2Run, change_held=None, change_meta=None) -> G2Run:
    """G2's held files changed as a test says; meta.json's outputs_sha256 follows a changed h1h2.json (so the folder
    check before reading passes and check 3 is reached)."""
    held_p, meta_p = g2.folder / H.PRIMARY_FILE, g2.folder / H.META_FILE
    if change_held is not None:
        held = load(held_p)
        change_held(held)
        held_p.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    sha = pf._sha_file(held_p)
    meta = load(meta_p)
    meta["outputs_sha256"][H.PRIMARY_FILE] = sha
    if change_meta is not None:
        change_meta(meta)
    meta_p.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return dataclasses.replace(g2, sha=sha)


def _nudge(path: list):
    def change(obj):
        x = obj
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = math.nextafter(x[path[-1]], math.inf)  # one float step: one value changed
    return change


@pytest.mark.parametrize("path", [["tests", "h2_share", "bootstrap", "point"],
                                  ["tests", "h1_slope", "bootstrap", "ci95", 0],
                                  ["tests", "tpe_contrast", "mixed", "se"],
                                  ["tests", "h1_slope", "mixed", "diagnostics", "a"]],
                         ids=["boot-point", "boot-interval", "mixed-se", "mixed-diagnostics"])
def test_a_held_file_changed_in_one_value_prints_false_and_stops(env, capsys, path):
    g2 = _rewrite_g2(g2_dry(env, capsys), change_held=_nudge(path))
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 3
    assert_fixed(out, err)
    d = out_dir(env, "dry-g3")
    lines = out.splitlines()
    assert lines[5:] == ["g2 replicate hashes match: true", "g2 points and mixed fits match: false",
                         f"h1h2_g3.json sha256: {pf._sha_file(d / G.RESULT_FILE)}", "stop and ask: g2-mismatch"]
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)  # written, held
    assert body["checks"] == {"replicates_match_g2": True, "points_match_g2": False}
    assert meta["exit_reason"] == "stop and ask: g2-mismatch"
    text = (d / G.ERRORS_FILE).read_text(encoding="utf-8")
    assert "check 3 false" in text and ".".join(map(str, path[1:2])) in text


def _set_hash(key: str, field: str = "sha256", value=None):
    def change(meta):
        prim = meta["bootstrap"]["replicates_sha256"]["primary"]
        if field is None:
            del prim[key]
        else:
            prim[key][field] = value if value is not None else "0" * 64
    return change


@pytest.mark.parametrize("change", [*[_set_hash(k) for k in G.REPLICATE_KEYS],
                                    _set_hash("h1_slope.slope", "shape", [7]), _set_hash("h2_share.ratio", None)],
                         ids=[*G.REPLICATE_KEYS, "shape", "key-missing"])
def test_a_meta_with_one_hash_changed_prints_false_and_stops(env, capsys, change):
    g2 = _rewrite_g2(g2_dry(env, capsys), change_meta=change)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 3
    assert_fixed(out, err)
    lines = out.splitlines()
    assert lines[5:7] == ["g2 replicate hashes match: false", "g2 points and mixed fits match: true"]
    assert lines[-1] == "stop and ask: g2-mismatch"
    body = load(out_dir(env, "dry-g3") / G.RESULT_FILE)
    assert body["checks"] == {"replicates_match_g2": False, "points_match_g2": True}


def test_a_meta_without_the_replicate_block_is_false_not_an_error(env, capsys):
    g2 = _rewrite_g2(g2_dry(env, capsys), change_meta=lambda m: m["bootstrap"].pop("replicates_sha256"))
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 3 and out.splitlines()[5] == "g2 replicate hashes match: false"
    assert "check 2 could not be made" in (out_dir(env, "dry-g3") / G.ERRORS_FILE).read_text(encoding="utf-8")


def test_a_dry_run_with_another_b_than_g2s_prints_false(env, capsys):
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2, B=B_TEST + 1))
    assert code == 3 and out.splitlines()[5:7] == ["g2 replicate hashes match: false",
                                                   "g2 points and mixed fits match: false"]


# G2's folder, checked before it is read -------------------------------------------------------------------------------
def _g2_folder_cases():
    def wrong_sha(e, g2):
        return dataclasses.replace(g2, sha="0" * 64)

    def meta_sha(e, g2):
        meta = load(g2.folder / H.META_FILE)
        meta["outputs_sha256"][H.PRIMARY_FILE] = "0" * 64
        (g2.folder / H.META_FILE).write_text(json.dumps(meta), encoding="utf-8")
        return g2

    def no_meta(e, g2):
        (g2.folder / H.META_FILE).unlink()
        return g2

    def no_folder(e, g2):
        return dataclasses.replace(g2, folder=e.tmp / "no-such-folder")

    def real_flag(e, g2):
        meta = load(g2.folder / H.META_FILE)
        meta["synthetic"] = False
        (g2.folder / H.META_FILE).write_text(json.dumps(meta), encoding="utf-8")
        return g2
    return [wrong_sha, meta_sha, no_meta, no_folder, real_flag]


@pytest.mark.parametrize("plant", _g2_folder_cases(), ids=["h1h2-sha", "meta-sha", "no-meta", "no-folder",
                                                           "not-a-dry-runs"])
def test_g2s_folder_is_checked_before_it_is_read(env, capsys, plant, monkeypatch):
    g2 = plant(env, g2_dry(env, capsys))
    monkeypatch.setattr(H, "item_d", lambda *a, **k: pytest.fail("item D reached"))
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert (code, out.splitlines()) == (2, ["refused: g2-folder"]) and err == ""
    assert sorted(p.name for p in out_dir(env, "dry-g3").iterdir()) == [G.ERRORS_FILE]


def test_a_real_run_refuses_a_dry_runs_g2_folder(env, capsys):
    base = generated(env)
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, real_argv(env, base, g2))
    assert (code, out.splitlines()) == (2, ["refused: g2-folder"])


# the version check ----------------------------------------------------------------------------------------------------
def _statement(e: Env, text: str = "No amendment after the freeze changes H1/H2's computation or inputs.\n"):
    p = e.tmp / "checkout" / "statements" / "h1h2-statement.md"  # inside G.CHECKOUT, as setup_env sets it
    return p, _write(p, text)


def test_the_amended_route_with_a_matching_statement_runs_and_records_it(env, capsys, monkeypatch):
    base = generated(env)
    g2 = g2_real(env, capsys, base)  # G2 under the frozen PREREG
    monkeypatch.setattr(G, "PREREG_PATH", env.amended_md)  # G3's checkout holds the amended PREREG
    st, st_sha = _statement(env)
    code, out, err = call(capsys, real_argv(env, base, g2, "g3-amended", env.amended, "--statement",
                                            "statements/h1h2-statement.md", "--statement-sha256", st_sha))
    assert code == 0, out
    assert_fixed(out, err)
    d = out_dir(env, "g3-amended")
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)
    assert (body["prereg_sha256"], body["prereg_route"]) == (env.amended, "amended-with-statement")
    assert body["statement"] == {"path": "statements/h1h2-statement.md", "sha256": st_sha}
    assert meta["statement"] == body["statement"] and meta["prereg_route"] == "amended-with-statement"
    assert body["checks"] == {"replicates_match_g2": True, "points_match_g2": True}


def _version_cases():
    def frozen_with_statement(e):
        st, sha = _statement(e)
        return [e.frozen, "--statement", str(st), "--statement-sha256", sha], None, "statement"

    def amended_without_statement(e):
        return [e.amended], e.amended_md, "statement"

    def amended_without_sha(e):
        st, _ = _statement(e)
        return [e.amended, "--statement", str(st)], e.amended_md, "statement"

    def amended_wrong_sha(e):
        st, sha = _statement(e)
        return [e.amended, "--statement", str(st), "--statement-sha256", "0" * 64], e.amended_md, "statement"

    def amended_statement_outside(e):
        p = e.tmp / "elsewhere" / "statement.md"  # outside G.CHECKOUT
        return [e.amended, "--statement", str(p), "--statement-sha256", _write(p, "x\n")], e.amended_md, "statement"

    def amended_missing_statement(e):
        return [e.amended, "--statement", "statements/none.md", "--statement-sha256", "0" * 64], e.amended_md, \
            "statement"

    def unknown_version(e):
        return ["a" * 64], None, "prereg"

    def short_version(e):
        return [e.frozen[:12]], None, "prereg"

    def frozen_but_the_file_is_amended(e):
        return [e.frozen], e.amended_md, "prereg"

    def amended_but_the_file_is_frozen(e):
        st, sha = _statement(e)
        return [e.amended, "--statement", str(st), "--statement-sha256", sha], e.frozen_md, "prereg"

    def a_draft(e):
        p = e.tmp / "prereg-draft" / "PREREG.md"
        sha = _write(p, "# PREREG: Bottomless (draft)\n\nNot frozen.\n")
        return [sha], p, "prereg"
    return [frozen_with_statement, amended_without_statement, amended_without_sha, amended_wrong_sha,
            amended_statement_outside, amended_missing_statement, unknown_version, short_version,
            frozen_but_the_file_is_amended, amended_but_the_file_is_frozen, a_draft]


@pytest.mark.parametrize("case", _version_cases(), ids=lambda f: f.__name__)
def test_the_version_check_refuses(env, capsys, monkeypatch, case):
    version_args, prereg, code_name = case(env)
    if prereg is not None:
        monkeypatch.setattr(G, "PREREG_PATH", prereg)
    if case.__name__ == "a_draft":
        monkeypatch.setattr(G, "FROZEN_PREREG", version_args[0])  # the draft named as the frozen version
    monkeypatch.setattr(H, "check_tree", lambda c: pytest.fail("the tree is checked after the version"))
    argv = ["run", "--run-id", "g3-v", "--prereg-version", *version_args, "--commit", COMMIT,
            "--g2-dir", str(env.tmp / "g2"), "--g2-h1h2-sha256", "0" * 64]
    code, out, err = call(capsys, argv)
    assert (code, out.splitlines(), err) == (2, [f"refused: {code_name}"], "")
    assert not (out_dir(env, "g3-v") / G.RESULT_FILE).exists()


def test_the_statement_must_be_committed_unchanged_at_head(env, monkeypatch):
    monkeypatch.setattr(G, "STATEMENT_CHECK_GIT", True)
    st, sha = _statement(env)  # inside the tmp folder: no git repository there
    with pytest.raises(H.Refused) as r:
        G.check_statement(str(st), sha)
    assert r.value.codes == ("statement",)
    # in this checkout: a committed file passes; a diff from HEAD (simulated) or an untracked file does not
    monkeypatch.setattr(G, "CHECKOUT", REPO)
    rel = "analysis/h1h2.py"
    got = G.check_statement(rel, pf._sha_file(REPO / rel))
    assert got == {"path": rel, "sha256": pf._sha_file(REPO / rel)}
    assert G.committed_unchanged(rel) is True and G.committed_unchanged("no/such/statement.md") is False
    real_git = G._git

    def dirty(*args):
        return subprocess.CompletedProcess(args, 1) if args[0] == "diff" else real_git(*args)
    monkeypatch.setattr(G, "_git", dirty)
    with pytest.raises(H.Refused) as r:
        G.check_statement(rel, pf._sha_file(REPO / rel))
    assert r.value.codes == ("statement",)


def test_the_prereg_check_uses_gates_prereg_with_git(env, capsys, monkeypatch):
    """With the git check on, a PREREG.md outside any repository is not committed unchanged: refused."""
    monkeypatch.setattr(G, "PREREG_CHECK_GIT", True)
    argv = ["run", "--run-id", "g3-v", "--prereg-version", env.frozen, "--commit", COMMIT,
            "--g2-dir", str(env.tmp / "g2"), "--g2-h1h2-sha256", "0" * 64]
    assert call(capsys, argv)[:2] == (2, "refused: prereg\n")


def test_a_real_run_makes_g2s_tree_and_frozen_file_checks(env, capsys, monkeypatch):
    base = generated(env)
    g2 = g2_real(env, capsys, base)
    monkeypatch.setattr(H, "_git_state", lambda: git_clean(git_dirty_tracked=True))
    assert call(capsys, real_argv(env, base, g2, "g3-a"))[:2] == (2, "refused: dirty-tree\n")
    monkeypatch.setattr(H, "_git_state", lambda: git_clean(git_commit="d" * 40))
    assert call(capsys, real_argv(env, base, g2, "g3-b"))[:2] == (2, "refused: commit\n")
    monkeypatch.setattr(H, "_git_state", lambda: git_clean())
    rec = load(H.FREEZE_RECORD_FILE)
    rec["analysis"]["sha256"]["analysis/inference.py"] = "0" * 64
    Path(H.FREEZE_RECORD_FILE).write_text(json.dumps(rec), encoding="utf-8")
    assert call(capsys, real_argv(env, base, g2, "g3-c"))[:2] == (2, "refused: frozen-files\n")


def test_a_dry_run_skips_the_version_tree_and_frozen_file_checks_and_says_so(env, capsys, monkeypatch):
    for name in ("check_version", "check_statement"):
        monkeypatch.setattr(G, name, lambda *a, **k: pytest.fail("a dry run checks no version"))
    for name in ("check_tree", "check_frozen_files"):
        monkeypatch.setattr(H, name, lambda *a, **k: pytest.fail("a dry run checks no tree or frozen file"))
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 0, out
    d = out_dir(env, "dry-g3")
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)
    assert (body["synthetic"], body["prereg_sha256"], body["prereg_route"], body["statement"]) == \
        (True, None, None, None)
    assert body["commit"] == COMMIT  # the dry run records the checkout's state (here the stand-in's)
    assert meta["checks_skipped"] == ["prereg", "statement", "commit", "tree", "frozen-files"]
    assert (meta["git_checked"], meta["freeze_record"], meta["synthetic"]) == (False, None, True)


# the output file ------------------------------------------------------------------------------------------------------
def test_the_output_files_schema_and_its_arrays_round_trip(env, capsys):
    g2 = g2_dry(env, capsys)
    code, out, err = call(capsys, dry_argv(g2.syn, g2=g2))
    assert code == 0
    d = out_dir(env, "dry-g3")
    text = (d / G.RESULT_FILE).read_text(encoding="utf-8")
    raw = (d / G.RESULT_FILE).read_bytes()
    assert b"\r" not in raw and raw.endswith(b"}\n") and b"NaN" not in raw and b"Infinity" not in raw
    body = json.loads(text)
    assert text == json.dumps(body, indent=1, sort_keys=True) + "\n"  # indent 1, sorted keys, LF
    assert set(body) == FILE_KEYS
    assert (body["format"], body["run_id"], body["input_runs"], body["read_K"], body["B"]) == \
        ("bottomless-g3-h1h2-v1", "dry-g3", ["m2-f1-grid", "m2-controls"], 100, B_TEST)
    assert re.fullmatch(r"[0-9a-f]{64}", body["loop_list_sha256"])
    assert set(body["readings"]) == {"primary", "without_truncated_loops"}
    assert set(body["readings"]["primary"]) == {"tests"}
    assert set(body["readings"]["without_truncated_loops"]) == {"tests", "left_out", "unpaired_cells_n200"}
    for reading in body["readings"].values():
        assert set(reading["tests"]) == set(H.TESTS)
        for t, blk in reading["tests"].items():
            b, m = blk["bootstrap"], blk["mixed"]
            assert set(b) == BOOT_KEYS and set(m) == MIXED_KEYS
            assert (b["B"], b["undefined_rule"], b["unit"]) == (B_TEST, "against", G.UNIT[t])
            assert b["seed_parts"] == list(H.BOOT[t]["seed_parts"])
            assert len(b["replicates"]) == B_TEST
            assert all(v is None or isinstance(v, float) for v in b["replicates"])
            assert rebuilt_sha(b["replicates"]) == b["replicates_sha256"]  # the round trip, NaN included
            assert b["point"] == b["summary"]["point"]
            assert m["status"] in ("fitted", "mixed fit failed")
            if m["status"] == "fitted":
                assert isinstance(m["point"], float) and isinstance(m["se"], float) and m["df"] == 2.0
                assert isinstance(m["diagnostics"], dict) and m["why"] is None
    h1 = body["readings"]["primary"]["tests"]["h1_slope"]["mixed"]["diagnostics"]
    assert {"a", "b", "sigma", "sd_instance", "sd_draw", "at_boundary", "held_flat"} <= set(h1)


def test_synthetic_is_true_exactly_when_the_run_id_starts_dry(env, capsys):
    """Interface 15.4 item 1: the file's ``synthetic`` is the run id's "dry-" prefix, in a dry and a real run."""
    base = generated(env)
    g2 = g2_real(env, capsys, base)
    assert call(capsys, real_argv(env, base, g2, "g3-real"))[0] == 0
    assert call(capsys, dry_argv(base, "dry-g3"))[0] == 0
    for rid, want in (("g3-real", False), ("dry-g3", True)):
        body, meta = load(out_dir(env, rid) / G.RESULT_FILE), load(out_dir(env, rid) / G.META_FILE)
        assert body["synthetic"] is want is rid.startswith("dry-") and meta["synthetic"] is want
        assert body["run_id"] == rid


@pytest.mark.parametrize("B", [7, B_TEST + 3])
def test_a_dry_runs_b_is_the_files_b_and_every_arrays_length(env, capsys, B):
    """Interface 15.4 item 2: a dry run given ``--bootstrap B`` (here not the module's default) writes that B as the
    file's ``B`` and each test's, and every replicate array, in both readings, has that length."""
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base, B=B))
    assert code == 0, out
    d = out_dir(env, "dry-g3")
    body, meta = load(d / G.RESULT_FILE), load(d / G.META_FILE)
    assert body["B"] == B and meta["bootstrap"]["B"] == B
    for reading in body["readings"].values():
        for t, blk in reading["tests"].items():
            b = blk["bootstrap"]
            assert (b["B"], len(b["replicates"]), b["summary"]["B"]) == (B, B, B), t
    for reading in ("primary", "without_truncated_loops"):
        for k, h in meta["bootstrap"]["replicates_sha256"][reading].items():
            assert h["shape"][0] == B, k


def test_arrays_of_another_length_than_b_stop_before_the_file_is_written(env, capsys, monkeypatch):
    real = H.six_calls
    monkeypatch.setattr(H, "six_calls", lambda luna, tpe, B, **kw: real(luna, tpe, B + 1, **kw))
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-1] == "stop and ask: round-trip"
    assert_fixed(out, err)
    assert not (out_dir(env, "dry-g3") / G.RESULT_FILE).exists()


def test_an_array_whose_json_does_not_rebuild_stops(env, capsys, monkeypatch):
    """A replicate that JSON cannot hold (an infinity becomes null, so it rebuilds as NaN) stops before the file is
    written."""
    real = H.six_calls

    def with_inf(luna, tpe, B, **kw):
        out = real(luna, tpe, B, **kw)
        if not kw.get("guard"):
            out["h2_share"]["bootstrap"]["contrast"].reps[0] = np.inf
        return out
    monkeypatch.setattr(H, "six_calls", with_inf)
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-1] == "stop and ask: round-trip"
    assert not (out_dir(env, "dry-g3") / G.RESULT_FILE).exists()


def test_the_runner_can_build_its_evidence_from_the_file(env, capsys):
    """The fields the runner reads give back G2's evidence: ``inference.Boot(point, replicates, "against")`` has the
    file's intervals, and ``Wald(point, se, df)`` the mixed block's."""
    g2 = g2_dry(env, capsys)
    assert call(capsys, dry_argv(g2.syn, g2=g2))[0] == 0
    body = load(out_dir(env, "dry-g3") / G.RESULT_FILE)
    held = load(g2.folder / H.PRIMARY_FILE)
    for t in H.TESTS:
        b = body["readings"]["primary"]["tests"][t]["bootstrap"]
        ev = inf.Boot(b["point"], G.replicates_array(b["replicates"]), undefined=b["undefined_rule"])
        assert inf._pair(ev.interval(0.95)) == held["tests"][t]["bootstrap"]["ci95"]
        m = body["readings"]["primary"]["tests"][t]["mixed"]
        if m["status"] == "fitted":
            w = inf.Wald(m["point"], m["se"], m["df"])
            assert inf._pair(w.interval(0.90)) == held["tests"][t]["mixed"]["ci90"]


# the reading without truncated loops ----------------------------------------------------------------------------------
def _flag_truncated(base: Path, pick) -> list[str]:
    """loop.json's ``truncated`` set true on the loops ``pick(spec)`` names (their reads unchanged); returns their
    ids."""
    out = []
    for run in H.INPUT_RUNS:
        for d in sorted((base / "raw" / run / "loops").iterdir()):
            spec = load(d / "spec.json")
            if pick(spec):
                info = load(d / "loop.json")
                info["truncated"] = True
                (d / "loop.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
                out.append(d.name)
    return out


def _truncated_ids(base: Path) -> dict[str, dict]:
    """The selected loops loop.json marks truncated, per side, read from the files directly: {loop id: (instance,
    draw, n)}."""
    out: dict = {"luna": {}, "tpe": {}}
    for run in H.INPUT_RUNS:
        for d in sorted((base / "raw" / run / "loops").iterdir()):
            spec = load(d / "spec.json")
            side = H.side_of(spec)
            if side in out and load(d / "loop.json").get("truncated"):
                out[side][d.name] = (spec["instance_id"], spec["draw"], spec["n_val"])
    return out


def _primary_rows(base: Path) -> dict[str, list[dict]]:
    """The primary rows by G2's chain (as G2's run builds them)."""
    dz = H.design()
    _, states = H.loop_states(base / "raw", dz)
    runs = [ls.load_run(r, base / "raw", base / "committed") for r in H.INPUT_RUNS]
    kept, _ = H.select(runs, dz)
    lines = H.lines_of(kept)
    H.check_lines(lines, states)
    return H.primary_rows(lines)


def test_without_truncated_loops_leaves_out_the_truncated_loops_on_both_sides(env, capsys):
    base = generated(env, options={"truncated_cell": (INST[0], 1)})  # every loop of that cell truncates
    # a cell neither of whose n = 200 loops is truncated already (the generator truncates about 3% at random): its
    # luna loop flagged truncated in loop.json only leaves its TPE partner unpaired
    before = _truncated_ids(base)
    taken = {c[:2] for side in before.values() for c in side.values() if c[2] == 200}
    inst, draw = next((i, d) for i in INST for d in DRAWS if (i, d) not in taken)
    luna_flag = f"main-{inst}-d{draw}-n200-F1-D1-K100-luna-flex"
    _flag_truncated(base, lambda s: H.side_of(s) == "luna" and config_loop_id(s) == luna_flag)
    code, out, err = call(capsys, dry_argv(base, committed=False))
    assert code == 0, out
    assert_fixed(out, err)
    body = load(out_dir(env, "dry-g3") / G.RESULT_FILE)
    wtl = body["readings"]["without_truncated_loops"]
    want = _truncated_ids(base)
    assert luna_flag in want["luna"] and len(want["luna"]) >= 4 and len(want["tpe"]) >= 1
    for side in ("luna", "tpe"):
        assert {x["loop_id"] for x in wtl["left_out"][side]} == set(want[side])
        assert all(x["run_id"] == H.SIDE_RUN[side] for x in wtl["left_out"][side])
    # unpaired n = 200 cells: a side's truncated loop whose partner is kept
    l200 = {c[:2] for c in want["luna"].values() if c[2] == 200}
    t200 = {c[:2] for c in want["tpe"].values()}
    assert wtl["unpaired_cells_n200"] == {"luna_only": len(t200 - l200), "tpe_only": len(l200 - t200)}
    assert wtl["unpaired_cells_n200"]["tpe_only"] >= 1
    # the reading's values: the frozen calls on the primary rows less the truncated loops (written out here)
    rows = _primary_rows(base)
    lo = {s: [r for r in rows[s] if r["loop_id"] not in want[s]] for s in ("luna", "tpe")}
    l200r = [r for r in lo["luna"] if r["n_val"] == 200]
    direct = {"h1_slope": inf.h1_slope(lo["luna"], B=B_TEST)["slope"],
              "h2_share": inf.h2_share(l200r, B=B_TEST)["contrast"],
              "tpe_contrast": inf.tpe_contrast(l200r, lo["tpe"], B=B_TEST)["contrast"]}
    for t, ev in direct.items():
        b = wtl["tests"][t]["bootstrap"]
        assert b["point"] == ev.point and b["replicates_sha256"] == rebuilt_sha(
            [None if v != v else float(v) for v in ev.reps.tolist()])
    assert wtl["tests"]["h2_share"]["mixed"]["point"] == mm.h2_share(l200r)["contrast"].point
    # and the primary reading keeps them all
    assert body["readings"]["primary"]["tests"]["h2_share"]["bootstrap"]["fields"]["n_loops"] == \
        len([r for r in rows["luna"] if r["n_val"] == 200])
    meta = load(out_dir(env, "dry-g3") / G.META_FILE)
    assert meta["sides"]["luna"]["left_out"]["without_truncated_loops"] == wtl["left_out"]["luna"]
    assert meta["committed_root"].endswith("gen/committed")  # beside --raw-root when not given


def config_loop_id(spec: dict) -> str:
    from harness import config

    return config.LoopSpec.from_json(spec).loop_id


def test_a_frozen_refusal_without_truncated_loops_is_recorded_not_a_stop(env, capsys):
    """Every C3-TPE loop flagged truncated: the TPE mixed fit has no shared cell and refuses (recorded, its text in
    errors.txt); the bootstrap's contrast has no point and every replicate is null; nothing stops."""
    base = generated(env)
    _flag_truncated(base, lambda s: H.side_of(s) == "tpe")
    code, out, err = call(capsys, dry_argv(base))
    assert code == 0 and out.splitlines()[-1] == "done"
    d = out_dir(env, "dry-g3")
    wtl = load(d / G.RESULT_FILE)["readings"]["without_truncated_loops"]
    assert wtl["tests"]["tpe_contrast"]["mixed"] == {"computed": False, "refused": "ValueError"}
    b = wtl["tests"]["tpe_contrast"]["bootstrap"]
    assert b["computed"] is True and b["point"] is None and set(b["replicates"]) == {None}
    assert rebuilt_sha(b["replicates"]) == b["replicates_sha256"]
    assert wtl["unpaired_cells_n200"]["tpe_only"] == 0 and wtl["unpaired_cells_n200"]["luna_only"] > 0
    assert "the frozen function refused its input" in (d / G.ERRORS_FILE).read_text(encoding="utf-8")


def test_a_frozen_refusal_in_the_primary_reading_stops(env, capsys, monkeypatch):
    def refuse(rs, **kw):
        raise ValueError(f"{MARK}: refused")
    monkeypatch.setattr(mm, "h2_share", refuse)
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-1] == "stop and ask: frozen-refused"
    assert_fixed(out, err)
    assert not (out_dir(env, "dry-g3") / G.RESULT_FILE).exists()


# G2's stops on the loops (item D, item 3) -----------------------------------------------------------------------------
def test_item_d_and_g2s_stops_are_g2s(env, capsys):
    base = generated(env)
    d = base / "raw" / H.LUNA_RUN / "loops" / H.design().loops["luna"][0]  # a designed luna loop
    info = load(d / "loop.json")
    info["done"] = False
    (d / "loop.json").write_text(json.dumps(info), encoding="utf-8")
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[0].endswith(": false") and out.splitlines()[-1] == \
        "stop and ask: loop-states"
    assert_fixed(out, err)


def test_a_dry_run_stops_on_a_loop_g2_did_not_generate(env, capsys):
    base = generated(env)
    p = next((base / "raw" / H.LUNA_RUN / "loops").iterdir()) / "spec.json"
    spec = load(p)
    spec["key_fingerprint"] = "a-real-key"
    p.write_text(json.dumps(spec), encoding="utf-8")
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-1] == "stop and ask: synthetic-guard"


# the console and errors.txt -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("where,code,line", [("design", 2, "refused: error"), ("six_calls", 3, "stop and ask: error")])
def test_an_exception_goes_to_errors_txt_only(env, capsys, monkeypatch, where, code, line):
    def boom(*a, **k):
        raise RuntimeError(f"{MARK} 987654.321")
    monkeypatch.setattr(H, where, boom)
    base = generated(env)
    rc, out, err = call(capsys, dry_argv(base))
    assert rc == code and out.splitlines()[-1] == line
    assert_fixed(out, err)
    assert "987654" not in out
    assert f"{MARK} 987654.321" in (out_dir(env, "dry-g3") / G.ERRORS_FILE).read_text(encoding="utf-8")


def test_warnings_and_stray_output_go_to_errors_txt(env, capsys, monkeypatch):
    real = H.lines_of

    def noisy(kept):
        print(f"{MARK} on stdout")
        print(f"{MARK} on stderr", file=sys.stderr)
        warnings.warn(f"{MARK} warning")
        return real(kept)
    monkeypatch.setattr(H, "lines_of", noisy)
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 0
    assert_fixed(out, err)
    text = (out_dir(env, "dry-g3") / G.ERRORS_FILE).read_text(encoding="utf-8")
    assert f"{MARK} on stdout" in text and f"{MARK} on stderr" in text and f"{MARK} warning" in text


def test_a_failed_errors_write_prints_a_fixed_line(env, capsys, monkeypatch):
    monkeypatch.setattr(G, "ERRORS_FILE", "no-such-folder/errors.txt")
    monkeypatch.setattr(H, "six_calls", lambda *a, **k: (_ for _ in ()).throw(RuntimeError(MARK)))
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-2:] == ["stop and ask: error", G.ERRORS_NOT_WRITTEN]
    assert_fixed(out, err)


def test_a_failure_in_mains_own_clean_up_ends_in_a_fixed_line(env, capsys, monkeypatch):
    base = generated(env)

    def boom(*a, **k):
        raise RuntimeError(MARK)
    monkeypatch.setattr(G, "_collect_text", boom)
    code, out, err = call(capsys, dry_argv(base))
    assert code == 3 and out.splitlines()[-2:] == ["done", "stop and ask: error"]
    assert_fixed(out, err)


# arguments and the dry run's id rule ----------------------------------------------------------------------------------
def _argv_cases(e: Env):
    syn = str(e.tmp / "x")
    g2 = ["--g2-dir", syn, "--g2-h1h2-sha256", "0" * 64]
    real = ["--prereg-version", e.frozen, "--commit", COMMIT, *g2]
    return [
        (["run", "--run-id", "dry-x\n", "--raw-root", syn], "run-id"),
        (["run", "--run-id", "x\n", *real], "run-id"),
        (["run", "--run-id", "-x", *real], "arguments"),
        (["run", "--run-id", "", *real], "run-id"),
        (["run", "--run-id", "a/b", *real], "run-id"),
        (["run", "--run-id", "dry-x"], "dry-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--prereg-version", e.frozen], "dry-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--commit", ""], "dry-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--statement", "s"], "dry-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--statement-sha256", "0" * 64], "dry-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--bootstrap", "0"], "bootstrap"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--g2-dir", syn], "g2-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--g2-h1h2-sha256", "0" * 64], "g2-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", syn, "--g2-dir", syn, "--g2-h1h2-sha256", "0" * 63],
         "g2-arguments"),
        (["run", "--run-id", "dry-x", "--raw-root", ""], "arguments"),
        (["run", "--run-id", "x", "--prereg-version", e.frozen, "--commit", COMMIT], "g2-arguments"),
        (["run", "--run-id", "x", *real, "--bootstrap", "7"], "bootstrap"),
        (["run", "--run-id", "x", "--prereg-version", e.frozen + "\n", "--commit", COMMIT, *g2], "prereg"),
        (["run", "--run-id", "x", "--prereg-version", "b" * 64, "--commit", COMMIT, *g2], "prereg"),
        (["run", "--run-id", "x", "--commit", COMMIT, *g2], "prereg"),
        (["run", "--run-id", "x", "--prereg-version", e.frozen, "--commit", "c" * 39, *g2], "commit"),
        (["run", "--run-id", "x", "--prereg-version", e.frozen, *g2], "commit"),
        (["run", "--run-id", "x", *real, "--raw-root", ""], "arguments"),
        (["run", "--run-id", "x", *real, "--bogus"], "arguments"),
        (["run", "--help"], "arguments"),
        (["--help"], "arguments"),
        ([], "arguments"),
        (["interim", "--synthetic", "--run-id", "dry-x"], "arguments"),
    ]


def test_the_argument_and_dry_run_id_rules(env, capsys):
    for argv, code_name in _argv_cases(env):
        code, out, err = call(capsys, argv)
        assert (code, out.splitlines(), err) == (2, [f"refused: {code_name}"], ""), argv
    assert not (env.tmp / "g3-out").exists()  # refused before any folder is made


def test_a_dry_id_is_always_a_dry_run_and_a_real_id_never_one(env, capsys):
    """The id decides: a "dry-" id with the real run's arguments is refused as a dry run's; a real id with only the
    dry run's is refused as a real run's."""
    base = generated(env)
    code, out, _ = call(capsys, ["run", "--run-id", "dry-x", "--prereg-version", env.frozen, "--commit", COMMIT,
                                 "--raw-root", str(base / "raw")])
    assert (code, out) == (2, "refused: dry-arguments\n")
    code, out, _ = call(capsys, ["run", "--run-id", "real-x", "--raw-root", str(base / "raw")])
    assert (code, out) == (2, "refused: g2-arguments\n")


def test_an_existing_output_folder_is_never_touched(env, capsys):
    d = out_dir(env, "dry-g3")
    d.mkdir(parents=True)
    (d / "keep.txt").write_text("x", encoding="utf-8")
    code, out, err = call(capsys, dry_argv(env.tmp / "gen"))
    assert (code, out) == (2, "refused: output-exists\n")
    assert sorted(p.name for p in d.iterdir()) == ["keep.txt"]


def test_a_dry_run_reads_only_its_given_roots(env, capsys, monkeypatch):
    """Without --committed-root a dry run reads the committed folder beside --raw-root, never the real roots."""
    seen = []
    real = ls.load_run

    def spy(run_id, raw_root, committed_root):
        seen.append((Path(raw_root), Path(committed_root)))
        return real(run_id, raw_root, committed_root)
    monkeypatch.setattr(ls, "load_run", spy)
    base = generated(env)
    code, out, err = call(capsys, dry_argv(base, committed=False))
    assert code == 0, out
    assert seen and all(r == base / "raw" and c == base / "committed" for r, c in seen)
    assert not (env.tmp / "decoy-raw").exists() and not (env.tmp / "decoy-committed").exists()


# fresh processes ------------------------------------------------------------------------------------------------------
def _module(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "analysis.g3_h1h2", *args], cwd=REPO, capture_output=True,
                          text=True, timeout=300, env={**os.environ, "BLL_MACHINE": "n100"})


def test_the_command_line_as_a_process_keeps_stderr_empty():
    """``python -m analysis.g3_h1h2`` in a fresh process: each refusal prints one fixed line and nothing on stderr
    (each refused before any folder is made)."""
    for args, line in ((("run", "--bogus"), "refused: arguments"), (("nothing",), "refused: arguments"),
                       ((), "refused: arguments"), (("run", "--help"), "refused: arguments"),
                       (("run", "--run-id", "dry-x"), "refused: dry-arguments"),
                       (("run", "--run-id", "dry-x", "--raw-root", "r", "--commit", ""), "refused: dry-arguments"),
                       (("run", "--run-id", "x"), "refused: g2-arguments"),
                       (("run", "--run-id", "dry-x", "--raw-root", "r", "--bootstrap", "0"), "refused: bootstrap")):
        p = _module(*args)
        assert (p.returncode, p.stdout, p.stderr) == (2, line + "\n", ""), args


THREADS = r"""
import json, sys
from pathlib import Path
import analysis.h1h2 as H
import analysis.g3_h1h2 as G
args = json.loads(sys.argv[1])
H.CONFIGS = {k: Path(v) for k, v in args["configs"].items()}
H.DESIGN_COUNTS = args["counts"]
H.OUT_ROOT, H.SYNTHETIC_ROOT, G.OUT_ROOT = Path(args["g2"]), Path(args["syn"]), Path(args["g3"])
c1 = H.main(["interim", "--synthetic", "--run-id", "dry-g2", "--bootstrap", "8"])
syn = Path(args["syn"]) / "dry-g2"
c2 = G.main(["run", "--run-id", "dry-threads", "--raw-root", str(syn / "raw"), "--bootstrap", "8"])
print(json.dumps({"codes": [c1, c2]}))
"""


def test_one_thread_takes_effect_in_a_fresh_process(tmp_path):
    configs = small_configs(tmp_path, instances=INST[:2], draws=(0,))
    args = {"configs": {k: str(v) for k, v in configs.items()}, "counts": {"luna": 6, "tpe": 2, "c2": 2},
            "g2": str(tmp_path / "g2"), "syn": str(tmp_path / "syn"), "g3": str(tmp_path / "g3")}
    env = {k: v for k, v in os.environ.items() if k not in H.THREAD_ENV}
    p = subprocess.run([sys.executable, "-c", THREADS, json.dumps(args)], cwd=REPO, capture_output=True, text=True,
                       timeout=600, env={**env, "BLL_MACHINE": "n100"})
    assert p.returncode == 0 and p.stderr == "", p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == {"codes": [0, 0]}
    meta = load(tmp_path / "g3" / "dry-threads" / G.META_FILE)
    pools = meta["threads"]["threadpoolctl"]
    assert pools and all(x["num_threads"] == 1 for x in pools)


# the module's limits --------------------------------------------------------------------------------------------------
def test_the_module_executes_no_text_and_leaves_g2s_files_alone():
    import ast

    tree = ast.parse((REPO / "analysis" / "g3_h1h2.py").read_text(encoding="utf-8"))
    banned = {"exec", "eval", "compile", "__import__", "exec_module", "run_path", "run_module", "import_module",
              "load_module", "spec_from_file_location"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            assert not (name in banned and not (isinstance(f, ast.Attribute) and name == "compile"
                                                and getattr(f.value, "id", None) == "re")), node.lineno
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            assert not any(m and m.split(".")[0] in ("runpy", "importlib") for m in mods)
    # the frozen files are still those PREREG.md line 1155 names
    assert H.frozen_files() == H.PREREG_FROZEN_SHA256
