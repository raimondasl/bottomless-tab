"""Section 13's item 9, "on synthetic fixtures: compared with the runner": the H1/H2 runner (``analysis/h1h2.py``) and
its independent check (``analysis/h1h2_check.py``) on the same synthetic loop records, in temporary folders only.

The runner makes its h1h2.json in-process by its own dry run (``--synthetic``, a small B: B moves the intervals, never
the points), and the check is run on that dry run's raw records and that h1h2.json; its line must be true. Then one
luna loop's records are changed (one V value) and only the check is run again against the old h1h2.json: false, with
the disagreement's reason code alone in errors.txt (not a refusal). H1's slope undefined on both sides gives true;
undefined on one side only (either side) gives false. A grid of 4 instances x 3 draws runs by default (both modules'
designed counts set to it, as their own tests do); the committed configs at full size (360, 120 and 120 loops) run
under ``-m slow``, and once by default unpatched (below).

The records are the runner's own (section 15 item 4): its dry run's ``synthetic_runs`` (the committed configs' loops,
pinned and marked with ``SYNTHETIC_FINGERPRINT``, the committed-side files, the sandbox checks) and its per-loop
generator ``H.dense_loop_factory``, moved there from this file, which writes each loop in the shape
``harness/loop.py`` gives it: one record per attempt, the counting index ``rules.counting_index``'s, the loop stopping
at k = K (done) or at ``max_attempts`` (truncated), and ``dT_full`` wherever the harness writes it. Nothing of the
runner is replaced: the cases these tests need are the generator's own options, set through ``H.SYNTHETIC_OPTIONS``
(the dry run's are none): every loop of one cell truncated, one luna loop with no accepted proposal, and, per test,
σ0 per loop or H1's slope undefined. The grids then hold truncated loops on both sides at n = 200, a luna loop with no
accepted proposal and prefix-scored C3-TPE incumbents (``assert_cases_covered``).

Section 15 item 4's own test: an unpatched ``interim --synthetic`` (the committed configs, the runner's generator with
no options; only the output roots point into ``tmp_path``) at a small B writes its generated loops and its h1h2.json,
and the check, run on exactly those loops and that file, prints true (exit 0), as the 285H's dry run will.

No loop record of a real run is read, and neither module runs on one: the runner's output roots, the dry run's loop
root and the check's ``--out-dir`` root all point into each test's ``tmp_path``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from analysis import h1h2 as H
from analysis import h1h2_check as hc
from harness import records

REPO = Path(__file__).resolve().parents[1]
B_CROSS = 8  # the runner's B here: the points do not depend on it
TOL = 1e-9  # docs/h1h2-interface.md's rule
TRUE = hc.LINE.format("true")
FALSE = hc.LINE.format("false")
TRUE_TEXT = f"{hc.ERRORS_HEADER}\nverdict: true\n"
DISAGREE_TEXT = f"{hc.ERRORS_HEADER}\nverdict: false\nreasons:\n{hc.REASON_DISAGREE}\n"
SMALL_INSTANCES = ("pool-000", "pool-002", "pool-003", "pool-005")
SMALL_DRAWS = (0, 1, 2)
TRUNCATED_CELL = ("pool-002", 1)  # every loop of this (instance, draw) is truncated, besides the random ones
NO_ACCEPT_LOOP = ("pool-003", 2, 200, "llm")  # this luna loop accepts nothing: its incumbent at K is index 0
CASES = {"truncated_cell": TRUNCATED_CELL, "no_accept": NO_ACCEPT_LOOP}  # the runner's generator options for the grids


# the records: the runner's own generator, with options (section 15 item 4) --------------------------------------------
def small_configs(tmp: Path) -> dict:
    """Copies of the committed m2 configs with fewer instances and draws (everything else as committed)."""
    out = {}
    for run, name in ((H.LUNA_RUN, "m2-f1-grid.json"), (H.CONTROLS_RUN, "m2-controls.json")):
        obj = json.loads((REPO / "harness" / "configs" / name).read_text(encoding="utf-8"))
        for g in obj["groups"]:
            g["instances"], g["draws"] = list(SMALL_INSTANCES), list(SMALL_DRAWS)
        p = tmp / "configs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        out[run] = p
    return out


# the two modules, each pointed into tmp_path --------------------------------------------------------------------------
@pytest.fixture
def roots(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(H, "OUT_ROOT", tmp_path / "runner-out")
    monkeypatch.setattr(H, "SYNTHETIC_ROOT", tmp_path / "runner-syn")
    monkeypatch.setattr(H, "_git_state", lambda: {"git_commit": "c" * 40, "git_dirty_tracked": False,
                                                  "git_untracked_code": False})
    monkeypatch.setattr(hc, "out_root", lambda: tmp_path)  # --out-dir under tmp_path, never the checkout's results/
    return tmp_path


@pytest.fixture
def small(roots, monkeypatch) -> Path:
    """A grid of 4 instances x 3 draws for both modules: 36 luna loops, 12 C3-TPE and 12 C2 loops at n = 200."""
    cells = len(SMALL_INSTANCES) * len(SMALL_DRAWS)
    monkeypatch.setattr(H, "CONFIGS", small_configs(roots))
    monkeypatch.setattr(H, "DESIGN_COUNTS", {"luna": 3 * cells, "tpe": cells, "c2": cells})
    monkeypatch.setattr(hc, "N_LUNA", 3 * cells)
    monkeypatch.setattr(hc, "N_TPE", cells)
    return roots


def run_runner(monkeypatch, capsys, root: Path, run_id: str, options: dict | None) -> tuple[Path, Path]:
    """The runner's dry run in-process, its generator under ``options`` (None: unchanged, the dry run's own); (its raw
    loop root, its h1h2.json)."""
    if options is not None:
        monkeypatch.setattr(H, "SYNTHETIC_OPTIONS", options)
    code = H.main(["interim", "--synthetic", "--run-id", run_id, "--bootstrap", str(B_CROSS)])
    out = capsys.readouterr()
    assert code == 0 and out.err == "" and out.out.splitlines()[-1] == "done", out.out
    return root / "runner-syn" / run_id / "raw", root / "runner-out" / run_id / H.PRIMARY_FILE


def run_check(capsys, runner_json: Path, out_dir: Path, raw: Path) -> tuple[int, str]:
    code = hc.main(["--runner-output", str(runner_json), "--out-dir", str(out_dir), "--raw-root", str(raw)])
    out = capsys.readouterr()
    assert out.err == ""
    return code, out.out


def runner_points(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {name: doc["tests"][name]["bootstrap"]["point"] for name in hc.FIELDS}


def assert_points_agree(runner: dict, check: dict) -> None:
    for name in hc.FIELDS:
        if runner[name] is None or check[name] is None:
            assert runner[name] is None and check[name] is None, name
        else:
            assert abs(runner[name] - check[name]) <= TOL, (name, runner[name], check[name])


def errors_text(out_dir: Path) -> str:
    p = out_dir / hc.ERRORS
    return p.read_text(encoding="utf-8") if p.exists() else "<no errors.txt>"


def assert_true(capsys, runner_json: Path, out_dir: Path, raw: Path) -> None:
    code, out = run_check(capsys, runner_json, out_dir, raw)
    assert (code, out) == (hc.EXIT_TRUE, TRUE + "\n"), errors_text(out_dir)
    assert errors_text(out_dir) == TRUE_TEXT


def assert_disagrees(capsys, runner_json: Path, out_dir: Path, raw: Path) -> None:
    """The false line because the points disagree (the fixed reason code alone), not because the check refused."""
    code, out = run_check(capsys, runner_json, out_dir, raw)
    assert (code, out) == (hc.EXIT_FALSE, FALSE + "\n")
    assert errors_text(out_dir) == DISAGREE_TEXT


# changing one value of one loop's records -----------------------------------------------------------------------------
def side_loops(raw: Path, side: str, n: int) -> list[Path]:
    """The loop folders of a side ("luna" or "tpe") at n, by their spec.json (sorted)."""
    out = []
    for d in sorted((raw / H.SIDE_RUN[side] / "loops").iterdir()):
        spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
        if H.side_of(spec) == side and spec["n_val"] == n:
            out.append(d)
    return out


def luna_loops(raw: Path, n: int) -> list[Path]:
    return side_loops(raw, "luna", n)


def loop_json(d: Path) -> dict:
    return json.loads((d / "loop.json").read_text(encoding="utf-8"))


def incumbent(d: Path) -> int:
    """The loop's incumbent at K = 100 (the loops stop at k = K, or are truncated and carried forward)."""
    return loop_json(d)["final_incumbent"]


def assert_cases_covered(raw: Path) -> None:
    """The grid holds what the points must read alike: truncated loops (carried forward) on both sides at n = 200,
    a luna loop with no accepted proposal, and prefix-scored C3-TPE incumbents (their full-set T from dT_full)."""
    luna, tpe = luna_loops(raw, 200), side_loops(raw, "tpe", 200)
    assert any(loop_json(d)["truncated"] for d in luna) and any(loop_json(d)["truncated"] for d in tpe)
    assert any(incumbent(d) == 0 for d in luna)
    prefix = [json.loads(x)["T_rows"] == H.SYNTHETIC_PREFIX_ROWS for d in tpe
              for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()[incumbent(d):incumbent(d) + 1]]
    assert any(prefix)


def set_V(d: Path, a: int, change) -> None:
    """Record a's V_ll replaced by ``change(V_ll)``; every other byte of every other record kept."""
    p = d / "proposals.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[a])
    assert rec["a"] == a
    rec["V_ll"] = change(rec["V_ll"])
    lines[a] = records.dumps(rec, separators=(",", ":"))
    p.write_text("".join(x + "\n" for x in lines), encoding="utf-8")


def mean_optimism(raw: Path, n: int) -> tuple[float, int]:
    """The luna loops' mean optimism at n in metric units, and their count (to size a change; read by hand here)."""
    os_ = []
    for d in luna_loops(raw, n):
        recs = [json.loads(x) for x in (d / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
        info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
        r0, rk = recs[0], recs[info["final_incumbent"]]
        T = r0["T_ll"]
        chain, a = [], info["final_incumbent"]
        while a != 0:
            chain.append(recs[a])
            a = recs[a]["parent_attempt"]
        for r in reversed(chain):
            T -= r["dT_full"]
        os_.append((r0["V_ll"] - rk["V_ll"]) - (r0["T_ll"] - T))
    return math.fsum(os_) / len(os_), len(os_)


def with_change(d: Path, a: int, change, body) -> None:
    """Run ``body()`` with one V changed, then put the file back byte for byte."""
    p = d / "proposals.jsonl"
    before = p.read_bytes()
    set_V(d, a, change)
    try:
        body()
    finally:
        p.write_bytes(before)


# the tests ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("per_loop", [False, True], ids=["sigma0-per-cell", "sigma0-per-loop"])
def test_small_grid_the_check_agrees_with_the_runner_and_a_changed_V_disagrees(small, monkeypatch, capsys, per_loop):
    raw, runner_json = run_runner(monkeypatch, capsys, small, "dry-cross", {**CASES, "per_loop": per_loop})
    assert_cases_covered(raw)
    runner = runner_points(runner_json)
    assert all(runner[name] is not None for name in hc.FIELDS)
    assert_points_agree(runner, hc.compute_points(raw))
    assert_true(capsys, runner_json, small / "check" / "same", raw)

    # one V of one luna loop at n = 200 (its incumbent's at K): all three points move, the check alone rerun
    d200 = next(d for d in luna_loops(raw, 200) if incumbent(d) != 0)
    with_change(d200, incumbent(d200), lambda v: v + 1e-3,
                lambda: assert_disagrees(capsys, runner_json, small / "check" / "v200", raw))
    # one V at n = 20,000: only H1's slope moves (H2's two points are at n = 200)
    d20k = next(d for d in luna_loops(raw, 20000) if incumbent(d) != 0)

    def only_h1_moves():
        got = hc.compute_points(raw)
        assert got["h1_slope"] is not None and abs(got["h1_slope"] - runner["h1_slope"]) > TOL
        assert abs(got["h2_share"] - runner["h2_share"]) <= TOL
        assert abs(got["tpe_contrast"] - runner["tpe_contrast"]) <= TOL
        assert_disagrees(capsys, runner_json, small / "check" / "v20k", raw)
    with_change(d20k, incumbent(d20k), lambda v: v + 1e-3, only_h1_moves)
    # H1 undefined on the check's side only: one V at n = 20,000 raised until that n's mean optimism is below zero
    mean, count = mean_optimism(raw, 20000)
    assert mean > 0

    def h1_undefined_on_the_check_side():
        got = hc.compute_points(raw)
        assert got["h1_slope"] is None and runner["h1_slope"] is not None
        assert abs(got["h2_share"] - runner["h2_share"]) <= TOL
        assert_disagrees(capsys, runner_json, small / "check" / "undef-check", raw)
    with_change(d20k, incumbent(d20k), lambda v: v + mean * count + 0.01, h1_undefined_on_the_check_side)
    assert_true(capsys, runner_json, small / "check" / "restored", raw)  # every change put back


def test_small_grid_h1_undefined_on_both_sides_and_on_the_runner_side_only(small, monkeypatch, capsys):
    raw, runner_json = run_runner(monkeypatch, capsys, small, "dry-undef", {**CASES, "h1_negative": True})
    runner = runner_points(runner_json)
    assert runner["h1_slope"] is None and runner["h2_share"] is not None and runner["tpe_contrast"] is not None
    mean, count = mean_optimism(raw, 20000)
    assert mean < 0
    assert_points_agree(runner, hc.compute_points(raw))
    assert_true(capsys, runner_json, small / "check" / "both-undefined", raw)

    # H1 defined on the check's side only: one V at n = 20,000 lowered until that n's mean optimism is above zero
    d = next(d for d in luna_loops(raw, 20000) if incumbent(d) != 0)

    def h1_defined_on_the_check_side():
        got = hc.compute_points(raw)
        assert got["h1_slope"] is not None
        assert abs(got["h2_share"] - runner["h2_share"]) <= TOL
        assert abs(got["tpe_contrast"] - runner["tpe_contrast"]) <= TOL
        assert_disagrees(capsys, runner_json, small / "check" / "runner-undefined", raw)
    with_change(d, incumbent(d), lambda v: v + mean * count - 0.01, h1_defined_on_the_check_side)


@pytest.fixture
def out_roots(tmp_path, monkeypatch) -> Path:
    """The output roots alone pointed into tmp_path: the runner's results and generated loops, and the check's
    ``--out-dir`` root. Nothing else of either module is patched."""
    monkeypatch.setattr(H, "OUT_ROOT", tmp_path / "runner-out")
    monkeypatch.setattr(H, "SYNTHETIC_ROOT", tmp_path / "runner-syn")
    monkeypatch.setattr(hc, "out_root", lambda: tmp_path)
    return tmp_path


def test_an_unpatched_dry_run_feeds_the_check_which_prints_true(out_roots, capsys):
    """Section 15 item 4: ``interim --synthetic`` as the 285H's dry run runs it, unpatched (the committed configs at
    full size, the runner's generator with no options, ``SYNTHETIC_OPTIONS`` as committed), at a small B, writes its
    generated loops and its h1h2.json; ``analysis.h1h2_check``, run on exactly those loops and that file, prints true
    (exit 0), with errors.txt saying only that."""
    assert H.SYNTHETIC_OPTIONS == {} and (hc.N_LUNA, hc.N_TPE) == (360, 120)
    assert H.DESIGN_COUNTS == {"luna": 360, "tpe": 120, "c2": 120}
    code = H.main(["interim", "--synthetic", "--run-id", "dry-unpatched", "--bootstrap", str(B_CROSS)])
    out = capsys.readouterr()
    assert code == 0 and out.err == "" and out.out.splitlines()[-1] == "done", out.out
    raw = out_roots / "runner-syn" / "dry-unpatched" / "raw"
    runner_json = out_roots / "runner-out" / "dry-unpatched" / H.PRIMARY_FILE
    assert all(v is not None for v in runner_points(runner_json).values())
    assert_true(capsys, runner_json, out_roots / "check" / "unpatched", raw)


@pytest.mark.slow
def test_full_size_the_check_agrees_with_the_runner_and_a_changed_V_disagrees(roots, monkeypatch, capsys):
    """The committed configs as they are: 360 luna, 120 C3-TPE and 120 C2 loops, one of each other control (slow: the
    runner's dry run at full size, its mixed fits included; run with ``-m slow``)."""
    raw, runner_json = run_runner(monkeypatch, capsys, roots, "dry-cross-full", CASES)
    runner = runner_points(runner_json)
    assert all(runner[name] is not None for name in hc.FIELDS)
    assert len(luna_loops(raw, 200)) == 120
    assert_cases_covered(raw)
    assert_points_agree(runner, hc.compute_points(raw))
    assert_true(capsys, runner_json, roots / "check" / "same", raw)
    d = next(d for d in luna_loops(raw, 200) if incumbent(d) != 0)
    with_change(d, incumbent(d), lambda v: v + 1e-3,
                lambda: assert_disagrees(capsys, runner_json, roots / "check" / "v200", raw))
    assert_true(capsys, runner_json, roots / "check" / "restored", raw)
