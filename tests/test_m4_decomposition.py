"""analysis/m4_decomposition.py (M4's R37 and R38): the interval post-processor on the frozen loop_replay's outputs.
Synthetic runs only (``tests/synthetic_logs.py``: TILT agent loops, SEEDSWAP C2, EDIT C5 and a C5 sensitivity mix,
an F3 agent with no C5), replayed by ``loop_replay`` itself. Checked: the points equal ``loop_replay.aggregate``'s and
``contrasts``' means; the replicates reproduce from the recorded seed strings (an independent two-stage draw); H5's
two statements and the undefined ratio replicates; the TILT proposer's adaptive share above the seed swap's; unmatched
cells counted; gated arms, mismatched and duplicate replays refused; fixed CLI lines and relative paths only."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import zlib
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_screen as G3S
from analysis import inference as inf
from analysis import loop_replay as LR
from analysis import m4_decomposition as M4
from bottomless.seeds import REPO_ROOT
from synthetic_logs import EDIT, SEEDSWAP, TILT, make_spec, simulate, write_run
from home_check import names_home

C2 = {"label": "c2", "kind": "c2"}
C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}
C5L = {"label": "c5-local", "kind": "c5", "params": {"mix": "local"}}
F3 = {"arms": ["F3"], "full_scoring": {"F1": "all", "default": "near_delta"}}
CELLS = [(f"inst-{i}", d, n) for i in range(2) for d in range(2) for n in (200, 2000)]
TRUNCATED = ("inst-1", 1, 2000)  # the agent loop that runs out of attempts
NO_C5 = ("inst-0", 1, 2000)  # an agent cell without its C5 loop
B = 400
AGENT, C2_ARM = "F1/m1-test/K30/fake", "F1/m1-test/K30/c2"


def _spec(prop, inst, d, n, **kw):
    return make_spec(prop, instances=[inst], draws=[d], n_val=[n], K=30, max_attempts=34, shadow_R=2, **kw)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m4")
    rng = np.random.default_rng(20261129)
    agent, ctrl, mixes, f3 = [], [], [], []
    for cell in CELLS:
        s = _spec(None, *cell)
        agent.append((s, *simulate(replace(TILT, p_fail=0.3) if cell == TRUNCATED else TILT, s, rng)))
        s = _spec(C2, *cell)
        ctrl.append((s, *simulate(SEEDSWAP, s, rng)))
        if cell != NO_C5:
            s = _spec(C5, *cell)
            ctrl.append((s, *simulate(EDIT, s, rng)))
        if cell[1:] == (0, 200):  # the sensitivity mix: n = 200, draw 0 only
            s = _spec(C5L, *cell)
            mixes.append((s, *simulate(replace(EDIT, rho=0.3), s, rng)))
    s = _spec(C5, "inst-2", 0, 200)  # a C5 cell without an agent loop
    ctrl.append((s, *simulate(EDIT, s, rng)))
    s = _spec(None, "inst-0", 0, 200, **F3)  # an agent arm with no C5 in its setting
    f3.append((s, *simulate(EDIT, s, rng)))
    write_run(tmp, "agent", agent)
    write_run(tmp, "ctrl", ctrl, sessions_science=[{"science_hash": {"c2": "x", "c5": "y"}}])
    write_run(tmp, "mixes", mixes, sessions_science=[{"science_hash": {"c5": "y"}}])
    write_run(tmp, "f3", f3)
    common = ["--raw-root", str(tmp / "raw"), "--committed-root", str(tmp / "committed")]
    d1, d2 = tmp / "replay" / "f1", tmp / "replay" / "f3"
    assert LR.main(["--run-id", "agent", "--run-id", "ctrl", "--run-id", "mixes", *common, "--out", str(d1)]) == 0
    assert LR.main(["--run-id", "f3", *common, "--out", str(d2)]) == 0
    r1 = json.loads((d1 / "replay.json").read_text(encoding="utf-8"))
    r2 = json.loads((d2 / "replay.json").read_text(encoding="utf-8"))
    trunc = [lp for lp in r1["loops"] if lp["truncated"]]
    assert len(trunc) == 1 and (trunc[0]["instance_id"], trunc[0]["draw"], trunc[0]["n_val"]) == TRUNCATED
    replays = M4.read_replays([d1, d2], "valid")
    return {"tmp": tmp, "f1": d1, "f3": d2, "r1": r1, "r2": r2, "replays": replays,
            "boot": M4.boot_report(replays, "valid", B), "tail": M4.tailoring_report(replays, "valid", B)}


def _order(lp) -> tuple:
    return str(lp.get("namespace")), str(lp["instance_id"]), int(lp["draw"]), int(lp["n_val"]), str(lp["run_id"]), \
        str(lp["loop_id"])


def _ref_reps(values: list[float], unit_keys: list, unit_inst: dict, B_: int, parts: tuple) -> np.ndarray:
    """An independent plain loop of the documented draw: SeedSequence([20261016, crc32 of each part as text]); per
    replicate the instances (first-seen order of the units) with replacement, then the units of each drawn instance
    with replacement; each value takes its unit's multiplicity."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(str(p).encode()) for p in parts)]))
    units = list(OrderedDict.fromkeys(unit_keys))
    groups: OrderedDict = OrderedDict()
    for j, k in enumerate(units):
        groups.setdefault(unit_inst[k], []).append(j)
    gl = [np.asarray(g) for g in groups.values()]
    col = np.array([units.index(k) for k in unit_keys])
    v = np.asarray(values, np.float64)
    reps = []
    for _ in range(B_):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in picks])
        w = np.bincount(idx, minlength=len(units))[col]
        reps.append(float((w * v).sum() / w.sum()))
    return np.array(reps)


def _row(rows, **kw) -> dict:
    (r,) = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return r


def _loops(fx) -> list[dict]:
    return [lp for r in fx["replays"] for lp in r["loops"]]


# R37: the points ------------------------------------------------------------------------------------------------------
def test_the_points_are_the_replays_aggregate_means(fx):
    """Per arm label, n and read K, every quantity's point and count are loop_replay.aggregate's mean_se (one arm label
    is one (experiment, setting, variant) group here); every group at K in {10, 30, 100, 300} has its row."""
    label = {(lp["experiment"], lp["setting_id"], lp["variant_id"]): M4.arm_label(lp) for lp in _loops(fx)}
    assert len(set(label.values())) == len(label)
    groups = {(label[(g["experiment"], g["setting_id"], g["variant_id"])], g["n_val"], g["K"], g["subset"]): g
              for r in (fx["r1"], fx["r2"]) for g in r["groups"] if g["candidates"] == "valid"}
    rows = [r for r in fx["boot"]["rows"] if r["n_val"] != "all"]
    assert {(r["arm"], r["n_val"], r["K"], r["subset"]) for r in rows} == {k for k in groups if k[2] in M4.READ_KS}
    assert not any(r["settings_pooled"] for r in fx["boot"]["rows"])
    for r in rows:
        g = groups[(r["arm"], r["n_val"], r["K"], r["subset"])]
        assert r["loops"] == g["loops"] and r["unit"] == "loop"
        for q in M4.QUANTITIES:
            want = g[q[:-3]]
            assert r[q]["n"] == want["n"]
            assert r[q]["point"] == pytest.approx(want["mean"], abs=1e-12), (r["arm"], r["n_val"], r["K"], q)
    # the subsets differ where they should: the truncated agent loop at n = 2,000
    n2k = {s: _row(rows, arm=AGENT, n_val=2000, K=30, subset=s)["loops"] for s in ("all", "no_truncated_loops",
                                                                                   "no_truncated_reads")}
    assert n2k == {"all": 4, "no_truncated_loops": 3, "no_truncated_reads": 3}


def test_an_arm_label_pooling_two_settings_is_flagged(fx, tmp_path, capsys):
    """One agent loop moved to another setting under the same arm label: the rows holding it are flagged
    ``settings_pooled`` and summary.md names the label; the rows without it are not flagged."""
    moved = ("inst-0", 0, 200)

    def move(loops):
        for lp in loops:
            if lp["proposer_label"] == "fake" and (lp["instance_id"], lp["draw"], lp["n_val"]) == moved:
                lp["setting_id"] = "other-setting"

    d = _edited_copy(fx["f1"], tmp_path / "pooled", move)
    out = tmp_path / "out"
    assert M4.main(["boot", "--run-id", "m4-pool-test", "--replay", str(d), "--B", "50", "--out", str(out)]) == 0
    capsys.readouterr()
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    flagged = {(r["arm"], r["n_val"]) for r in s["rows"] if r["settings_pooled"]}
    assert flagged == {(AGENT, 200), (AGENT, "all")}
    r = _row(s["rows"], arm=AGENT, n_val=200, K=10, subset="all")
    assert len(r["setting_ids"]) == 2 and "other-setting" in r["setting_ids"]
    assert all(x["settings_pooled"] == ((x["arm"], x["n_val"]) in flagged) for x in s["h5"]["adaptive_share_by_K"])
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert f"**Pooled under one arm label:** {AGENT}." in md


def test_the_pooled_rows_are_the_mean_over_every_n_with_cells_as_units(fx):
    for arm in (AGENT, C2_ARM):
        r = _row(fx["boot"]["rows"], arm=arm, n_val="all", K=10, subset="all")
        es = [LR._reads(lp, "valid", "all")[10] for lp in _loops(fx) if M4.arm_label(lp) == arm]
        assert r["loops"] == len(es) == 8 and r["cells"] == 4 and r["instances"] == 2 and r["unit"] == "cell"
        for q in M4.QUANTITIES:
            assert r[q]["point"] == pytest.approx(np.mean([e[q] for e in es]), abs=1e-12)
            assert r[q]["units"] == 4


def test_the_replicates_reproduce_from_the_seed_string(fx):
    """Per n (units: loops) and pooled over n (units: (namespace, instance, draw) cells), the SE and the interval
    come back from an independent draw seeded by the recorded seed string's parts."""
    loops = sorted((lp for lp in _loops(fx) if M4.arm_label(lp) == AGENT), key=_order)
    for n, q, K in ((200, "A_K_SU", 30), (2000, "S_K_SU", 10), ("all", "A_K_SU", 30), ("all", "O_K_common_SU", 10)):
        parts = ("m4-decomp", AGENT, f"n{n}", f"K{K}", q)
        assert M4.seed_string(parts) in fx["boot"]["seed_strings"]
        lps = [lp for lp in loops if n == "all" or lp["n_val"] == n]
        v = [LR._reads(lp, "valid", "all")[K][q] for lp in lps]
        keys = [(lp["instance_id"], lp["draw"]) if n == "all" else lp["loop_id"] for lp in lps]
        inst = {k: lp["instance_id"] for k, lp in zip(keys, lps)}
        reps = _ref_reps(v, keys, inst, B, parts)
        got = _row(fx["boot"]["rows"], arm=AGENT, n_val=n, K=K, subset="all")[q]
        assert got["se"] == pytest.approx(float(np.std(reps, ddof=1)), rel=1e-10)
        assert got["ci95"] == pytest.approx(np.quantile(reps, [0.025, 0.975]).tolist(), rel=1e-10)
        assert got["undefined"] == 0 and got["units"] == len(set(keys))


def test_h5s_statements(fx):
    """(i) S_K − A_K at K = 10 and 30 is the difference of the two means on the same loops, with its own draw; (ii)
    the adaptive share is the ratio of the two sums, defined where O_K_common's sum is positive."""
    h5 = fx["boot"]["h5"]
    for K in (10, 30):
        for r in h5[f"S_minus_A_K{K}"]:
            m = _row(fx["boot"]["rows"], arm=r["arm"], n_val=r["n_val"], K=K, subset=r["subset"])
            assert r["S_minus_A_SU"]["point"] == pytest.approx(m["S_K_SU"]["point"] - m["A_K_SU"]["point"],
                                                               abs=1e-12)
            assert M4.seed_string(("m4-decomp", r["arm"], f"n{r['n_val']}", f"K{K}", "S_minus_A")) in \
                fx["boot"]["seed_strings"]
    assert {r["K"] for r in h5["S_minus_A_K10"]} == {10} and {r["K"] for r in h5["S_minus_A_K30"]} == {30}
    for r in h5["adaptive_share_by_K"]:
        m = _row(fx["boot"]["rows"], arm=r["arm"], n_val=r["n_val"], K=r["K"], subset=r["subset"])
        a, o = m["A_K_SU"]["point"], m["O_K_common_SU"]["point"]
        s = r["adaptive_share"]
        assert s["point_defined"] == (o > 0)
        if o > 0:
            assert s["point"] == pytest.approx(a / o, rel=1e-12)
        else:
            assert s["point"] is None


def test_the_tilt_proposers_adaptive_share_exceeds_the_seed_swaps(fx):
    """Known by construction (as tests/test_loop_replay.py): the seed swap's A ≈ 0, the known tilt's A > 0."""
    share = fx["boot"]["h5"]["adaptive_share_by_K"]
    for K in (10, 30):
        t = _row(share, arm=AGENT, n_val="all", K=K, subset="all")["adaptive_share"]
        c = _row(share, arm=C2_ARM, n_val="all", K=K, subset="all")["adaptive_share"]
        assert t["point"] > c["point"] + 0.2 and t["point"] > 0.2, (K, t["point"], c["point"])
    t30 = _row(fx["boot"]["rows"], arm=AGENT, n_val="all", K=30, subset="all")["A_K_SU"]
    c30 = _row(fx["boot"]["rows"], arm=C2_ARM, n_val="all", K=30, subset="all")["A_K_SU"]
    assert t30["ci95"][0] > 0 and c30["ci95"][0] < 0 < c30["ci95"][1]


def test_an_undefined_share_is_dropped_and_counted():
    """Replicates whose O_K_common sum is ≤ 0 are undefined, left out of the interval and counted; the point is null
    when the full sample's sum is ≤ 0."""
    def rows(dens):
        return [{"namespace": "main", "instance_id": f"i{j // 2}", "draw": j % 2, "n_val": 200, "A_K_SU": 0.5,
                 "O_K_common_SU": d} for j, d in enumerate(dens)]

    parts = ("m4-decomp", "x", "n200", "K10", "adaptive_share")
    rs = rows([1.0, -1.2, 2.0, -3.0, 0.5, -0.4])
    s = M4.share_reading(rs, 500, parts, "loop")
    W = inf.stream_weights([r["instance_id"] for r in rs], 500, parts)
    den = W @ np.array([r["O_K_common_SU"] for r in rs])
    assert s["point"] is None and not s["point_defined"]
    assert s["undefined"] == int((den <= 0).sum()) and 0 < s["undefined"] < 500
    ok = (W @ np.full(6, 0.5))[den > 0] / den[den > 0]
    assert s["ci95"] == pytest.approx(np.quantile(ok, [0.025, 0.975]).tolist(), rel=1e-12)
    s2 = M4.share_reading(rows([-1.0, -2.0, -0.5, -1.0]), 300, parts, "loop")
    assert s2["point"] is None and s2["undefined"] == 300 and s2["ci95"] is None and s2["se"] is None
    s3 = M4.share_reading(rows([1.0, 2.0, 0.5, 1.5]), 300, parts, "loop")
    assert s3["point"] == pytest.approx(4 * 0.5 / 5.0) and s3["undefined"] == 0


def test_the_replays_own_checks_are_copied(fx):
    checks = fx["boot"]["replay_checks"]
    assert [c["c2_check"] for c in checks] == [fx["r1"]["c2_check"], fx["r2"]["c2_check"]]
    assert [c["real_path_not_reproduced"] for c in checks] == [[], []]
    assert any(c["proposer_label"] == "c2" for c in checks[0]["c2_check"])


# R38 ------------------------------------------------------------------------------------------------------------------
def test_the_tailoring_points_are_the_contrasts_pooled_means(fx):
    pooled = {(c["setting_id"], c["agent_variant"], c["c5_variant"], c["n_val"], c["K"], c["subset"]): c
              for c in fx["r1"]["agent_vs_c5"]["pooled"] if c["candidates"] == "valid"}
    rows = [r for r in fx["tail"]["rows"] if r["pairs"]]
    assert {(r["setting_id"], r["agent_variant"], r["c5_variant"], r["n_val"], r["K"], r["subset"])
            for r in rows} == set(pooled)
    for r in rows:
        c = pooled[(r["setting_id"], r["agent_variant"], r["c5_variant"], r["n_val"], r["K"], r["subset"])]
        assert r["pairs"] == c["cells"] and r["c5_mix"] == c["c5_mix"]
        assert r["diff_SU"]["point"] == pytest.approx(c["mean"], abs=1e-12)
    assert {r["c5_mix"] for r in rows} == {"default", "local"} and {r["agent"] for r in rows} == {"F1/K30/fake"}


def test_the_tailoring_counts_cells_without_a_partner(fx):
    rows = fx["tail"]["rows"]

    def get(c5, n, K, sub="all"):
        r = _row(rows, c5=c5, n_val=n, K=K, subset=sub)
        return r["pairs"], r["only_agent"], r["only_c5"]

    assert get("F1/K30/c5", 200, 10) == (4, 0, 1)  # inst-2's C5 loop has no agent
    assert get("F1/K30/c5", 2000, 10) == (3, 1, 0)  # inst-0 d1's agent has no C5
    assert get("F1/K30/c5", "all", 10) == (7, 1, 1)
    assert get("F1/K30/c5", 2000, 30, "no_truncated_loops") == (2, 1, 1)  # the truncated agent loop drops out
    assert get("F1/K30/c5-local", 200, 10) == (2, 2, 0)
    assert get("F1/K30/c5-local", 2000, 10) == (0, 4, 0)
    assert _row(rows, c5="F1/K30/c5-local", n_val=2000, K=10, subset="all")["diff_SU"]["point"] is None
    (u,) = fx["tail"]["unpaired"]
    assert (u["side"], u["label"], u["loops"]) == ("agent", "F3/K30/fake", 1)


def test_the_tailoring_replicates_reproduce_from_the_seed_string(fx):
    loops = _loops(fx)

    def rows_of(label):
        return sorted((lp for lp in loops if f"{lp['arm']}/K{lp['K']}/{lp['proposer_label']}" == label), key=_order)

    agent, c5 = rows_of("F1/K30/fake"), {(lp["instance_id"], lp["draw"], lp["n_val"]): lp for lp in rows_of(
        "F1/K30/c5")}
    pairs = [(lp, c5[(lp["instance_id"], lp["draw"], lp["n_val"])]) for lp in agent
             if (lp["instance_id"], lp["draw"], lp["n_val"]) in c5]
    d = [LR._reads(a, "valid", "all")[30]["A_K_SU"] - LR._reads(c, "valid", "all")[30]["A_K_SU"] for a, c in pairs]
    keys = [(a["instance_id"], a["draw"]) for a, _ in pairs]
    parts = ("inference", "paired", "A_K_SU", 1.0, "m4-tailoring", "F1/K30/fake", "F1/K30/c5", "nall", "K30")
    assert M4.seed_string(parts) in fx["tail"]["seed_strings"]
    reps = _ref_reps(d, keys, {k: k[0] for k in keys}, B, parts)
    got = _row(fx["tail"]["rows"], c5="F1/K30/c5", n_val="all", K=30, subset="all")["diff_SU"]
    assert got["point"] == pytest.approx(np.mean(d), abs=1e-12)
    assert got["se"] == pytest.approx(float(np.std(reps, ddof=1)), rel=1e-10)
    assert got["ci95"] == pytest.approx(np.quantile(reps, [0.025, 0.975]).tolist(), rel=1e-10)


def test_the_calibration_mismatch_is_copied_beside_it(fx):
    cal = fx["tail"]["calibration"]
    src = fx["r1"]["calibration_paired"]
    assert len(cal) == len(src) and src
    for c, s in zip(cal, src):
        assert c["agent_median_sd_dV_over_sigma0"] == s["agent"]["sd_dV_over_sigma0"]["median"]
        assert c["c5_median_corr_v_parent"] == s["c5"]["corr_v_parent"]["median"]
        assert c["sd_dV_ratio_c5_over_agent"] == pytest.approx(s["c5"]["sd_dV_over_sigma0"]["median"]
                                                               / s["agent"]["sd_dV_over_sigma0"]["median"])
    assert fx["tail"]["label"] == M4.LABEL_TAILORING


def test_two_loops_of_one_variant_in_a_cell_are_refused_up_front(fx):
    """inference.paired refuses such a cell; the tailoring reading refuses before any pairing, naming the loops and
    their experiment key. The boot reading averages them (as loop_replay.aggregate does)."""
    reps = copy.deepcopy(fx["replays"])
    lp = next(x for x in reps[0]["loops"] if x["proposer_label"] == "fake" and x["instance_id"] == "inst-0"
              and x["draw"] == 0 and x["n_val"] == 200)
    reps[0]["loops"].append({**copy.deepcopy(lp), "loop_id": lp["loop_id"] + "-again"})
    with pytest.raises(M4.Refused, match="two loops of one variant") as e:
        M4.tailoring_report(reps, "valid", 20)
    assert lp["loop_id"] + "-again" in str(e.value) and str(lp["experiment_key_id"]) in str(e.value)
    assert "duplicate_experiment_keys" in str(e.value)
    M4.boot_report(reps, "valid", 20)


def test_one_label_pair_in_two_settings_is_refused(fx):
    """The tailoring seed parts name the (agent, C5) labels, not the setting: a second setting with the same labels
    would reuse the first one's bootstrap stream and seed string, so it is refused."""
    reps = copy.deepcopy(fx["replays"])
    for lp in reps[0]["loops"]:
        if lp["instance_id"] == "inst-1":
            lp["setting_id"] = "other-setting"
    with pytest.raises(M4.Refused, match="name two pairings"):
        M4.tailoring_report(reps, "valid", 20)


def test_paths_outside_the_repository_never_name_the_home_folder():
    home = Path.home()
    assert M4.rel(home) == "outside-repo"
    assert M4.rel(home.parent) == "outside-repo"
    assert M4.rel(home.parent / "someone-else") == "outside-repo/someone-else"
    assert M4.rel(home / "data") == "outside-repo/data"
    assert M4.rel(home / "data" / "f1") == "outside-repo/data/f1"
    assert M4.rel(home / "AppData" / f"pytest-of-{home.name}" / "pytest-1") == "outside-repo/pytest-1"
    assert M4.rel(REPO_ROOT / "analysis" / "m4_decomposition.py") == "analysis/m4_decomposition.py"
    assert M4.rel_command(f"x --out {home}") == "x --out outside-repo"


def test_the_quoted_prereg_sentence_is_prereg_line_636():
    lines = (REPO_ROOT / "PREREG.md").read_text(encoding="utf-8").splitlines()
    assert M4.PREREG_636 in lines[635]


# refusals -------------------------------------------------------------------------------------------------------------
def _edited_copy(src: Path, dst: Path, edit_loops=None, edit_json=None, jsonl_only: bool = False) -> Path:
    shutil.copytree(src, dst)
    rj = json.loads((dst / "replay.json").read_text(encoding="utf-8"))
    loops = [json.loads(x) for x in (dst / "replay_loops.jsonl").read_text(encoding="utf-8").splitlines() if x]
    if edit_loops:
        edit_loops(loops)
        if not jsonl_only:
            edit_loops(rj["loops"])
    if edit_json:
        edit_json(rj)
    (dst / "replay.json").write_text(json.dumps(rj, indent=1), encoding="utf-8")
    (dst / "replay_loops.jsonl").write_text("".join(json.dumps(x) + "\n" for x in loops), encoding="utf-8")
    return dst


@pytest.mark.parametrize("arm", sorted(M4.rules.GATED_ARMS))
@pytest.mark.parametrize("cmd", ["boot", "tailoring"])
def test_gated_arms_are_refused(fx, tmp_path, capsys, arm, cmd):
    def gate(loops):
        loops[0]["arm"] = arm

    d = _edited_copy(fx["f1"], tmp_path / "gated", gate)
    assert M4.main([cmd, "--run-id", "x", "--replay", str(d), "--B", "50", "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "refused" in err and "gated arm" in err and not (tmp_path / "out").exists()


def test_mismatched_duplicate_and_named_replays_are_refused(fx, tmp_path):
    def bump(loops):
        loops[0]["reads"]["valid"][0]["A_K_SU"] = 99.0

    with pytest.raises(M4.Refused, match="not one replay"):
        M4.read_replays([_edited_copy(fx["f1"], tmp_path / "a", bump, jsonl_only=True)], "valid")
    with pytest.raises(M4.Refused, match="in two replays"):
        M4.read_replays([fx["f1"], _edited_copy(fx["f1"], tmp_path / "b")], "valid")
    assert len(M4.read_replays([fx["f1"], fx["f1"]], "valid")) == 1  # one folder named twice counts once

    def named(rj):
        rj["run_ids"] = [*rj["run_ids"], "m3-online-confirmation"]

    with pytest.raises(M4.Refused, match="PREREG.md:1644"):
        M4.read_replays([_edited_copy(fx["f1"], tmp_path / "c", edit_json=named)], "valid")

    def pooled(rj):
        rj["namespaces"] = ["main", "pilot"]

    with pytest.raises(M4.Refused, match="pools namespaces"):
        M4.read_replays([_edited_copy(fx["f1"], tmp_path / "d", edit_json=pooled)], "valid")

    def other(rj):
        rj["generated_by"] = "analysis/loop_summary.py"

    with pytest.raises(M4.Refused, match="not written by"):
        M4.read_replays([_edited_copy(fx["f1"], tmp_path / "e", edit_json=other)], "valid")
    with pytest.raises(M4.Refused, match="missing"):
        M4.read_replays([tmp_path / "nothing"], "valid")


# the CLI --------------------------------------------------------------------------------------------------------------
LINE = re.compile(r"^(inputs: \d+ replay folders, \d+ loops|wrote \S+|sha256 [0-9a-f]{64} \S+)$")
DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")


@pytest.mark.parametrize("cmd", ["boot", "tailoring"])
def test_the_cli_prints_fixed_lines_and_writes_relative_paths(fx, tmp_path, capsys, cmd):
    out = tmp_path / "out"
    argv = [cmd, "--run-id", f"m4-{cmd}-test", "--replay", str(fx["f1"]), "--replay", str(fx["f3"]), "--B", "200",
            "--out", str(out)]
    assert M4.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"inputs: 2 replay folders, {len(_loops(fx))} loops" and len(lines) == 7
    assert all(LINE.match(x) for x in lines), lines
    for name in ("summary.json", "summary.md", "meta.json"):
        sha = next(x.split()[1] for x in lines if x.startswith("sha256") and x.endswith(name))
        assert sha == hashlib.sha256((out / name).read_bytes()).hexdigest()
    home = str(Path.home())
    # the privacy screen's own scan (analysis/g3_screen.py: its user-name terms, path, e-mail, key-format and
    # long-string rules), with no key values read from the environment or .env; then a few stricter checks of ours.
    # Its user-name line has a stand-in term, as the account's own terms can be common words ("root"): the home-name
    # and "pytest-of-" checks below stand in for it.
    screen = G3S.Screen(["HOMEUSERMARK"], ())
    for name in ("summary.json", "summary.md", "meta.json"):
        assert not any(screen.group(G3S.file_pieces(out / name))), (name, screen.group(G3S.file_pieces(out / name)))
        text = (out / name).read_text(encoding="utf-8")
        for h in (home, home.replace("\\", "/"), json.dumps(home)[1:-1], str(tmp_path),
                  "pytest-of-", "~"):
            assert h not in text, (name, h)
        assert not names_home(text), name
        assert not DRIVE.search(text), name
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert s["format"] == (M4.FORMAT_BOOT if cmd == "boot" else M4.FORMAT_TAILORING) and s["role"] == "exploratory"
    assert s["run_id"] == f"m4-{cmd}-test" and s["B"] == 200 and s["seed_strings"]
    assert "**EXPLORATORY.**" in md and "exploratory" in s["label"]
    files = {p: hashlib.sha256(p.read_bytes()).hexdigest() for d in (fx["f1"], fx["f3"])
             for p in (d / "replay_loops.jsonl", d / "replay.json")}
    assert [i["sha256"] for i in s["inputs"]] == list(files.values()) == [i["sha256"] for i in meta["inputs"]]
    assert all(i["path"].startswith("outside-repo/") for i in s["inputs"])
    assert meta["prereg_sha256"] == hashlib.sha256((REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()
    assert {"commit", "dirty_tracked"} <= set(meta["git"]) and meta["command"].startswith(
        f"uv run python -m analysis.m4_decomposition {cmd} --run-id")
    assert meta["paid_calls"] == 0 and meta["exit_reason"] == "ok" and set(meta["packages"]) >= {"numpy", "scipy"}
    assert [r["run_ids"] for r in meta["replays"]] == [["agent", "ctrl", "mixes"], ["f3"]]
    if cmd == "tailoring":
        assert M4.PREREG_636 in md and s["prereg_636"] == M4.PREREG_636 and s["calibration"]
    else:
        assert "Pooled under one arm label" not in md  # no fixture label covers two settings
    # the same inputs give the same summary; an existing summary is never overwritten
    assert M4.main([*argv[:-1], str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "summary.json").read_bytes() == (out / "summary.json").read_bytes()
    capsys.readouterr()
    assert M4.main(argv) == 2 and "already holds" in capsys.readouterr().err
