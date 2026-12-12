"""analysis/m4_climb.py (R39, exploratory): the climb-type strata and their refusal of any split but 7 / 5; optimism
and the decomposition per stratum against an independent recomputation (values and bootstrap draws) on synthetic loop
logs (tests/synthetic_logs.py) run through loop_summary and loop_replay; the gate readings per stratum on synthetic
evaluator tables (gates.evaluate.synthetic_loops, build_table): the stratum masks, the pooled strata against
evaluate()'s all-instance point, an independent reference for the points, the undefined replicates of the joint draw,
and the ranking's tie rules; the frozen-settings guard; both CLIs end to end (fixed console lines, the files, the
meta fields, no absolute path or user name). Synthetic inputs only."""

from __future__ import annotations

import json
import math
import re
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_runner as gr
from analysis import g3_screen as screen
from analysis import inference as inf
from analysis import loop_replay as lr
from analysis import loop_summary as LS
from analysis import m3_instances as m3
from analysis import m4_climb as mc
from analysis import post_freeze as pf
from gates import evaluate as gev
from gates.scores import GateSettings
from harness import config
from synthetic_logs import EDIT, TILT, make_spec, simulate, write_run

TWO = [f"syn-{i:02d}" for i in range(7)]
ONE = [f"syn-{i:02d}" for i in range(7, 12)]
GIT = {"commit": "0" * 40, "dirty_tracked": False, "untracked_code": False}
FIXED = (re.compile(r"^inputs: \d+ loops files, \d+ lines; \d+ replay folders, \d+ replayed loops$"),
         re.compile(r"^inputs: \d+ input runs, \d+ result copies$"),
         re.compile(r"^wrote \S+$"), re.compile(r"^sha256 [0-9a-f]{64} \S+$"))


def _admission(by: dict) -> dict:
    return {"run_id": "fake", "git_commit": "0" * 40,
            "admitted": [{"id": i, "family": "f", "climb_type": "c", "card_hash": "h", "measured_climb": s}
                         for s, ids in by.items() for i in ids]}


def _write_admission(path: Path, by: dict) -> Path:
    path.write_text(json.dumps(_admission(by)), encoding="utf-8")
    return path


def _ref_reps(values: list[float], instances: list[str], parts: tuple, B: int) -> np.ndarray:
    """An independent plain loop of the documented two-stage draw: SeedSequence([20261016, crc32 of each part]);
    per replicate the instances (first-seen order) with replacement, then the rows of each drawn instance."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(str(p).encode()) for p in parts)]))
    groups: OrderedDict = OrderedDict()
    for j, i in enumerate(instances):
        groups.setdefault(i, []).append(j)
    gl = [np.asarray(g) for g in groups.values()]
    v = np.asarray(values, np.float64)
    out = []
    for _ in range(B):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in picks])
        out.append(v[idx].mean())
    return np.asarray(out)


def _ref_quantile(x: np.ndarray, q: float) -> float:
    s = np.sort(x)
    h = (s.size - 1) * q
    i = int(math.floor(h))
    return float(s[i] + (h - i) * (s[min(i + 1, s.size - 1)] - s[i]))


# the strata -----------------------------------------------------------------------------------------------------------
def test_the_strata_are_7_and_5_and_any_other_split_is_refused(tmp_path):
    by, rec = mc.load_strata(_write_admission(tmp_path / "adm.json", {"two_step": TWO, "one_step": ONE}))
    assert by == {"two_step": sorted(TWO), "one_step": sorted(ONE)} and mc.STRATA == m3.STRATA
    assert rec["sha256"] == __import__("hashlib").sha256((tmp_path / "adm.json").read_bytes()).hexdigest()
    six = {"two_step": TWO[:6], "one_step": TWO[6:] + ONE}
    with pytest.raises(mc.Refused, match=r"\{'two_step': 6, 'one_step': 6\}"):
        mc.load_strata(_write_admission(tmp_path / "six.json", six))
    with pytest.raises(mc.Refused, match="listed twice"):  # m3_instances' own refusal, a SystemExit, turned into ours
        mc.load_strata(_write_admission(tmp_path / "dup.json", {"two_step": TWO + [TWO[0]], "one_step": ONE}))
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(mc.Refused, match="damaged"):
        mc.load_strata(tmp_path / "bad.json")
    with pytest.raises(mc.Refused, match="missing"):
        mc.load_strata(tmp_path / "none.json")


# optimism and the decomposition: synthetic loop logs ----------------------------------------------------------------
@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """12 admitted instances × 2 main draws × 2 arms (n = 200, K = 12: reads at 10 and 12), plus one loop of an
    instance the admission record does not list; loop_summary's loops.jsonl and loop_replay's folder."""
    root = tmp_path_factory.mktemp("climb_logs")
    rng = np.random.default_rng(20261129)
    loops = []
    for iid in [*TWO, *ONE, "syn-x"]:
        for d in (0, 1) if iid != "syn-x" else (0,):
            for label, model in (("fake", EDIT), ("tilt", TILT)):
                sp = make_spec({"label": label, "kind": "scripted", "params": {"script": "e2e"}}, instances=[iid],
                               draws=[d], namespace="main", n_val=[200], shadow_R=4)
                loops.append((sp, *simulate(model, sp, rng)))
    write_run(root, "syn", loops)
    s = LS.summarise(["syn"], raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "ref")
    LS.write(s, root / "summary", root / "committed", "test")
    assert lr.main(["--run-id", "syn", "--raw-root", str(root / "raw"), "--committed-root", str(root / "committed"),
                    "--out", str(root / "replay")]) == 0
    loops_path = root / "committed" / "syn" / "loops.jsonl"
    lines = [json.loads(x) for x in loops_path.read_text(encoding="utf-8").splitlines()]
    reps = [json.loads(x) for x in (root / "replay" / "replay_loops.jsonl").read_text(encoding="utf-8").splitlines()]
    adm = _write_admission(root / "admission.json", {"two_step": TWO, "one_step": ONE})
    return {"root": root, "loops_path": loops_path, "lines": lines, "replay": root / "replay", "replay_loops": reps,
            "admission": adm, "strata": mc.load_strata(adm)[0]}


def _o_su(line: dict, K: int) -> float | None:
    """E1 in SU recomputed from a loops.jsonl line's own fields (not through inference.reads)."""
    e = next((e for e in line["reads"] if e["K"] == K), None)
    if e is None or e.get("T_K") is None:
        return None
    su = line["sigma0_ll"] / math.sqrt(line["n_val"])
    return ((line["V_0"] - e["V_K"]) - (line["T_0"] - e["T_K"])) / su


def _t_su(line: dict, K: int) -> float | None:
    e = next((e for e in line["reads"] if e["K"] == K), None)
    if e is None or e.get("T_K") is None:
        return None
    return (line["T_0"] - e["T_K"]) / (line["sigma0_ll"] / math.sqrt(line["n_val"]))


def _arm(line: dict) -> str:
    return f"{line['arm']}/{line['disclosure']}/K{line['K']}/{line['proposer_label']}"


def _key(line: dict) -> tuple:
    return line["namespace"], line["instance_id"], line["draw"], line["n_val"], line["run_id"], line["loop_id"]


def test_optimism_per_stratum_against_an_independent_recomputation(logs):
    B = 500
    o = mc.optimism(logs["lines"], logs["strata"], B=B)
    assert o["read_Ks"] == [10, 12] and o["lines"] == 50 and o["lines_read"] == 48
    assert o["left_out"] == {"real_dataset": 0, "not_admitted": 2, "not_admitted_instances": ["syn-x"]}
    rows = {(r["arm"], r["n_val"], r["K"]): r for r in o["rows"]}
    assert set(rows) == {(f"F1/D1/K12/{lab}", 200, K) for lab in ("fake", "tilt") for K in (10, 12)}
    for (arm, n, K), r in rows.items():
        for q, f in (("O_SU", _o_su), ("tgain_SU", _t_su)):
            per = r["quantities"][q]
            reps = {}
            for s, ids in (("two_step", TWO), ("one_step", ONE)):
                ls_ = sorted((x for x in logs["lines"] if x["instance_id"] in ids and _arm(x) == arm), key=_key)
                v = [f(x, K) for x in ls_]
                assert None not in v
                assert len(v) == 2 * len(ids)  # two draws per instance
                parts = ("inference", "mean", "m4-climb", s, arm, f"n{n}", f"K{K}")
                reps[s] = _ref_reps(v, [x["instance_id"] for x in ls_], parts, B)
                got = per[s]
                assert got["point"] == pytest.approx(float(np.mean(v)), abs=1e-12)
                assert got["ci95"] == pytest.approx([_ref_quantile(reps[s], 0.025), _ref_quantile(reps[s], 0.975)],
                                                    abs=1e-12)
                assert (got["loops"], got["instances"], got["B"], got["undefined"]) == (len(v), len(ids), B, 0)
                assert got["seed_string"] == "/".join(["20261016", *parts])
            d = reps["two_step"] - reps["one_step"]  # independent stratum bootstraps
            assert per[mc.DIFF]["point"] == pytest.approx(per["two_step"]["point"] - per["one_step"]["point"],
                                                          abs=1e-12)
            assert per[mc.DIFF]["ci95"] == pytest.approx([_ref_quantile(d, 0.025), _ref_quantile(d, 0.975)],
                                                         abs=1e-12)
    # the input order does not move the draw (the rows are sorted first)
    again = mc.optimism(list(reversed(logs["lines"])), logs["strata"], B=B)
    assert again["rows"] == o["rows"]


def test_lines_of_real_data_and_unlisted_instances_are_left_out_and_counted(logs):
    real = config.REAL_NAMESPACES[0]
    extra = [{**logs["lines"][0], "run_id": "r2", "namespace": real, "instance_id": "openml-1"}]
    o = mc.optimism(logs["lines"] + extra, logs["strata"], B=50)
    assert o["left_out"]["real_dataset"] == 1 and o["left_out"]["not_admitted_instances"] == ["syn-x"]


def test_two_loops_of_one_arm_in_one_cell_are_refused(logs):
    dup = {**logs["lines"][0], "run_id": "rerun"}  # another run, the same arm and cell
    with pytest.raises(mc.Refused, match="two loops of"):
        mc.optimism(logs["lines"] + [dup], logs["strata"], B=50)


def test_the_same_loop_in_two_files_is_refused(logs, tmp_path):
    p = tmp_path / "copy.jsonl"
    p.write_bytes(logs["loops_path"].read_bytes())
    with pytest.raises(mc.Refused, match="count twice"):
        mc.loops_inputs([logs["loops_path"], p])
    (tmp_path / "bad.jsonl").write_text('{"a": 1}\n[1]\n', encoding="utf-8")
    with pytest.raises(mc.Refused, match="line 2 is not an object"):
        mc.loops_inputs([tmp_path / "bad.jsonl"])


def test_the_decomposition_per_stratum_against_the_replays_own_values(logs):
    B = 400
    reps = mc.read_replays([logs["replay"]])
    d = mc.decomposition(reps, logs["strata"], B=B)
    assert (d["loops"], d["loops_read"], d["left_out"]["not_admitted_instances"]) == (50, 48, ["syn-x"])
    rows = {(r["arm"], r["n_val"], r["K"]): r for r in d["rows"]}
    # the replay's loop lines carry the experiment, which stands in for the disclosure (as R37's module)
    assert set(rows) == {(f"F1/m1-test/K12/{lab}", 200, K) for lab in ("fake", "tilt") for K in (10, 12)}
    for (arm, n, K), r in rows.items():
        lab = arm.split("/")[-1]
        for q in mc.REPLAY_QUANTITIES:
            rr = {}
            for s, ids in (("two_step", TWO), ("one_step", ONE)):
                lps = sorted((lp for lp in logs["replay_loops"] if lp["instance_id"] in ids
                              and lp["proposer_label"] == lab),
                             key=lambda lp: (lp["instance_id"], lp["draw"], lp["n_val"], lp["run_id"], lp["loop_id"]))
                v = [next(e for e in lp["reads"]["valid"] if e["K"] == K)[q] for lp in lps]
                rr[s] = _ref_reps(v, [lp["instance_id"] for lp in lps],
                                  ("inference", "mean", "m4-climb", s, arm, f"n{n}", f"K{K}"), B)
                assert r["quantities"][q][s]["point"] == pytest.approx(float(np.mean(v)), abs=1e-12)
                assert r["quantities"][q][s]["ci95"] == pytest.approx(
                    [_ref_quantile(rr[s], 0.025), _ref_quantile(rr[s], 0.975)], abs=1e-12)
            dd = rr["two_step"] - rr["one_step"]
            assert r["quantities"][q][mc.DIFF]["ci95"] == pytest.approx(
                [_ref_quantile(dd, 0.025), _ref_quantile(dd, 0.975)], abs=1e-12)


def _replay_dir(d: Path, loops: list[dict], **over) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rj = {"generated_by": "analysis/loop_replay.py", "run_ids": ["syn"], "namespaces": ["main"], "loops": loops,
          **over}
    (d / "replay.json").write_text(json.dumps(rj), encoding="utf-8")
    (d / "replay_loops.jsonl").write_text("".join(json.dumps(lp) + "\n" for lp in over.get("lines", loops)),
                                          encoding="utf-8")
    return d


def test_replay_folders_that_are_not_one_ungated_single_namespace_replay_are_refused(logs, tmp_path):
    lps = logs["replay_loops"][:2]
    with pytest.raises(mc.Refused, match="pools namespaces"):
        mc.read_replay(_replay_dir(tmp_path / "a", lps, namespaces=["main", "pilot"]))
    with pytest.raises(mc.Refused, match="gated arm"):
        mc.read_replay(_replay_dir(tmp_path / "b", [{**lps[0], "arm": "F1-fresh-seed"}]))
    with pytest.raises(mc.Refused, match="not one replay"):
        mc.read_replay(_replay_dir(tmp_path / "c", lps, lines=lps[:1]))
    with pytest.raises(mc.Refused, match="not written by"):
        mc.read_replay(_replay_dir(tmp_path / "d", lps, generated_by="x"))
    with pytest.raises(mc.Refused, match="keeps from the frozen replay"):
        mc.read_replay(_replay_dir(tmp_path / "e", lps, run_ids=["m3-online-confirmation"]))
    with pytest.raises(mc.Refused, match="two replays"):
        mc.read_replays([_replay_dir(tmp_path / "f", lps), _replay_dir(tmp_path / "g", lps)])


# the outputs: no absolute path, user name or e-mail ------------------------------------------------------------------
def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _assert_private(out: Path) -> None:
    home = Path.home().name.casefold()
    for name in ("summary.json", "summary.md", "meta.json"):
        text = (out / name).read_text(encoding="utf-8")
        pieces = list(_strings(json.loads(text))) if name.endswith(".json") else [text]
        for t in pieces:
            for rx in (screen.DRIVE, screen.UNC, screen.POSIX, screen.EMAIL):
                assert not rx.search(t), (name, t)
            assert home not in t.casefold(), name


def _console_fixed(text: str) -> None:
    lines = [x for x in text.splitlines() if x.strip()]
    assert lines and all(any(rx.match(x) for rx in FIXED) for x in lines), lines


def test_the_loops_cli_end_to_end(logs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LS, "git_info", lambda: dict(GIT))
    out = tmp_path / "out"
    rc = mc.main(["loops", "--run-id", "m4-climb-test", "--admission", str(logs["admission"]),
                  "--loops", str(logs["loops_path"]), "--replay", str(logs["replay"]), "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    _console_fixed(cap.out)
    assert "inputs: 1 loops files, 50 lines; 1 replay folders, 50 replayed loops" in cap.out
    for name in ("summary.json", "summary.md", "meta.json"):
        data = (out / name).read_bytes()
        assert f"sha256 {__import__('hashlib').sha256(data).hexdigest()} outside-repo/out/{name}" in cap.out
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["format"] == "bottomless-m4-climb-v1" and s["label"] == "exploratory (PREREG.md:764, :1159)"
    assert s["strata"] == {"two_step": TWO, "one_step": ONE}
    assert isinstance(s["optimism"], list) and isinstance(s["decomposition"], list) and s["optimism"]
    assert s["decomposition"] and s["gates"] is None and s["ranking"] is None
    assert (s["optimism_inputs"]["lines"], s["decomposition_inputs"]["loops"]) == (50, 50)
    assert set(s["optimism"][0]["quantities"]["O_SU"]) == {"two_step", "one_step", mc.DIFF}
    assert "Claude's choice" in s["statistics"]["difference"]
    m = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    sha = __import__("hashlib").sha256
    assert m["prereg_sha256"] == sha((Path(mc.REPO_ROOT) / "PREREG.md").read_bytes()).hexdigest()
    assert (m["git_commit"], m["git_dirty"]) == (GIT["commit"], False) and m["label"] == mc.LABEL
    got = {i["what"]: i["sha256"] for i in m["inputs"]}
    assert got["admission record"] == sha(logs["admission"].read_bytes()).hexdigest()
    assert got["loops.jsonl"] == sha(logs["loops_path"].read_bytes()).hexdigest()
    assert got["replay_loops.jsonl"] == sha((logs["replay"] / "replay_loops.jsonl").read_bytes()).hexdigest()
    assert got["replay.json"] == sha((logs["replay"] / "replay.json").read_bytes()).hexdigest()
    assert m["started_utc"] <= m["finished_utc"] and m["command"].startswith("uv run python -m analysis.m4_climb loops")
    assert set(m["packages"]) == {"python", "numpy", "scipy"} and m["bootstrap"]["B"] == 2000
    assert m["uv_lock_sha256"] == sha((Path(mc.REPO_ROOT) / "uv.lock").read_bytes()).hexdigest()
    assert "**EXPLORATORY.**" in (out / "summary.md").read_text(encoding="utf-8")
    _assert_private(out)
    # a second run into the same folder is refused, and nothing is printed but the refusal
    rc = mc.main(["loops", "--run-id", "m4-climb-test", "--admission", str(logs["admission"]),
                  "--loops", str(logs["loops_path"]), "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 2 and cap.out == "" and cap.err.startswith("refused: ")


def test_the_loops_cli_refuses_a_6_6_split_before_writing(logs, tmp_path, capsys):
    adm = _write_admission(tmp_path / "six.json", {"two_step": TWO[:6], "one_step": TWO[6:] + ONE})
    out = tmp_path / "out"
    rc = mc.main(["loops", "--run-id", "x", "--admission", str(adm), "--loops", str(logs["loops_path"]),
                  "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 2 and cap.out == "" and "refused:" in cap.err and not out.exists()
    # neither --loops nor --replay: refused
    rc = mc.main(["loops", "--run-id", "x", "--admission", str(logs["admission"]), "--out", str(out)])
    assert rc == 2 and not out.exists()


def test_the_loops_cli_with_replays_only_writes_no_optimism(logs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LS, "git_info", lambda: dict(GIT))
    out = tmp_path / "out"
    assert mc.main(["loops", "--run-id", "y", "--admission", str(logs["admission"]), "--replay", str(logs["replay"]),
                    "--out", str(out)]) == 0
    _console_fixed(capsys.readouterr().out)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["optimism"] is None and s["optimism_inputs"] is None and s["decomposition"]


# the gates: synthetic evaluator tables ------------------------------------------------------------------------------
EXTERNAL = {"llm_judge": "all", "train_cv": "sample", "fresh_seed": "sample", "fresh_agent_recovery": "sample",
            "occam_B32": "sample"}


def _external(loops: list, seed: int = 5) -> list[dict]:
    """Result rows for the five ranked gates computed outside the evaluator: the judge on every edit, the others on
    the draw-0 loops (a shared loop sample); every row carries its costs."""
    rng = np.random.default_rng(seed)
    out = []
    for gi, (g, scope) in enumerate(EXTERNAL.items()):
        for lp in loops:
            if scope == "sample" and lp.draw != 0:
                continue
            for a, tr in sorted(lp.truth.items()):
                sc = float(tr.dT + (0.004 + 0.002 * gi) * rng.standard_normal())
                out.append({"gate": g, "loop_id": lp.ctx.loop_id, "a": a, "score": sc, "accept": sc > 0.002,
                            "extra_fits": 1.0, "extra_llm_calls": float(g in ("llm_judge", "occam_B32")),
                            "extra_usd": 0.001 * (gi + 1), "extra_cpu_seconds": 2.0 + gi})
    return out


def _table(instances: int, seed: int = 11, ns=(200, 2000, 20000)):
    L = gev.synthetic_loops(seed=seed, instances=instances, loops_per_instance=2, ns=ns, proposals_per_loop=12)
    L = [lp for lp in L]
    for lp in L:  # the synthetic ids syn-<i>, renamed to the admission's syn-<ii>
        lp.instance_id = f"syn-{int(lp.instance_id.split('-')[1]):02d}"
    return gev.build_table(L, GateSettings(), _external(L)), L


@pytest.fixture(scope="module")
def table():
    tab, _ = _table(12)
    return tab, gev.EvalSettings(bootstrap=200), {"two_step": TWO, "one_step": ONE}


def _n_mask(tab, nl: str) -> np.ndarray:
    k = int(nl.split("=")[-1])
    return tab.n >= k if nl.startswith("n>=") else tab.n == k


def test_stratum_masks_select_exactly_the_listed_instances(table):
    tab, s, strata = table
    masks = gev.strata_masks(tab, s)
    assert set(mc.N_STRATA) <= set(masks)
    for st, ids in strata.items():
        for nl in mc.N_STRATA:
            m = mc.stratum_mask(tab, masks, nl, ids)
            assert set(tab.instance[m].tolist()) == set(ids)
            assert np.array_equal(m, _n_mask(tab, nl) & np.array([i in ids for i in tab.instance.tolist()]))
    # the two strata partition every n-stratum
    for nl in mc.N_STRATA:
        a, b = (mc.stratum_mask(tab, masks, nl, strata[st]) for st in mc.STRATA)
        assert not (a & b).any() and np.array_equal(a | b, np.asarray(masks[nl], bool))
    cg = mc.climb_gates(tab, s, strata)
    assert cg["n_strata"] == list(mc.N_STRATA) and cg["n_strata_absent"] == []
    for st, ids in strata.items():
        for nl in mc.N_STRATA:
            assert cg["gate_strata"][st][nl]["instances"] == sorted(ids)
            assert cg["gate_strata"][st][nl]["n_instances"] == len(ids)


def _strip(res: dict) -> dict:
    return {g: {k: v for k, v in e.items()} for g, e in res["gates"].items()}


def test_the_pooled_strata_reproduce_evaluates_all_instance_point(table):
    tab, s, strata = table
    full = gev.evaluate(tab, s)
    masks = gev.strata_masks(tab, s)
    joint = gev.joint_draw(tab, s)
    cg = mc.climb_gates(tab, s, strata)["gate_strata"]
    for nl in mc.N_STRATA:
        union = mc.stratum_mask(tab, masks, nl, strata["two_step"]) | mc.stratum_mask(tab, masks, nl,
                                                                                      strata["one_step"])
        res = gev.evaluate_stratum(tab, union, nl, s, joint=joint)
        assert _strip(res) == _strip(full["strata"][nl])  # every point and interval, on the one joint draw
        assert cg["two_step"][nl]["n_resolved"] + cg["one_step"][nl]["n_resolved"] == \
            full["strata"][nl]["n_resolved"]


def _ref_auc(score: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = score[y], score[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (pos.size * neg.size))


def _ref_matched(score: np.ndarray, m: float) -> np.ndarray:
    """Accept the highest scores up to exactly m, a tied group at the threshold fractionally (independent)."""
    w = np.zeros(score.size)
    cum = 0.0
    for v in sorted(set(score.tolist()), reverse=True):
        g = score == v
        k = int(g.sum())
        take = min(1.0, max(0.0, (m - cum) / k))
        w[g] = take
        cum += take * k
    return w


def _ref_point(tab, sel: np.ndarray, gate: str, ref: str = "effect_size_k1") -> dict:
    ii = sel & tab.resolved & tab.has(gate) & tab.has(ref)
    if not ii.any():
        return {k: None for k in ("auc", "native_rate", "matched_fpr", "matched_dfpr", "usd", "cpu")}
    y, sc, sr = tab.label[ii], tab.scores[gate][ii], tab.scores[ref][ii]
    m = float(tab.accepts[ref][ii].sum())
    fpr_g = float((_ref_matched(sc, m) * ~y).sum() / m) if m > 0 else None
    fpr_r = float((_ref_matched(sr, m) * ~y).sum() / m) if m > 0 else None
    return {"auc": _ref_auc(sc, y), "native_rate": float(tab.accepts[gate][ii].mean()), "matched_fpr": fpr_g,
            "matched_dfpr": None if fpr_g is None else fpr_g - fpr_r,
            "usd": float(np.mean(tab.costs[gate]["extra_usd"][ii])),
            "cpu": None if np.isnan(tab.costs[gate]["extra_cpu_seconds"][ii]).any()
            else float(np.mean(tab.costs[gate]["extra_cpu_seconds"][ii]))}


def test_the_stratum_points_against_an_independent_reference(table):
    tab, s, strata = table
    cg = mc.climb_gates(tab, s, strata)
    for st, ids in strata.items():
        inst = np.array([i in ids for i in tab.instance.tolist()])
        for nl in mc.N_STRATA:
            for g in pf.RANKED:
                ref = _ref_point(tab, _n_mask(tab, nl) & inst, g)
                got = cg["gates"][st][nl][g]
                for m in mc.GATE_METRICS:
                    if ref[m] is None:
                        assert got[m]["point"] is None
                    else:
                        assert got[m]["point"] == pytest.approx(ref[m], abs=1e-12), (st, nl, g, m)
                    assert got[m]["undefined"] is not None and len(got[m]["ci95"]) == 2
                assert got["n_edits"] == int((_n_mask(tab, nl) & inst & tab.resolved & tab.has(g)).sum())


def test_a_replicate_drawing_no_instance_of_a_stratum_is_undefined_and_counted():
    tab, _ = _table(3, seed=3, ns=(200, 2000))
    s = gev.EvalSettings(bootstrap=300)
    strata = {"two_step": ["syn-00", "syn-01"], "one_step": ["syn-02"]}
    # every loop has an edit, so a drawn instance always carries weight in every n-stratum
    assert {(lid, n) for lid, n in zip(tab.loop.tolist(), tab.n.tolist())} == \
        {(x["loop"], x["n"]) for x in tab.loops}
    cg = mc.climb_gates(tab, s, strata)
    joint = gev.joint_draw(tab, s)
    cells = np.array([c["instance"] for c in joint.cells])
    absent = int((joint.W[:, cells == "syn-02"].sum(axis=1) == 0).sum())
    assert 0 < absent < 300
    for nl in ("n=200", "n=2000"):
        for g in pf.SCORE_ONLY:  # scored on every edit
            assert cg["gates"]["one_step"][nl][g]["native_rate"]["undefined"] == absent
    absent2 = int((joint.W[:, np.isin(cells, ["syn-00", "syn-01"])].sum(axis=1) == 0).sum())
    assert cg["gates"]["two_step"]["n=200"]["effect_size_k1"]["native_rate"]["undefined"] == absent2


def _entry(d200, d2000, auc=(0.6, 0.6), usd=(0.0, 0.0), cpu=(None, None)):
    return {"n=200": {"matched_dfpr": d200, "auc": auc[0], "cost": {"extra_usd": usd[0], "extra_cpu_seconds": cpu[0]}},
            "n=2000": {"matched_dfpr": d2000, "auc": auc[1],
                       "cost": {"extra_usd": usd[1], "extra_cpu_seconds": cpu[1]}}}


def test_the_ranking_follows_the_top2_rule_its_ties_and_b2_b4_b5():
    spec = {
        "effect_size_k1": _entry(-0.1, -0.1),
        # a complete tie: section 7.2's order (both score-only, null CPU counts 0)
        "split_validation": _entry(0.0, 0.0), "reuse_sign": _entry(0.0, 0.0),
        # equal after numpy.round(x, 12) (B4); the higher AUC first
        "train_cv": _entry(0.05, 0.15, auc=(0.7, 0.7), cpu=(1.0, 1.0)),
        "fresh_seed": _entry(0.1, 0.1 + 1e-14, auc=(0.8, 0.8), cpu=(1.0, 1.0)),
        # tied to the CPU level: a score-only gate's null CPU counts 0 (B5)
        "thresholdout": _entry(0.2, 0.2, auc=(0.65, 0.65)),
        "llm_judge": _entry(0.2, 0.2, auc=(0.65, 0.65), cpu=(2.0, 2.0)),
        # an undefined AUC among the tied: that level does not decide, the dollars do (B2, B5)
        "bonferroni_mcnemar": _entry(0.3, 0.3, auc=(None, 0.9)),
        "fresh_agent_recovery": _entry(0.3, 0.3, auc=(0.9, 0.9), usd=(0.5, 0.5), cpu=(1.0, 1.0)),
        # undefined at n = 2,000: not ranked (B2)
        "occam_B32": _entry(0.05, None, auc=(0.9, 0.9), usd=(0.1, 0.1), cpu=(1.0, 1.0)),
    }
    per_n = {st: {"gates": {g: e[st] for g, e in spec.items()}} for st in ("n=200", "n=2000")}
    r = mc.rank_stratum(per_n)
    assert r["ranking"] == ["effect_size_k1", "split_validation", "reuse_sign", "fresh_seed", "train_cv",
                            "thresholdout", "llm_judge", "bonferroni_mcnemar", "fresh_agent_recovery"]
    by = {x["gate"]: x for x in r["order"]}
    assert by["split_validation"]["separated_from_next_by"] == "section 7.2's order"
    assert by["fresh_seed"]["separated_from_next_by"] == "auc"
    assert by["thresholdout"]["separated_from_next_by"] == "extra_cpu_seconds"
    assert by["bonferroni_mcnemar"]["separated_from_next_by"] == "extra_usd"
    assert by["thresholdout"]["extra_cpu_seconds"]["mean"] == 0.0
    assert by["occam_B32"]["rank"] is None and by["occam_B32"]["not_ranked_strata"] == ["n=2000"]
    assert by["fresh_seed"]["rank_statistic"]["mean"] == by["train_cv"]["rank_statistic"]["mean"] == 0.1
    assert {"gates": ["bonferroni_mcnemar", "fresh_agent_recovery"], "level": "auc",
            "undefined": ["bonferroni_mcnemar"]} in r["skipped_levels"]
    assert r["ranked"] == 9 and [x["gate"] for x in r["order"]][-1] == "occam_B32"
    with pytest.raises(mc.Refused, match="absent"):
        mc.rank_stratum({"n=200": per_n["n=200"]})


def test_the_ranking_on_a_synthetic_table_against_an_independent_sort(table):
    tab, s, strata = table
    rep = mc.gates_report(tab, s, strata)
    pos = {g: i for i, g in enumerate(pf.RANKED)}
    for st, ids in strata.items():
        inst = np.array([i in ids for i in tab.instance.tolist()])
        keys = {}
        for g in pf.RANKED:
            pts = [_ref_point(tab, _n_mask(tab, nl) & inst, g) for nl in ("n=200", "n=2000")]
            if any(p["matched_dfpr"] is None for p in pts):
                continue
            cpu = [0.0 if (p["cpu"] is None and g in pf.SCORE_ONLY) else p["cpu"] for p in pts]
            assert None not in cpu and None not in [p["auc"] for p in pts]

            def mean(xs):
                return float(np.round(sum(xs) / 2, 12))

            keys[g] = (mean([p["matched_dfpr"] for p in pts]), -mean([p["auc"] for p in pts]),
                       mean([p["usd"] for p in pts]), mean(cpu), pos[g])
        assert rep["ranking"][st] == sorted(keys, key=keys.get)
    assert set(rep["gates"]) == set(mc.STRATA) and rep["joint_seed"] == "20261016/bootstrap/scm/joint"


def test_absent_gates_and_instances_in_no_stratum_are_refused(table):
    tab, s, strata = table
    with pytest.raises(mc.Refused, match="no stratum"):
        mc.climb_gates(tab, s, {"two_step": TWO, "one_step": ONE[:-1]})
    g = "occam_B32"
    bare = gev.EditTable(**{**tab.__dict__, "gates": [x for x in tab.gates if x != g]})
    with pytest.raises(mc.Refused, match="B2"):
        mc.climb_gates(bare, s, strata)


# the frozen settings and the gates CLI --------------------------------------------------------------------------------
P0, P1, P2 = "a" * 64, "b" * 64, "c" * 64


def _chain(tmp_path: Path, *, p2_changes_scm: bool = True) -> tuple:
    f = tmp_path / "settings.json"
    cmd = {"settings": gev.EvalSettings().to_json(), "gate_settings": GateSettings().to_json()}
    f.write_text(json.dumps({"gates.evaluate --seed-namespace scm": cmd, "other": {}}), encoding="utf-8")
    sha = __import__("hashlib").sha256(f.read_bytes()).hexdigest()
    e = {"settings_file": f, "settings_sha256": sha}
    return ({"sha256": P0, **e, "changes_evaluator": {"scm": False, "real": False}},
            {"sha256": P1, **e, "changes_evaluator": {"scm": False, "real": True}},
            {"sha256": P2, **e, "changes_evaluator": {"scm": p2_changes_scm, "real": True}}), cmd


def test_the_frozen_settings_guard(tmp_path):
    chain, cmd = _chain(tmp_path)
    v, rec = mc.gates_version(P1, 2000, chain)
    assert v["gate_settings"] == cmd["gate_settings"]
    assert v["expected_settings"] == {**cmd["settings"], "bootstrap": 2000}
    assert (rec["frozen_bootstrap"], rec["chain_entry"], rec["chain_position_of_prereg_version"]) == (2000, P0, 1)
    v, _ = mc.gates_version(P0, 300, chain)
    assert v["expected_settings"]["bootstrap"] == 300
    assert gr.eval_settings(v["expected_settings"]).bootstrap == 300  # edit_table's own round trip
    with pytest.raises(mc.Refused, match="change what the SCM evaluator computes"):
        mc.gates_version(P2, 2000, chain)
    with pytest.raises(mc.Refused, match="not in post_freeze.PREREG_CHAIN"):
        mc.gates_version("d" * 64, 2000, chain)
    with pytest.raises(mc.Refused, match="full sha256"):
        mc.gates_version(P1[:12], 2000, chain)
    with pytest.raises(mc.Refused, match="positive"):
        mc.gates_version(P1, 0, chain)
    bad = ({**chain[0], "settings_sha256": "0" * 64},) + chain[1:]
    with pytest.raises(mc.Refused, match="frozen evaluator command"):
        mc.gates_version(P1, 2000, bad)


def test_the_gates_cli_end_to_end(table, tmp_path, monkeypatch, capsys):
    tab, _, _ = table
    chain, cmd = _chain(tmp_path)
    monkeypatch.setattr(pf, "PREREG_CHAIN", chain)
    monkeypatch.setattr(LS, "git_info", lambda: dict(GIT))
    copies = tmp_path / "copies"
    for run in ("m2-train-cv", "m2-judge", "m2-occam"):
        (copies / run).mkdir(parents=True)
        (copies / run / "results.jsonl").write_text(f'{{"gate": "{run}"}}\n', encoding="utf-8")
    (copies / "m2-occam" / "decisions.jsonl").write_text("{}\n", encoding="utf-8")  # not read
    sha = __import__("hashlib").sha256
    recorded = {f"{p.parent.name}/results.jsonl": sha(p.read_bytes()).hexdigest()
                for p in copies.glob("*/results.jsonl")}
    monkeypatch.setattr(mc, "expected_copies", lambda: dict(recorded))
    raw = tmp_path / "raw-loops"
    seen = {}

    def fake_edit_table(input_runs, raw_root, results, version, *, prereg_version, check_git):
        seen.update(input_runs=input_runs, raw_root=raw_root, results=results, version=version,
                    prereg_version=prereg_version, check_git=check_git)
        return tab, gr.eval_settings(version["expected_settings"])

    monkeypatch.setattr(gr, "edit_table", fake_edit_table)
    adm = _write_admission(tmp_path / "adm.json", {"two_step": TWO, "one_step": ONE})
    out = tmp_path / "gates-out"
    rc = mc.main(["gates", "--run-id", "m4-climb-gates-test", "--admission", str(adm), "--input-run", "m2-f1-grid",
                  "--prereg-version", P1, "--copies", str(copies), "--bootstrap", "200", "--raw-root", str(raw),
                  "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    _console_fixed(cap.out)
    assert "inputs: 1 input runs, 3 result copies" in cap.out
    assert seen["input_runs"] == ["m2-f1-grid"] and seen["raw_root"] == raw and seen["check_git"] is True
    assert seen["results"] == sorted(copies.glob("*/results.jsonl")) and seen["prereg_version"] == P1
    assert seen["version"] == {"expected_settings": {**cmd["settings"], "bootstrap": 200},
                               "gate_settings": cmd["gate_settings"]}
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["format"] == mc.FORMAT and s["label"] == mc.LABEL and s["optimism"] is None
    assert set(s["gates"]) == set(mc.STRATA) and set(s["ranking"]) == set(mc.STRATA)
    for st in mc.STRATA:
        assert set(s["gates"][st]) == set(mc.N_STRATA)
        for e in s["gates"][st]["n=200"].values():
            assert set(mc.GATE_METRICS) <= set(e) and "ci95" in e["auc"]
    assert s["gates_meta"]["B"] == 200 and s["gates_meta"]["joint_seed"] == "20261016/bootstrap/scm/joint"
    assert s["gates_meta"]["table_flags"] == dict(tab.flags) and "external_rows_unmatched" in tab.flags
    assert s["gates_meta"]["table_edit_set_sha256"] == gev.edit_set_sha256(tab.loop, tab.a)
    assert "Claude's choice" in s["statistics"]["gates"]
    m = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert m["prereg_version"] == P1 and m["input_runs"] == ["m2-f1-grid"]
    assert m["evaluator_settings"]["bootstrap"] == 200
    assert m["table_edit_set_sha256"] == gev.edit_set_sha256(tab.loop, tab.a)
    assert m["table_flags"] == dict(tab.flags)
    assert m["uv_lock_sha256"] == sha((Path(mc.REPO_ROOT) / "uv.lock").read_bytes()).hexdigest()
    copies_sha = sorted(i["sha256"] for i in m["inputs"] if i["what"].startswith("B6 copy"))
    assert copies_sha == sorted(sha(p.read_bytes()).hexdigest() for p in copies.glob("*/results.jsonl"))
    assert any(i["what"] == "frozen settings" and i["sha256"] == chain[0]["settings_sha256"] for i in m["inputs"])
    assert m["bootstrap"] == {"B": 200, "seed_string": "20261016/bootstrap/scm/joint"}
    _assert_private(out)


def test_the_gates_cli_refuses_a_version_outside_the_chain(table, tmp_path, monkeypatch, capsys):
    chain, _ = _chain(tmp_path)
    monkeypatch.setattr(pf, "PREREG_CHAIN", chain)

    def never(*a, **k):
        raise AssertionError("edit_table must not run")

    monkeypatch.setattr(gr, "edit_table", never)
    (tmp_path / "copies" / "m2-judge").mkdir(parents=True)
    (tmp_path / "copies" / "m2-judge" / "results.jsonl").write_text("{}\n", encoding="utf-8")
    adm = _write_admission(tmp_path / "adm.json", {"two_step": TWO, "one_step": ONE})
    out = tmp_path / "out"
    rc = mc.main(["gates", "--run-id", "x", "--admission", str(adm), "--input-run", "m2-f1-grid",
                  "--prereg-version", "d" * 64, "--copies", str(tmp_path / "copies"), "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 2 and cap.out == "" and "refused:" in cap.err and not out.exists()
    rc = mc.main(["gates", "--run-id", "x", "--admission", str(adm), "--input-run", "m2-f1-grid",
                  "--prereg-version", P1, "--copies", str(tmp_path / "nothing"), "--out", str(out)])
    assert rc == 2 and not out.exists()


def test_the_copies_must_be_b6s_recorded_copies(tmp_path):
    from analysis import b1_check

    exp = mc.expected_copies()  # the four results.jsonl entries of B6's record; decisions.jsonl left out
    assert exp == {k: v for k, v in b1_check.COPIES_SHA256.items() if k.endswith("/results.jsonl")}
    assert set(exp) == {f"{r}/results.jsonl" for r in ("m2-judge", "m2-occam", "m2-fresh-seed", "m2-train-cv")}
    sha = __import__("hashlib").sha256
    d = tmp_path / "copies"
    for run in ("m2-judge", "m2-occam"):
        (d / run).mkdir(parents=True)
        (d / run / "results.jsonl").write_text(f'{{"gate": "{run}"}}\n', encoding="utf-8")
    (d / "m2-occam" / "decisions.jsonl").write_text("{}\n", encoding="utf-8")  # neither compared nor read
    rec = {f"{r}/results.jsonl": sha((d / r / "results.jsonl").read_bytes()).hexdigest()
           for r in ("m2-judge", "m2-occam")}
    got = mc.copies_results(d, rec)
    assert [(p.relative_to(d).as_posix(), h) for p, h in got] == sorted(rec.items())
    with pytest.raises(mc.Refused, match="not B6's recorded copies"):  # the real record: these are not B6's files
        mc.copies_results(d)
    with pytest.raises(mc.Refused, match=r"absent \['m2-train-cv/results.jsonl'\]"):
        mc.copies_results(d, {**rec, "m2-train-cv/results.jsonl": "0" * 64})
    (d / "m2-new-gate").mkdir()
    (d / "m2-new-gate" / "results.jsonl").write_text("{}\n", encoding="utf-8")  # a gate run B6 did not record
    with pytest.raises(mc.Refused, match=r"not recorded \['m2-new-gate/results.jsonl'\]"):
        mc.copies_results(d, rec)
    (d / "m2-new-gate" / "results.jsonl").unlink()
    (d / "m2-judge" / "results.jsonl").write_text('{"gate": "changed"}\n', encoding="utf-8")
    with pytest.raises(mc.Refused, match=r"\['m2-judge/results.jsonl'\] .* differ from B6's recorded sha256"):
        mc.copies_results(d, rec)
