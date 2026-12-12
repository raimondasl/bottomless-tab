"""analysis/m4_estimands.py (M4 reading R30, and R46's sandbox R_ref) on synthetic loop logs only (tests/synthetic_logs.py:
make_spec, simulate, write_run; then the frozen analysis/loop_summary.py's summarise and loop_line, as loops.jsonl):
the E1 point equals loop_summary.estimand_groups' mean at every K and subset; E4 equals a hand count from the records;
E3 (host) equals loop_summary's ratio, and the sandbox R_ref replaces it in the denominator; the same seed parts give
the same replicates (and equal inference.mean_boot's / inference._ratio's directly); "without truncated loops" drops a
truncated loop at every K, "without truncated reads" only its reads above K_reached; namespaces are refused unless
--exploratory; a loop named twice, or two loops of one arm in one cell, are refused; gated arms and arms on several
machines are labelled; the CLI prints fixed lines only and writes no absolute path.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis import g3_screen as gs
from analysis import inference as inf
from analysis import loop_summary as LS
from analysis import m4_estimands as M
from synthetic_logs import EDIT, make_spec, simulate, with_spec, write_run
from home_check import names_home

C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}
CARD = "c" * 64
KS = [10, 12]
B = 200


def _spec(proposer=None, inst="inst-a", draw=0, namespace="main", n=None) -> dict:
    s = make_spec(proposer, K=12, max_attempts=14, instances=[inst], draws=[draw], namespace=namespace)
    return with_spec(s, n_val=n) if n is not None else s


def _loops(namespace="main") -> list[tuple]:
    """Fake (scripted) loops on two instances at n = 200 (one truncated: inst-a draw 2, K_reached 11), two at n = 100,
    and two C5 loops."""
    out = []
    for i, (inst, d) in enumerate([("inst-a", 0), ("inst-a", 1), ("inst-b", 0), ("inst-b", 1), ("inst-b", 2)]):
        s = _spec(None, inst, d, namespace)
        out.append((s, *simulate(EDIT, s, np.random.default_rng(100 + i))))
    s = _spec(None, "inst-a", 2, namespace)
    out.append((s, *simulate(replace(EDIT, p_fail=0.2), s, np.random.default_rng(4))))
    for i, inst in enumerate(("inst-a", "inst-b")):
        s = _spec(None, inst, 0, namespace, n=100)
        out.append((s, *simulate(EDIT, s, np.random.default_rng(200 + i))))
        s = _spec(C5, inst, 0, namespace)
        out.append((s, *simulate(EDIT, s, np.random.default_rng(300 + i))))
    return out


def _pairs(root: Path, namespace="main") -> None:
    rows = [{"namespace": namespace, "instance_id": inst, "draw": d, "card_hash": CARD, "status": "ok",
             "R_ref": 0.40 + 0.001 * d, "R_ref_sandbox": sb, "T_start": 0.5}
            for inst, d, sb in [("inst-a", 0, 0.4002), ("inst-a", 1, 0.4011), ("inst-b", 0, 0.3995),
                                ("inst-b", 1, None)]]
    d = root / "ref-hpo" / "ref-test"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pairs-test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The run written, loop_summary's summary, its loops.jsonl and the loops' records."""
    root = tmp_path_factory.mktemp("m4est")
    loops = _loops()
    write_run(root, "syn-a", loops)
    _pairs(root)
    s = LS.summarise(["syn-a"], raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "ref-hpo")
    LS.write(s, root / "ls-a", root / "committed", "test", per_run_loops=False)
    return {"root": root, "summary": s, "loops_file": root / "ls-a" / "loops.jsonl", "loops": loops}


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_lines(path: Path, lines: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return path


def _row(s: dict, arm: str, n: int, K: int, sub: str = "all") -> dict:
    (r,) = [r for r in s["rows"] if r["arm"] == arm and r["n_val"] == n and r["K"] == K and r["subset"] == sub]
    return r


FAKE, C5ARM = "F1/D1/K12/fake", "F1/D1/K12/c5"


def test_the_fixture_has_what_the_checks_need(built):
    lines = _lines(built["loops_file"])
    assert len(lines) == 10
    tr = [r for r in lines if r["truncated"]]
    assert len(tr) == 1 and tr[0]["K_reached"] == 11 and tr[0]["instance_id"] == "inst-a" and tr[0]["draw"] == 2
    assert {r["ref"]["status"] for r in lines} == {"ok", "pending"}


def test_e1_e2_vgain_points_equal_loop_summarys_means_at_every_K_and_subset(built):
    s = M.summarise([built["loops_file"]], run_id="t", Ks=KS, B=B)
    groups = built["summary"]["estimands"]
    checked = 0
    for g in groups:
        arm = inf.arm_of({"arm": g["arm"], "disclosure": "D1", "loop_K": 12, "proposer_label": g["proposer_label"]})
        for sub in M.SUBSETS:
            r = _row(s, arm, g["n_val"], g["K"], sub)
            for v, f in (("E1_SU", "E1_SU"), ("E2_SU", "E2_SU"), ("vgain_SU", "vgain_SU")):
                assert r[v]["point"] == pytest.approx(g[sub][f]["mean"], rel=1e-12, abs=1e-12)
            assert r["loops"] == g[sub]["n"]
            checked += 1
    assert checked == len(groups) * 3 and checked == 3 * 2 * 3  # 3 (arm, n) groups x 2 K x 3 subsets


def test_e3_host_equals_loop_summarys_ratio_and_sandbox_swaps_the_denominator(built):
    s = M.summarise([built["loops_file"]], run_id="t", Ks=KS, B=B)
    lines = {(r["run_id"], r["loop_id"]): r for r in _lines(built["loops_file"])}
    g = next(x for x in built["summary"]["estimands"] if x["proposer_label"] == "fake" and x["n_val"] == 200
             and x["K"] == 12)
    r = _row(s, FAKE, 200, 12)
    assert r["E3_host"]["point"] == pytest.approx(g["all"]["E3"]["ratio"], rel=1e-12)
    assert r["E3_host"]["loops"] == g["all"]["E3"]["n"] == 4 and r["E3_ref_status"] == {"ok": 4, "pending": 2}
    # by hand: the sandbox reading uses the 3 ok pairs that record a sandbox R_ref
    rs = [x for x in inf.reads(lines.values(), K=12) if inf.arm_of(x) == FAKE and x["n_val"] == 200]
    keep = [(x, lines[(x["run_id"], x["loop_id"])]["ref"]) for x in rs]
    keep = [(x, ref) for x, ref in keep if ref["status"] == "ok" and ref.get("R_ref_sandbox") is not None]
    assert len(keep) == 3 == r["E3_sandbox"]["loops"]
    want = sum(x["T_0"] - x["T_K"] for x, _ in keep) / sum(x["T_0"] - ref["R_ref_sandbox"] for x, ref in keep)
    assert r["E3_sandbox"]["point"] == pytest.approx(want, rel=1e-12)


def _hand_fpr(recs: list[dict], K: int) -> tuple[int, int]:
    """(accepted with a False label, accepted) among the attempts the read at K made, from the records."""
    reached = recs[-1]["k"]
    made = [r for r in recs if r["k"] <= K] if K <= reached else recs
    acc = [r for r in made if r["a"] > 0 and r["accepted"]]
    return sum(r["label"] is False for r in acc), len(acc)


def test_e4_equals_a_hand_count_from_the_records(built):
    s = M.summarise([built["loops_file"]], run_id="t", Ks=KS, B=B)
    for K in KS:
        for arm, kind, n in ((FAKE, "scripted", 200), (FAKE, "scripted", 100), (C5ARM, "c5", 200)):
            want_f = want_a = 0
            for spec, recs, _, _ in built["loops"]:
                if spec["proposer"]["kind"] == kind and spec["n_val"] == n:
                    f, a = _hand_fpr(recs, K)
                    want_f, want_a = want_f + f, want_a + a
            r = _row(s, arm, n, K)
            assert want_a > 0 and r["E4_fpr"]["point"] == pytest.approx(want_f / want_a, rel=1e-12)
    # an accepted edit with an unresolved label leaves the denominator (Σ false / Σ (accepted − unresolved))
    lines = _lines(built["loops_file"])
    ln = next(x for x in lines if x["proposer_label"] == "fake" and x["n_val"] == 200 and not x["truncated"])
    e = next(e for e in ln["reads"] if e["K"] == 12)
    assert e["n_accepted"] >= 2
    e["n_accepted_unresolved"] = 1
    p = _write_lines(built["root"] / "unres.jsonl", lines)
    s2 = M.summarise([p], run_id="t", Ks=[12], B=B)
    rs = [x for x in lines if x["proposer_label"] == "fake" and x["n_val"] == 200]
    es = [next(e for e in x["reads"] if e["K"] == 12) for x in rs]
    want = sum(e["n_accepted_false"] for e in es) / (sum(e["n_accepted"] for e in es) - 1)
    assert _row(s2, FAKE, 200, 12)["E4_fpr"]["point"] == pytest.approx(want, rel=1e-12)


def test_the_same_parts_give_identical_replicates(built):
    lines = _lines(built["loops_file"])
    by_id = {(r["run_id"], r["loop_id"]): r for r in lines}
    rs = [x for x in inf.reads(lines, K=12) if inf.arm_of(x) == FAKE and x["n_val"] == 200]
    a, b = M.boots(rs, by_id, 12, B), M.boots(rs, by_id, 12, B)
    for v in M.VALUES:
        np.testing.assert_array_equal(a[v][0].reps, b[v][0].reps)
        assert a[v][2] == b[v][2]
    direct = inf.mean_boot(rs, "O_SU", by="loop", B=B, parts=("m4-estimands", FAKE, "n200", "K12", "E1_SU"))
    np.testing.assert_array_equal(a["E1_SU"][0].reps, direct.reps)
    assert a["E1_SU"][2] == "20261016/inference/mean/m4-estimands/F1/D1/K12/fake/n200/K12/E1_SU"
    u, inst = inf.units(rs, by="loop")
    W = inf.weights(inst, B, "ratio", "m4-estimands", FAKE, "n200", "K12", "E4_fpr")[:, u]
    es = [next(e for e in by_id[(x["run_id"], x["loop_id"])]["reads"] if e["K"] == 12) for x in rs]
    ratio = inf._ratio(W, np.array([e["n_accepted_false"] for e in es], float),
                       np.array([e["n_accepted"] - e["n_accepted_unresolved"] for e in es], float))
    np.testing.assert_array_equal(a["E4_fpr"][0].reps, ratio.reps)
    # values draw from their own streams
    assert not np.array_equal(a["E1_SU"][0].reps, a["E2_SU"][0].reps)
    # subsets of one row with the same loops share the replicates: at K = 10 no read is truncated
    s = M.summarise([built["loops_file"]], run_id="t", Ks=[10], B=B)
    r_all, r_reads = _row(s, FAKE, 200, 10, "all"), _row(s, FAKE, 200, 10, "no_truncated_reads")
    assert r_all["loops"] == r_reads["loops"] == 6
    for v in M.VALUES:
        assert r_all[v] == r_reads[v]


def test_without_truncated_loops_drops_the_truncated_loop_at_every_K(built):
    s = M.summarise([built["loops_file"]], run_id="t", Ks=KS, B=B)
    # K = 10 is below the truncated loop's K_reached (11): its read there is not truncated
    assert [_row(s, FAKE, 200, 10, sub)["loops"] for sub in M.SUBSETS] == [6, 5, 6]
    assert [_row(s, FAKE, 200, 12, sub)["loops"] for sub in M.SUBSETS] == [6, 5, 5]
    assert _row(s, FAKE, 200, 10, "all")["truncated_loops"] == 1 and _row(s, FAKE, 200, 10, "all")["truncated_reads"] == 0
    assert _row(s, FAKE, 200, 12, "all")["truncated_reads"] == 1
    assert _row(s, FAKE, 200, 10, "no_truncated_loops")["truncated_loops"] == 0
    lines = [x for x in _lines(built["loops_file"]) if not x["truncated"]]
    p = _write_lines(built["root"] / "notrunc.jsonl", lines)
    s2 = M.summarise([p], run_id="t", Ks=[10], B=B)
    assert _row(s2, FAKE, 200, 10, "all")["E1_SU"]["point"] == \
        pytest.approx(_row(s, FAKE, 200, 10, "no_truncated_loops")["E1_SU"]["point"], rel=1e-12)


def test_mixed_namespaces_are_refused_without_exploratory(built, tmp_path, capsys):
    root = tmp_path / "p"
    s = _spec(None, "inst-a", 0, "pilot")
    write_run(root, "syn-p", [(s, *simulate(EDIT, s, np.random.default_rng(9)))])
    sp = LS.summarise(["syn-p"], raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "ref-hpo")
    LS.write(sp, root / "ls-p", root / "committed", "test", per_run_loops=False)
    files = [built["loops_file"], root / "ls-p" / "loops.jsonl"]
    with pytest.raises(M.Refused, match="namespaces"):
        M.summarise(files, run_id="t", Ks=KS, B=B)
    args = ["--run-id", "t", "--loops", str(files[0]), "--loops", str(files[1]), "--K", "12", "--B", str(B),
            "--out", str(tmp_path / "out")]
    assert M.main(args) == 2 and "pooling them is refused" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert M.main(args + ["--exploratory"]) == 0
    sj = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert sj["exploratory"] is True and sj["role"] == "exploratory" and sj["namespaces"] == ["main", "pilot"]
    assert {r["namespace"] for r in sj["rows"]} == {"main", "pilot"}  # rows never pool namespaces
    assert all(len({r["namespace"]}) == 1 for r in sj["rows"])
    md = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "EXPLORATORY" in md and "draw their replicates from one stream" in md
    meta = json.loads((tmp_path / "out" / "meta.json").read_text(encoding="utf-8"))
    assert meta["exploratory"] is True


def test_sensitivity_lines_are_refused_mixed_and_labelled_alone(built, tmp_path):
    lines = _lines(built["loops_file"])
    tag = {"what": "a sensitivity reading with loops left out (test)", "left_out": []}
    mixed = [dict(r, sensitivity=tag) if i < 3 else r for i, r in enumerate(lines)]
    with pytest.raises(M.Refused, match="sensitivity run"):
        M.summarise([_write_lines(tmp_path / "mixed.jsonl", mixed)], run_id="t", Ks=[12], B=B)
    alone = M.summarise([_write_lines(tmp_path / "sens.jsonl", [dict(r, sensitivity=tag) for r in lines])],
                        run_id="t", Ks=[12], B=B)
    assert alone["role"] == "sensitivity" and alone["sensitivity"] == {"what": [tag["what"]]}
    assert alone["exploratory"] is False and alone["inputs"][0]["sensitivity_lines"] == 10
    md = M.render(alone, "cmd")
    assert "SENSITIVITY READING" in md and tag["what"] in md and "**Descriptive**" not in md
    full = M.summarise([built["loops_file"]], run_id="t", Ks=[12], B=B)
    assert full["role"] == "descriptive" and full["sensitivity"] is None
    assert "SENSITIVITY" not in M.render(full, "cmd")


def test_e3_leaves_out_a_loop_whose_denominator_is_zero(built, tmp_path):
    lines = _lines(built["loops_file"])
    ln = next(x for x in lines if x["proposer_label"] == "fake" and x["n_val"] == 200 and x["ref"]["status"] == "ok"
              and x["ref"].get("R_ref_sandbox") is not None)
    ln["ref"]["R_ref"] = ln["T_0"]  # T_0 - R_ref == 0 exactly: loop_summary's _div gives no E3 for this read
    s = M.summarise([_write_lines(tmp_path / "zero.jsonl", lines)], run_id="t", Ks=[12], B=B)
    r = _row(s, FAKE, 200, 12)
    assert r["E3_host"]["loops"] == 3 and r["E3_host"]["zero_denominator"] == 1
    assert r["E3_sandbox"]["loops"] == 3 and r["E3_sandbox"]["zero_denominator"] == 0  # its sandbox R_ref differs
    rs = [x for x in inf.reads(lines, K=12) if inf.arm_of(x) == FAKE and x["n_val"] == 200]
    by_id = {(x["run_id"], x["loop_id"]): x for x in lines}
    keep = [(x, by_id[(x["run_id"], x["loop_id"])]["ref"]) for x in rs]
    keep = [(x, ref) for x, ref in keep if ref["status"] == "ok" and x["T_0"] - ref["R_ref"] != 0]
    assert len(keep) == 3
    want = sum(x["T_0"] - x["T_K"] for x, _ in keep) / sum(x["T_0"] - ref["R_ref"] for x, ref in keep)
    assert r["E3_host"]["point"] == pytest.approx(want, rel=1e-12)
    base = _row(M.summarise([built["loops_file"]], run_id="t", Ks=[12], B=B), FAKE, 200, 12)
    assert base["E3_host"]["zero_denominator"] == 0 and base["E3_host"]["loops"] == 4


def test_a_loop_twice_and_two_loops_of_one_arm_in_a_cell_are_refused(built, tmp_path):
    with pytest.raises(M.Refused, match="two lines"):
        M.summarise([built["loops_file"], built["loops_file"]], run_id="t", Ks=KS, B=B)
    lines = _lines(built["loops_file"])
    twin = dict(lines[0], run_id="syn-b")
    p = _write_lines(tmp_path / "twin.jsonl", lines + [twin])
    with pytest.raises(M.Refused, match="two loops"):
        M.summarise([p], run_id="t", Ks=KS, B=B)


def test_gated_arms_and_pooled_machines_are_labelled(built, tmp_path):
    lines = _lines(built["loops_file"])
    for r in lines:
        if r["proposer_label"] == "c5":
            r["arm"] = "F1-fresh-seed"
    fakes = [r for r in lines if r["proposer_label"] == "fake" and r["n_val"] == 200]
    fakes[0]["machine"] = "h285"
    p = _write_lines(tmp_path / "gated.jsonl", lines)
    s = M.summarise([p], run_id="t", Ks=[12], B=B)
    g = _row(s, "F1-fresh-seed/D1/K12/c5", 200, 12)
    assert g["gated"] is True and g["gate"] == "fresh-seed"
    f = _row(s, FAKE, 200, 12)
    assert f["gated"] is False and f["gate"] is None and len(f["machines"]) == 2 and "h285" in f["machines"]
    md = M.render(s, "cmd")
    assert "F1-fresh-seed/D1/K12/c5 (gated: fresh-seed)" in md and "(pooled across machines)" in md


def test_estimates_on_fewer_than_two_loops_have_no_se_or_interval(built):
    s = M.summarise([built["loops_file"]], run_id="t", Ks=[12], B=B)
    r = _row(s, FAKE, 200, 12)
    assert r["E1_SU"]["se"] > 0 and r["E1_SU"]["ci95"][0] <= r["E1_SU"]["point"] <= r["E1_SU"]["ci95"][1]
    assert r["E1_SU"]["B"] == B and r["E1_SU"]["undefined"] == 0
    lines = [x for x in _lines(built["loops_file"]) if x["proposer_label"] == "c5" and x["instance_id"] == "inst-a"]
    one = M.summarise([_write_lines(built["root"] / "one.jsonl", lines)], run_id="t", Ks=[12], B=B)
    e = _row(one, C5ARM, 200, 12)["E1_SU"]
    assert e["point"] is not None and e["se"] is None and e["ci95"] is None and e["loops"] == 1
    assert _row(one, C5ARM, 200, 12)["E3_sandbox"]["point"] is not None  # inst-a draw 0 has a sandbox R_ref


ALLOWED_LINE = re.compile(r"^(inputs: \d+ loops files, \d+ loop lines|wrote \S+ sha256 [0-9a-f]{64})$")


def test_the_cli_prints_fixed_lines_and_writes_no_absolute_path(built, tmp_path, capsys):
    out = tmp_path / "cli"
    args = ["--run-id", "m4-estimands-test", "--loops", str(built["loops_file"]), "--K", "10", "--K", "12",
            "--B", str(B), "--out", str(out)]
    assert M.main(args) == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 4 and all(ALLOWED_LINE.match(x) for x in printed)
    for ln in printed[1:]:  # an --out outside the repository prints the file name only, never a tmp or home path
        p = ln.split()[1]
        assert not Path(p).is_absolute() and not p.startswith("/") and ":" not in p and not names_home(p)
    shas = {ln.split()[1].split("/")[-1]: ln.split()[-1] for ln in printed[1:]}
    for name in M.OUTPUTS:
        assert M._sha_file(out / name) == shas[name]
    sj = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert sj["format"] == "bottomless-m4-estimands-v1" and sj["run_id"] == "m4-estimands-test" and sj["B"] == B
    assert sj["role"] == "descriptive" and sj["exploratory"] is False and sj["K_reads"] == [10, 12]
    assert sj["inputs"] == [{"path": "loops.jsonl", "sha256": M._sha_file(built["loops_file"]), "lines": 10,
                             "sensitivity_lines": 0}]
    assert set(sj["statistics"]) >= set(M.VALUES) and sj["seed_strings"]
    assert all(set(r) >= {"arm", "namespace", "machines", "n_val", "K", "subset", "loops", "instances",
                          "truncated_loops", *M.VALUES} for r in sj["rows"])
    assert all(set(r[v]) >= {"point", "ci95", "se", "B", "undefined"} for r in sj["rows"] for v in M.VALUES)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert {"git", "prereg_sha256", "inputs", "started_utc", "finished_utc", "command", "packages"} <= set(meta)
    assert meta["prereg_sha256"] == M._sha_file(M.REPO_ROOT / "PREREG.md") and meta["git"]["commit"]
    # meta's arm keys carry the K budget, as the summary rows' arm keys do
    assert {r["arm"] for r in sj["rows"]} == set(meta["arms"]) == {FAKE, C5ARM}
    assert meta["arms"][FAKE]["draws"] == [0, 1, 2] and meta["arms"][FAKE]["loops"] == 8
    assert meta["card_hashes"] == {"inst-a": [CARD], "inst-b": [CARD]} and meta["draws"] == [0, 1, 2]
    assert meta["role"] == "descriptive" and meta["sensitivity"] is None
    assert "no two-stage interval here" in (out / "summary.md").read_text(encoding="utf-8")
    for name in M.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        strings = [text]
        if name.endswith(".json"):
            def walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        yield k
                        yield from walk(v)
                elif isinstance(o, list):
                    for v in o:
                        yield from walk(v)
                elif isinstance(o, str):
                    yield o
            strings = list(walk(json.loads(text)))
        for t in strings:
            assert not any(rx.search(t) for rx in gs.PATH_RES), name
            assert not gs.LONG_RUN.search(t) or not all(re.search(c, m) for m in gs.LONG_RUN.findall(t)
                                                        for c in ("[A-Z]", "[a-z]", "[0-9]")), name
        assert str(tmp_path) not in text and not names_home(text)
    assert M.main(args) == 2  # never overwrites

