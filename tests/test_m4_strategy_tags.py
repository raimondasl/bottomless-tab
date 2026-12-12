"""analysis/m4_strategy_tags.py: the strategy tags' shares (option A), on synthetic tag runs, packs and loop records."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

import pytest

from analysis import m4_strategy_tags as mt
from analysis import strategy_tag as st

SRC_A, SRC_B = "src-a", "src-b"
# per loop: attempts with code, reply failures, n, the units (attempt -> primary tag, or None for a parse failure),
# the records' accept flags (attempt -> accepted) and k per attempt (k counts valid attempts)
LOOPS = {
    SRC_A: [
        {"loop_id": "a-l1", "n": 200, "attempts": [1, 2, 3, 4], "rf": 1,
         "prim": {1: 3, 2: 5, 3: None, 4: 3}, "acc": {1: True, 2: False, 3: False, 4: True}},
        {"loop_id": "a-l2", "n": 2000, "attempts": [1, 3], "rf": 2,
         "prim": {1: 12, 3: 5}, "acc": {1: False, 2: False, 3: True}},
    ],
    SRC_B: [
        {"loop_id": "b-l1", "n": 2000, "attempts": [1, 2], "rf": 0,
         "prim": {1: 1, 2: 1}, "acc": {1: True, 2: False}},
    ],
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    b = (json.dumps(obj) + "\n").encode("utf-8")
    p.write_bytes(b)
    return sha(b)


def build(tmp_path, *, raw_for=(SRC_A, SRC_B), loops=LOOPS, units_drop=(), bad_primary=None):
    man_paths, ident = {}, []
    for src, ls_ in loops.items():
        m = {"source_run": src, "loops": [{"loop_id": e["loop_id"], "attempts": e["attempts"],
                                           "reply_failures": e["rf"], "n_val": e["n"]} for e in ls_]}
        p = tmp_path / "packs" / f"strategy-tag-{src}.manifest.json"
        ident.append({"source_run": src, "manifest_sha256": write_json(p, m)})
        man_paths[src] = p
    tag_root = tmp_path / "tag"
    write_json(tag_root / "run1" / "meta.json", {"params": {"packs": ident}})
    lines = []
    for src, ls_ in loops.items():
        for e in ls_:
            for a, p in e["prim"].items():
                u = f"t/{src}/{e['loop_id']}/a{a:04d}"
                if u in units_drop:
                    continue
                if p is None:
                    lines.append({"unit": u, "parse": "no primary", "primary": None, "tags": []})
                else:
                    lines.append({"unit": u, "parse": "ok", "primary": bad_primary if bad_primary is not None and
                                  u == bad_primary_unit(loops) else p, "tags": [p]})
    (tag_root / "run1" / "units.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    raw = tmp_path / "raw"
    for src in raw_for:
        for e in loops[src]:
            recs = [{"a": 0, "k": 0, "accepted": True}]
            k = 0
            for a in sorted(e["acc"]):
                k += 1
                recs.append({"a": a, "k": k, "accepted": e["acc"][a]})
            d = raw / src / "loops" / e["loop_id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return man_paths, tag_root, raw


def bad_primary_unit(loops):
    e = loops[SRC_A][0]
    return f"t/{SRC_A}/{e['loop_id']}/a0001"


def expected(src, loops=LOOPS):
    prim, acc, nf, af, nacc = Counter(), Counter(), 0, 0, 0
    for e in loops[src]:
        for a in e["attempts"]:
            p = e["prim"][a]
            if p is None:
                nf += 1
            else:
                prim[p] += 1
            if e["acc"].get(a):
                nacc += 1
                if p is None:
                    af += 1
                else:
                    acc[p] += 1
    return prim, acc, nf, af, nacc


def go(tmp_path, man_paths, tag_root, raw, srcs=(SRC_A, SRC_B), **kw):
    out = tmp_path / "out"
    mt.read("t-run", [man_paths[s] for s in srcs], tag_run="run1", tag_root=tag_root, raw_root=raw, out=out, **kw)
    return json.loads((out / "summary.json").read_text(encoding="utf-8")), out


def test_shares_both_breakdowns(tmp_path):
    s, out = go(tmp_path, *build(tmp_path))
    for b in s["runs"]:
        prim, acc, nf, af, nacc = expected(b["source_run"])
        parsed = sum(prim.values())
        assert b["parsed"] == parsed and b["parse_failures"] == nf
        assert b["attempts_tagged"] == parsed + nf
        assert b["reply_failures_left_out"] == sum(e["rf"] for e in LOOPS[b["source_run"]])
        for t in range(1, 13):
            assert b["all_attempts"]["counts"][str(t)] == prim.get(t, 0)
            assert b["all_attempts"]["shares"][str(t)] == pytest.approx(prim.get(t, 0) / parsed)
        a = b["accepted"]
        assert a["edits"] == nacc and a["parse_failures"] == af and a["parsed"] == nacc - af
        for t in range(1, 13):
            assert a["counts"][str(t)] == acc.get(t, 0)
        assert sum(a["shares"][str(t)] for t in range(1, 13)) == pytest.approx(1.0)
    # src-a: accepted = a-l1's 1 and 4 (tag 3 twice) and a-l2's 3 (tag 5); attempt 2 of a-l2 is a reply failure
    a = next(b for b in s["runs"] if b["source_run"] == SRC_A)["accepted"]
    assert a["counts"]["3"] == 2 and a["counts"]["5"] == 1 and a["edits"] == 3
    assert next(b for b in s["runs"] if b["source_run"] == SRC_A)["loops_by_n"] == {"200": 1, "2000": 1}


def test_accepted_read_respects_K():
    recs = [{"a": 0, "k": 0, "accepted": True}, {"a": 1, "k": 100, "accepted": True}, {"a": 2, "k": 101,
                                                                                         "accepted": True}]
    assert mt.accepted_from_records(recs, 100) == [1]
    assert mt.accepted_from_records(recs[:2], 100) == [1]


def test_without_records_accepted_not_computed(tmp_path):
    m, t, raw = build(tmp_path, raw_for=(SRC_A,))
    s, out = go(tmp_path, m, t, raw)
    b = next(b for b in s["runs"] if b["source_run"] == SRC_B)
    assert b["accepted"] is None and b["accepted_source"] is None
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "not computed on this machine" in md
    rows = [l for l in md.splitlines() if l.startswith("| 1. ")]
    assert rows and all(l.count("|") == 6 for l in rows)  # five cells in every table row


def test_accepted_file_round_trip(tmp_path):
    m, t, raw = build(tmp_path)
    acc_file = tmp_path / "xfer" / "acc-b.json"
    res = mt.extract_accepted(m[SRC_B], acc_file, raw_root=raw)
    assert res["loops"] == 1 and res["edits"] == 1
    body = json.loads(acc_file.read_text(encoding="utf-8"))
    assert body["loops"] == {"b-l1": [1]} and "V" not in json.dumps(body["loops"])
    # the reading machine has src-b's pack and tags but not its records
    m2, t2, raw2 = build(tmp_path / "n100", raw_for=(SRC_A,))
    s, _ = go(tmp_path / "n100", m2, t2, raw2, accepted_files=[acc_file])
    b = next(b for b in s["runs"] if b["source_run"] == SRC_B)
    assert b["accepted"]["edits"] == 1 and b["accepted"]["counts"]["1"] == 1
    assert b["accepted_source"].startswith("accepted file acc-b.json")


def test_accepted_file_refusals(tmp_path):
    m, t, raw = build(tmp_path)
    acc_file = tmp_path / "xfer" / "acc-b.json"
    mt.extract_accepted(m[SRC_B], acc_file, raw_root=raw)
    with pytest.raises(mt.Refused, match="out file exists"):
        mt.extract_accepted(m[SRC_B], acc_file, raw_root=raw)
    # records here and a file too
    with pytest.raises(mt.Refused, match="raw records are here"):
        go(tmp_path, m, t, raw, accepted_files=[acc_file])
    # a file for a run with no manifest given
    m2, t2, raw2 = build(tmp_path / "x2", raw_for=(SRC_A,))
    with pytest.raises(mt.Refused, match="no manifest given"):
        go(tmp_path / "x2", m2, t2, raw2, srcs=(SRC_A,), accepted_files=[acc_file])
    # a file from another manifest
    d = json.loads(acc_file.read_text(encoding="utf-8"))
    d["manifest_sha256"] = "0" * 64
    other = tmp_path / "xfer" / "acc-other.json"
    other.write_text(json.dumps(d), encoding="utf-8")
    m3, t3, raw3 = build(tmp_path / "x3", raw_for=(SRC_A,))
    with pytest.raises(mt.Refused, match="another pack manifest"):
        go(tmp_path / "x3", m3, t3, raw3, accepted_files=[other])
    # not an accepted file
    bad = tmp_path / "xfer" / "bad.json"
    bad.write_text('{"format": "x"}', encoding="utf-8")
    with pytest.raises(mt.Refused, match="not an accepted-attempts file"):
        mt.read_accepted_file(bad)
    # no records at all for extract
    with pytest.raises(mt.Refused, match="not on this machine"):
        mt.extract_accepted(m[SRC_B], tmp_path / "xfer" / "n.json", raw_root=tmp_path / "nothing")


@pytest.mark.parametrize("case,msg", [
    ("missing_unit", "has no unit in the tag run"),
    ("bad_primary", "no primary tag in 1-12"),
    ("other_manifest", "not the one tag run run1 tagged"),
    ("accepted_unlisted", "accepted edit that the pack does not list"),
    ("missing_raw_loop", "has no raw proposals.jsonl here"),
    ("two_manifests", "two manifests for one source run"),
    ("bad_id", "safe id"),
])
def test_refusals(tmp_path, case, msg):
    kw = {}
    if case == "missing_unit":
        m, t, raw = build(tmp_path, units_drop=(f"t/{SRC_A}/a-l1/a0002",))
    elif case == "bad_primary":
        m, t, raw = build(tmp_path, bad_primary=13)
    else:
        m, t, raw = build(tmp_path)
    srcs = (SRC_A, SRC_B)
    if case == "other_manifest":
        d = json.loads(m[SRC_B].read_text(encoding="utf-8"))
        d["loops"][0]["reply_failures"] = 9
        m[SRC_B].write_text(json.dumps(d), encoding="utf-8")
    if case == "accepted_unlisted":  # a-l2's attempt 2 is a reply failure, not listed; make it accepted
        p = raw / SRC_A / "loops" / "a-l2" / "proposals.jsonl"
        p.write_text(p.read_text(encoding="utf-8").replace('"a": 2, "k": 2, "accepted": false',
                                                           '"a": 2, "k": 2, "accepted": true'), encoding="utf-8")
    if case == "missing_raw_loop":
        (raw / SRC_A / "loops" / "a-l2" / "proposals.jsonl").unlink()
    if case == "two_manifests":
        srcs = (SRC_A, SRC_A)
    if case == "bad_id":
        with pytest.raises(mt.Refused, match=msg):
            mt.read("../x", [m[SRC_A]], tag_run="run1", tag_root=t, raw_root=raw, out=tmp_path / "o")
        return
    with pytest.raises(mt.Refused, match=msg):
        go(tmp_path, m, t, raw, srcs=srcs, **kw)


def test_grid_cross_check(tmp_path, monkeypatch):
    m, t, raw = build(tmp_path)
    monkeypatch.setattr(mt, "GRID", SRC_A)
    monkeypatch.setattr(mt, "grid_counts", lambda path: {"a-l1": 2, "a-l2": 1})
    s, _ = go(tmp_path, m, t, raw)
    assert next(b for b in s["runs"] if b["source_run"] == SRC_A)["accepted"]["cross_checked_with_loops_jsonl"]
    monkeypatch.setattr(mt, "grid_counts", lambda path: {"a-l1": 2, "a-l2": 2})
    with pytest.raises(mt.Refused, match="differs from the committed loops.jsonl"):
        go(tmp_path / "again", *build(tmp_path / "again"))


def test_outputs_have_no_paths_and_refuse_overwrite(tmp_path):
    m, t, raw = build(tmp_path)
    s, out = go(tmp_path, m, t, raw)
    for name in mt.OUTPUTS:
        b = (out / name).read_bytes()
        assert b"\r\n" not in b
        txt = b.decode("utf-8")
        assert not re.search(r"[A-Za-z]:[\\/]", txt) and "Users" not in txt
    with pytest.raises(mt.Refused, match="already holds"):
        go(tmp_path, m, t, raw)
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert all(tag in md for tag in st.TAGS)


def test_cli_prints_no_tag_counts(tmp_path, capsys, monkeypatch):
    m, t, raw = build(tmp_path)
    real_read = mt.read

    def fake_read(run_id, manifests, **kw):
        return real_read(run_id, manifests, tag_run="run1", tag_root=t, raw_root=raw, out=tmp_path / "o",
                       accepted_files=kw.get("accepted_files", ()))
    monkeypatch.setattr(mt, "read", fake_read)
    rc = mt.main(["read", "--run-id", "cli-run", "--manifest", str(m[SRC_A]), "--manifest", str(m[SRC_B])])
    o = capsys.readouterr().out
    assert rc == 0
    assert "src-a: 2 loops, 6 attempts tagged, accepted edits read" in o
    assert not re.search(r"[A-Za-z]:[\\/]", o) and "Users" not in o
    assert "share" not in o and "primary" not in o


def _d2_lines(path, counts, run="src-b"):
    lines = [{"run_id": run, "loop_id": lid, "done": True,
              "reads": [{"K": 100, "incumbent": 1, "K_read": 100, "n_accepted": c, "n_accepted_false": 0,
                         "n_accepted_unresolved": 0}]} for lid, c in counts.items()]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


def test_d2_cross_check(tmp_path, monkeypatch):
    m, t, raw = build(tmp_path)
    monkeypatch.setattr(mt, "D2", SRC_B)
    ok = _d2_lines(tmp_path / "d2ok.jsonl", {"b-l1": 1})
    s, _ = go(tmp_path, m, t, raw, d2_loops=ok)
    assert next(b for b in s["runs"] if b["source_run"] == SRC_B)["accepted"]["cross_checked_with_loops_jsonl"]
    bad = _d2_lines(tmp_path / "d2bad.jsonl", {"b-l1": 2})
    with pytest.raises(mt.Refused, match="differs from the committed loops.jsonl"):
        go(tmp_path / "again", *build(tmp_path / "again"), d2_loops=bad)
    other = _d2_lines(tmp_path / "d2other.jsonl", {"b-l1": 1}, run="elsewhere")
    with pytest.raises(mt.Refused, match="a line of another run"):
        go(tmp_path / "third", *build(tmp_path / "third"), d2_loops=other)


def test_every_tagged_run_needs_a_manifest(tmp_path):
    m, t, raw = build(tmp_path)
    with pytest.raises(mt.Refused, match=r"no manifest given for the tagged source runs \['src-b'\]"):
        go(tmp_path, m, t, raw, srcs=(SRC_A,))


def test_real_d2_loops_file_reads():
    counts = mt.committed_counts(mt.D2_LOOPS, mt.D2)
    assert len(counts) == 40 and all(isinstance(v, int) and v >= 0 for v in counts.values())
