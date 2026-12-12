"""analysis/m3_instances.py: the seeded draw of the 6 M3 instances (freeze list rows 23 and 34)."""

import builtins
import hashlib
import io
import json
from pathlib import Path

import pytest

from analysis import m3_instances as m3

REPO = Path(__file__).resolve().parent.parent
# Derived outside Python before the module first ran: sha256sum of "bottomless-m3-instances-v1|<id>", sorted.
EXPECTED = {"two_step": ["pool-004", "pool-002", "pool-006"], "one_step": ["pool-013", "pool-029", "pool-035"]}


def _admission(ids_by_climb: dict) -> dict:
    return {"run_id": "fake", "git_commit": "0" * 40,
            "admitted": [{"id": i, "family": "f", "climb_type": "c", "card_hash": "h", "measured_climb": s}
                         for s, ids in ids_by_climb.items() for i in ids]}


def test_the_seed_string_is_fixed_and_new():
    assert m3.SEED == "bottomless-m3-instances-v1"
    from gates import common, occam
    assert m3.SEED not in {common.LOOP_SAMPLE_SEED, common.TIMING_SAMPLE_SEED, occam.SUBSAMPLE_SEED}


def test_the_committed_strata_are_7_two_step_and_5_one_step():
    by = m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))
    assert by == {"two_step": ["pool-000", "pool-002", "pool-004", "pool-006", "pool-008", "pool-009", "pool-010"],
                  "one_step": ["pool-003", "pool-007", "pool-013", "pool-029", "pool-035"]}
    assert {s: len(v) for s, v in by.items()} == m3.EXPECTED_SIZES


def test_the_cards_agree_with_the_admission_record():
    """PREREG §5.1 cites the cards' meta.admission.measured_climb; the draw reads the admission record. They agree."""
    adm = json.loads(m3.SOURCE.read_text(encoding="utf-8"))["admitted"]
    cards = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (REPO / "instances").glob("pool-*.json")}
    assert set(cards) == {a["id"] for a in adm}
    for a in adm:
        assert cards[a["id"]]["meta"]["admission"]["measured_climb"] == a["measured_climb"]
        rule = "two_step" if cards[a["id"]]["meta"]["admission"]["max_single_family_closure"] <= 0.8 else "one_step"
        assert rule == a["measured_climb"]


def test_the_draw_on_the_committed_strata():
    assert m3.draw(m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))) == EXPECTED


def test_a_second_implementation_agrees():
    by = m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))
    for s, ids in by.items():
        h = {i: hashlib.sha256(f"bottomless-m3-instances-v1|{i}".encode()).hexdigest() for i in ids}
        assert sorted(ids, key=h.__getitem__)[:3] == m3.draw(by)[s]


def test_the_draw_is_deterministic_and_ignores_the_listed_order():
    by = {"two_step": [f"t{i}" for i in range(7)], "one_step": [f"o{i}" for i in range(5)]}
    first = m3.draw(by)
    assert m3.draw(by) == first
    assert m3.draw({s: list(reversed(v)) for s, v in reversed(list(by.items()))}) == first
    assert m3.strata(_admission({s: list(reversed(v)) for s, v in by.items()})) == \
        {s: sorted(v) for s, v in by.items()}
    assert m3.draw(by, seed="another-seed") != first  # the seed matters (for these ids)


def test_three_from_each_stratum_and_no_other():
    by = {"two_step": [f"t{i}" for i in range(7)], "one_step": [f"o{i}" for i in range(5)]}
    d = m3.draw(by)
    for s in by:
        assert len(d[s]) == 3 == len(set(d[s]))
        assert set(d[s]) <= set(by[s])


def test_a_stratum_with_fewer_than_three_is_refused():
    with pytest.raises(m3.Refused, match="one_step has 2"):
        m3.draw({"two_step": ["a", "b", "c"], "one_step": ["d", "e"]})
    with pytest.raises(m3.Refused, match="one_step has 0"):
        m3.draw(m3.strata(_admission({"two_step": ["a", "b", "c"]})))


def test_a_bad_admission_record_is_refused():
    with pytest.raises(m3.Refused, match="listed twice"):
        m3.strata(_admission({"two_step": ["a", "a"]}))
    with pytest.raises(m3.Refused, match="measured_climb"):
        m3.strata(_admission({"two_steps": ["a"]}))
    with pytest.raises(m3.Refused, match="no admitted"):
        m3.strata({"admitted": []})


def test_main_refuses_strata_other_than_7_and_5(tmp_path, monkeypatch):
    src = tmp_path / "meta.json"
    src.write_text(json.dumps(_admission({"two_step": [f"t{i}" for i in range(6)],
                                          "one_step": [f"o{i}" for i in range(6)]})), encoding="utf-8")
    monkeypatch.setattr(m3, "SOURCE", src)
    monkeypatch.setattr(m3, "OUT", tmp_path / "out")
    monkeypatch.setattr(m3, "_git", lambda: {"git_commit": "x" * 40, "git_dirty": False})
    with pytest.raises(m3.Refused, match="not the freeze list"):
        m3.main(["--run-id", "r"])
    assert not (tmp_path / "out").exists()


def test_main_reads_only_the_admission_record(tmp_path, monkeypatch):
    """Every file main opens: the source, and its own two outputs. The draw follows the source alone."""
    opened = []
    real_open = builtins.open

    def spy(file, mode="r", *a, **k):
        opened.append((Path(file).resolve(), mode))
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(m3, "OUT", tmp_path / "out")
    monkeypatch.setattr(m3, "_git", lambda: {"git_commit": "x" * 40, "git_dirty": False})
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    assert m3.main(["--run-id", "r"]) == 0
    monkeypatch.undo()
    reads = {p for p, mode in opened if "r" in mode}
    writes = {p for p, mode in opened if "w" in mode}
    assert reads == {m3.SOURCE.resolve()}
    assert writes == {(tmp_path / "out" / "r" / f).resolve() for f in ("summary.md", "meta.json")}

    meta = json.loads((tmp_path / "out" / "r" / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed_string"] == m3.SEED
    assert meta["drawn"] == EXPECTED
    assert meta["instances"] == EXPECTED["two_step"] + EXPECTED["one_step"]
    assert meta["source"] == "results/admission/admission-20261002/meta.json"
    assert meta["source_sha256"] == hashlib.sha256(m3.SOURCE.read_bytes()).hexdigest()
    assert meta["git_commit"] == "x" * 40 and meta["inputs"] == [meta["source"]]
    assert meta["worked_example"] == {"preimage": "bottomless-m3-instances-v1|pool-004",
                                      "sha256": hashlib.sha256(b"bottomless-m3-instances-v1|pool-004").hexdigest()}
    assert meta["if_descoping_step_5"]["instances"] == ["pool-004", "pool-002", "pool-013", "pool-029"]
    assert meta["if_descoping_step_5"]["loops"] == 40
    summary = (tmp_path / "out" / "r" / "summary.md").read_text(encoding="utf-8")
    assert "bottomless-m3-instances-v1" in summary
    for i in meta["instances"]:
        assert f"| {i} |" in summary


def test_an_existing_run_id_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(m3, "OUT", tmp_path / "out")
    monkeypatch.setattr(m3, "_git", lambda: {"git_commit": "x" * 40, "git_dirty": False})
    assert m3.main(["--run-id", "r"]) == 0
    before = {p.name: p.read_bytes() for p in (tmp_path / "out" / "r").iterdir()}
    with pytest.raises(m3.Refused, match="exists"):
        m3.main(["--run-id", "r"])
    assert {p.name: p.read_bytes() for p in (tmp_path / "out" / "r").iterdir()} == before
    (tmp_path / "out" / "empty").mkdir()
    with pytest.raises(m3.Refused, match="exists"):
        m3.main(["--run-id", "empty"])


def test_the_preimage_is_seed_bar_id_with_no_spaces():
    """The record spells the key out because a reading with spaces round the bar draws a different set."""
    assert m3.rank(m3.SEED, "pool-004") == hashlib.sha256(b"bottomless-m3-instances-v1|pool-004").hexdigest()
    assert m3.rank(m3.SEED, "pool-004").startswith("3d9eeeb800da4c03")
    by = m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))
    spaced = {s: sorted(ids, key=lambda i: hashlib.sha256(f"{m3.SEED} | {i}".encode()).hexdigest())[:3]
              for s, ids in by.items()}
    assert spaced != EXPECTED
    assert '"|"' in m3.RULE and "no spaces" in m3.RULE


def test_descoping_step_5_keeps_the_first_two_of_each_stratum():
    by = m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))
    four = m3.draw(by, k=m3.DESCOPE_PER_STRATUM)
    assert four == {"two_step": ["pool-004", "pool-002"], "one_step": ["pool-013", "pool-029"]}
    assert all(four[s] == m3.draw(by)[s][:2] for s in by)  # a prefix of the 6, in the same order
    assert sum(len(v) for v in four.values()) * 2 * 5 == 40  # 4 instances × n in {200, 2k} × main draws 0-4
    syn = {"two_step": [f"t{i}" for i in range(7)], "one_step": [f"o{i}" for i in range(5)]}
    assert all(m3.draw(syn, k=2)[s] == m3.draw(syn)[s][:2] for s in syn)


def test_the_committed_records_match_a_fresh_draw():
    records = sorted((REPO / "results" / "m3-instances").glob("*/meta.json"))
    assert records, "no committed m3-instances record"
    raw = m3.SOURCE.read_bytes()
    by = m3.strata(json.loads(raw.decode("utf-8")))
    for p in records:
        meta = json.loads(p.read_text(encoding="utf-8"))
        assert meta["seed_string"] == m3.SEED and meta["rule"] == m3.RULE
        assert meta["source"] == "results/admission/admission-20261002/meta.json"
        assert meta["source_sha256"] == hashlib.sha256(raw).hexdigest()  # the source has not changed since
        assert meta["strata"] == by
        assert meta["drawn"] == m3.draw(by) == EXPECTED
        assert meta["instances"] == [i for s in m3.STRATA for i in m3.draw(by)[s]]
        assert meta["if_descoping_step_5"]["drawn"] == m3.draw(by, k=m3.DESCOPE_PER_STRATUM)
        ex = meta["worked_example"]
        assert hashlib.sha256(ex["preimage"].encode("utf-8")).hexdigest() == ex["sha256"]
        assert meta["git_dirty"] is False


def test_main_follows_the_source_it_is_given(tmp_path, monkeypatch):
    by = {"two_step": [f"t{i}" for i in range(7)], "one_step": [f"o{i}" for i in range(5)]}
    src = tmp_path / "meta.json"
    src.write_text(json.dumps(_admission(by)), encoding="utf-8")
    monkeypatch.setattr(m3, "SOURCE", src)
    monkeypatch.setattr(m3, "OUT", tmp_path / "out")
    monkeypatch.setattr(m3, "_git", lambda: {"git_commit": "x" * 40, "git_dirty": False})
    assert m3.main(["--run-id", "r"]) == 0
    meta = json.loads((tmp_path / "out" / "r" / "meta.json").read_text(encoding="utf-8"))
    assert meta["drawn"] == m3.draw(by)
    assert meta["source"] == str(src)
