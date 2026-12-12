"""analysis/m4_fig1.py (headline figure 1, M4 reading R30) on synthetic inputs only: a hand-made g3.json (its
descriptive.e1 block in analysis/g3_runner.py's shape), a k1 per-cell summary.json (analysis/k1_g0_summary.py's
fields) and an estimands summary (analysis/m4_estimands.py's format). The CSV holds exactly the input values (C1-acc
pooled by inverse variance by hand); C3 random takes g3.json at n = 200 and the estimands summary at 2,000 and 20,000;
a point no input holds is listed as missing; an exploratory estimands summary, an e1 block not computed and two rows
of one arm at one n are refused; the SVG parses and carries the caption; the CLI prints fixed lines only.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from analysis import g3_screen as gs
from analysis import m4_estimands as est
from analysis import m4_fig1 as F
from home_check import names_home

ARMS = {"luna": "F1/D1/K100/luna-flex", "c2": "F1/D1/K100/c2", "c3-tpe": "F1/D1/K100/c3t",
        "c3-random": "F1/D1/K100/c3r"}
NS = (200, 2000, 20000)


def _ev(point: float, lo: float, hi: float, B: int = 2000) -> dict:
    return {"point": point, "ci95": [lo, hi], "ci90": [lo + 0.01, hi - 0.01], "B": B, "undefined": 0,
            "undefined_share": 0.0, "undefined_rule": "against"}


def g3_fixture(**over) -> dict:
    arms = {ARMS["luna"]: {str(n): _ev(0.31 + i / 7, 0.11 + i / 7, 0.52 + i / 7) for i, n in enumerate(NS)},
            ARMS["c2"]: {str(n): _ev(0.02 - i / 13, -0.13 - i / 13, 0.17 - i / 13) for i, n in enumerate(NS)},
            ARMS["c3-tpe"]: {str(n): _ev(0.61 - i / 11, 0.41 - i / 11, 0.83 - i / 11) for i, n in enumerate(NS)},
            ARMS["c3-random"]: {"200": _ev(0.47, 0.29, 0.66)},
            "F1/D1/K100/c5": {str(n): _ev(0.9, 0.7, 1.1) for n in NS}}
    g = {"format": "bottomless-g3-results-v1", "run_id": "g3-test", "synthetic": False,
         "descriptive": {"e1": {"skipped": {}, "arms": arms}}}
    g.update(over)
    return g


def k1_fixture() -> list[dict]:
    out = []
    for i, inst in enumerate(("pool-000", "pool-001", "pool-002", "pool-003")):
        for j, n in enumerate(NS):
            out.append({"instance": inst, "family": "f", "n": n, "acc_mean": 5.4 + 0.07 * i - 0.03 * j,
                        "acc_se": 0.11 + 0.02 * i + 0.01 * j, "null_mean": 0.0, "null_se": 0.1})
    return out


def _row(arm, n, K=100, subset="all", point=0.0, ns="main"):
    e = {"point": point, "ci95": [point - 0.2, point + 0.25], "se": 0.11, "B": 2000, "undefined": 0, "loops": 120,
         "seed_string": "x"}
    return {"arm": arm, "namespace": ns, "machines": ["h285"], "n_val": n, "K": K, "subset": subset, "E1_SU": e}


def boot_fixture(**over) -> dict:
    rows = [_row(ARMS["c3-random"], 200, point=9.0),  # g3.json holds n = 200: this one is not used
            _row(ARMS["c3-random"], 2000, point=0.38), _row(ARMS["c3-random"], 20000, point=0.29),
            _row(ARMS["c3-random"], 2000, subset="no_truncated_loops", point=7.0),
            _row(ARMS["c3-random"], 2000, K=30, point=8.0), _row(ARMS["luna"], 2000, point=6.0)]
    b = {"format": "bottomless-m4-estimands-v1", "run_id": "boot-test", "exploratory": False, "rows": rows}
    b.update(over)
    return b


def _write(tmp_path, g3=None, k1=None, boot=None):
    paths = {}
    for name, obj in (("g3.json", g3 or g3_fixture()), ("k1.json", k1 or k1_fixture()),
                      ("boot.json", boot or boot_fixture())):
        p = tmp_path / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        paths[name] = p
    return paths


def _args(paths, out, run_id="m4-fig1-test"):
    return ["--run-id", run_id, "--g3", str(paths["g3.json"]), "--k1", str(paths["k1.json"]), "--boot",
            str(paths["boot.json"]), "--out", str(out)]


def _csv(path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


ALLOWED_LINE = re.compile(r"^(inputs: \d+ files|wrote \S+ sha256 [0-9a-f]{64})$")


def test_the_csv_equals_the_inputs(tmp_path, capsys):
    paths = _write(tmp_path)
    out = tmp_path / "out"
    assert F.main(_args(paths, out)) == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1 + len(F.OUTPUTS) and all(ALLOWED_LINE.match(x) for x in printed)
    for ln in printed[1:]:  # an --out outside the repository prints the file name only, never a tmp or home path
        p = ln.split()[1]
        assert not Path(p).is_absolute() and not p.startswith("/") and ":" not in p and not names_home(p)
    rows = _csv(out / "fig1_data.csv")
    got = {(r["series"], int(r["n_val"])): r for r in rows}
    assert len(rows) == len(got) == 15
    g3 = g3_fixture()["descriptive"]["e1"]["arms"]
    for sid in ("luna", "c2", "c3-tpe"):
        for n in NS:
            ev, r = g3[ARMS[sid]][str(n)], got[(sid, n)]
            assert float(r["point"]) == ev["point"] and [float(r["ci95_lo"]), float(r["ci95_hi"])] == ev["ci95"]
            assert r["source"] == "g3" and int(r["B"]) == 2000 and r["K"] == "100"
    r = got[("c3-random", 200)]
    assert (float(r["point"]), r["source"]) == (0.47, "g3")
    for n, want in ((2000, 0.38), (20000, 0.29)):
        r = got[("c3-random", n)]
        assert float(r["point"]) == want and r["source"] == "m4-estimands" and float(r["se"]) == 0.11
        assert [float(r["ci95_lo"]), float(r["ci95_hi"])] == [want - 0.2, want + 0.25] and r["machines"] == "h285"
    for n in NS:  # C1-acc: inverse-variance pool over the cells at n, by hand
        cells = [c for c in k1_fixture() if c["n"] == n]
        w = [1 / c["acc_se"] ** 2 for c in cells]
        pooled = sum(wi * c["acc_mean"] for wi, c in zip(w, cells)) / sum(w)
        se = 1 / math.sqrt(sum(w))
        r = got[("c1-acc", n)]
        assert float(r["point"]) == pytest.approx(pooled, rel=1e-14) and float(r["se"]) == pytest.approx(se, rel=1e-14)
        assert float(r["ci95_lo"]) == pytest.approx(pooled - 1.959963984540054 * se, rel=1e-14)
        assert r["source"] == "k1" and r["K"] == "" and r["B"] == ""
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["format"] == "bottomless-m4-fig1-v1" and s["missing"] == [] and s["caption"] == F.CAPTION
    assert [{k: p[k] for k in ("series", "n_val", "point")} for p in s["points"]] == \
        [{"series": r["series"], "n_val": int(r["n_val"]), "point": float(r["point"])} for r in rows]
    assert s["role"] == "descriptive" and "Claude's choice" in s["statistics"]["k1"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert [i["path"] for i in meta["inputs"]] == ["g3.json", "k1.json", "boot.json"]
    assert meta["inputs"][0]["sha256"] == est._sha_file(paths["g3.json"]) and meta["caption"] == F.CAPTION
    assert meta["outputs"]["fig1.svg"] == est._sha_file(out / "fig1.svg")
    for name in F.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text
        if name.endswith(".json"):
            strings = []

            def walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        strings.append(k)
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
                elif isinstance(o, str):
                    strings.append(o)
            walk(json.loads(text))
        else:
            strings = [text]
        assert not any(rx.search(t) for rx in gs.PATH_RES for t in strings), name
    assert F.main(_args(paths, out)) == 2  # never overwrites


def test_the_svg_parses_and_carries_the_caption_and_every_series(tmp_path):
    paths = _write(tmp_path)
    assert F.main(_args(paths, tmp_path / "out")) == 0
    text = (tmp_path / "out" / "fig1.svg").read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.tag.endswith("svg")
    texts = [t.text or "" for t in root.iter() if t.tag.endswith("text")]
    assert F.CAPTION in texts
    for _, label, _ in F.SERIES:
        assert label in texts
    titles = [t.text or "" for t in root.iter() if t.tag.endswith("title")]
    assert sum("n = 2,000" in t for t in titles) == 5  # one hover title per point
    assert "SYNTHETIC" not in text


def test_a_point_no_input_holds_is_missing_never_imputed(tmp_path):
    g3 = g3_fixture()
    del g3["descriptive"]["e1"]["arms"][ARMS["c2"]]["20000"]
    boot = boot_fixture(rows=[r for r in boot_fixture()["rows"] if r["n_val"] != 20000])
    paths = _write(tmp_path, g3=g3, boot=boot)
    assert F.main(_args(paths, tmp_path / "out")) == 0
    s = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert s["missing"] == [{"series": "c2", "n_val": 20000}, {"series": "c3-random", "n_val": 20000}]
    assert len(_csv(tmp_path / "out" / "fig1_data.csv")) == 13
    assert "c2 at n = 20,000" in (tmp_path / "out" / "fig1.svg").read_text(encoding="utf-8")


@pytest.mark.parametrize("what", ["exploratory", "sensitivity", "not-computed", "two-rows", "format", "k1-se"])
def test_bad_inputs_are_refused(tmp_path, capsys, what):
    g3, k1, boot = g3_fixture(), k1_fixture(), boot_fixture()
    if what == "exploratory":
        boot["exploratory"] = True
    elif what == "sensitivity":
        boot.update(role="sensitivity", sensitivity={"what": ["loops left out (test)"]})
    elif what == "not-computed":
        g3["descriptive"]["e1"] = {"computed": False, "refused": "ValueError"}
    elif what == "two-rows":
        boot["rows"].append(_row(ARMS["c3-random"], 2000, point=0.5, ns="real"))
    elif what == "format":
        g3["format"] = "something-else"
    else:
        k1[0]["acc_se"] = 0.0
    paths = _write(tmp_path, g3=g3, k1=k1, boot=boot)
    assert F.main(_args(paths, tmp_path / "out")) == 2
    assert capsys.readouterr().err.startswith("refused: ")
    assert not (tmp_path / "out").exists()


def test_a_synthetic_g3_is_labelled(tmp_path):
    paths = _write(tmp_path, g3=g3_fixture(synthetic=True))
    assert F.main(_args(paths, tmp_path / "out")) == 0
    assert "SYNTHETIC" in (tmp_path / "out" / "fig1.svg").read_text(encoding="utf-8")
    assert "SYNTHETIC" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["g3_synthetic"] is True


def test_nice_ticks_cover_the_range():
    t = F.nice_ticks(-0.31, 5.87)
    assert t[0] <= -0.31 and t[-1] >= 5.87 and 0.0 in t and len(t) <= 9
