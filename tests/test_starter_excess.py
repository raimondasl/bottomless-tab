"""analysis/starter_excess.py (PREREG freeze list row 79): Pearson's r of E1 and the starter's V excess over the
n = 200 loops, the mean x over cells, the raw-record check against fake raw folders, the refusal when the arms of a
cell disagree on x, and the files written. Synthetic loops.jsonl lines only."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from analysis import starter_excess as se

SIG = 0.5


def _line(iid, d, n, label, x, e1, run="syn"):
    su = SIG / math.sqrt(n)
    T0, tg = 0.4, 0.01
    V0 = T0 + x * su
    VK = V0 - (e1 * su + tg)
    return {"run_id": run, "loop_id": f"{iid}-d{d}-n{n}-{label}", "namespace": "pilot", "instance_id": iid,
            "draw": d, "n_val": n, "arm": "F1", "proposer_label": label, "index0_kind": "starter", "done": True,
            "sigma0_ll": SIG, "V_0": V0, "T_0": T0,
            "reads": [{"K": 100, "V_K": VK, "T_K": T0 - tg, "truncated": False}]}


def _lines(seed=1):
    rng = np.random.default_rng(seed)
    out, xs, es = [], [], []
    for i in range(4):
        for d in range(2):
            x = float(rng.normal())
            for label in ("luna", "c3r", "c3t", "c5"):
                e = 0.5 + 0.6 * x + float(rng.normal())
                out.append(_line(f"pool-{i}", d, 200, label, x, e))
                xs.append(x)
                es.append(e)
            out.append(_line(f"pool-{i}", d, 2000, "luna", x, 9.0))  # another n: not read
    return out, np.array(xs), np.array(es)


def test_correlation_and_cells():
    lines, xs, es = _lines()
    rep, rs = se.analyse(lines, B=300)
    assert rep["loops"] == 32 and rep["cells"] == 8 and rep["instances"] == 4
    assert rep["r"] == pytest.approx(np.corrcoef(xs, es)[0, 1])
    assert rep["mean_x_over_cells"] == pytest.approx(xs[::4].mean())
    assert rep["per_arm"] == {"c3r": 8, "c3t": 8, "c5": 8, "luna": 8}
    lo, hi = rep["r_ci95"]
    assert lo < rep["r"] < hi
    c = rep["cells_table"][0]
    assert set(c["E1"]) == {"luna", "c3r", "c3t", "c5"}


def test_weighted_pearson_is_pearson_with_unit_weights():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=20), rng.normal(size=20)
    W = np.ones((3, 20))
    W[1, :5] = 2.0
    r = se.pearson(x, y, W)
    assert r[0] == pytest.approx(np.corrcoef(x, y)[0, 1])
    xx, yy = np.concatenate([x, x[:5]]), np.concatenate([y, y[:5]])
    assert r[1] == pytest.approx(np.corrcoef(xx, yy)[0, 1])


def test_arms_must_share_x_in_a_cell():
    lines, _, _ = _lines()
    lines[0] = _line("pool-0", 0, 200, "luna", 3.0, 0.1)
    with pytest.raises(SystemExit):
        se.analyse(lines, B=10)


def test_raw_check_and_outputs(tmp_path):
    lines, _, _ = _lines()
    loops = tmp_path / "loops.jsonl"
    loops.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    raw = tmp_path / "raw"
    for x in lines:
        d = raw / x["run_id"] / "loops" / x["loop_id"]
        d.mkdir(parents=True)
        rec0 = {"a": 0, "V_ll": x["V_0"], "T_ll": x["T_0"]}
        (d / "proposals.jsonl").write_text(json.dumps(rec0) + "\n" + json.dumps({"a": 1, "V_ll": 9.9}) + "\n",
                                           encoding="utf-8")
        (d / "loop.json").write_text(json.dumps({"sigma0_ll": SIG}), encoding="utf-8")
    rep, rs = se.analyse(lines, B=10)
    rc = se.raw_check(rs, raw)
    assert rc["agree"] and rc["checked"] == 32
    first = raw / "syn" / "loops" / rs[0]["loop_id"] / "loop.json"
    first.write_text(json.dumps({"sigma0_ll": SIG + 1e-6}), encoding="utf-8")
    bad = se.raw_check(rs, raw)
    assert not bad["agree"] and bad["max_abs_diff"] == pytest.approx(1e-6)
    out = tmp_path / "out"
    se.main(["--run-id", "t", "--loops", str(loops), "--raw-root", str(raw), "--out", str(out)])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["result"]["loops"] == 32 and meta["raw_check"]["checked"] == 32
    assert str(raw) not in json.dumps(meta)
    assert "Pearson's r(E1, x)" in (out / "summary.md").read_text(encoding="utf-8")
