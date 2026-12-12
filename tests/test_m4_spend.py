"""analysis/m4_spend.py: the recorded spend and paid-run CPU from a costs file (synthetic files only)."""

from __future__ import annotations

import json
import re

import pytest

from analysis import m4_spend as sp
from harness import llm

HEADER = ("timestamp_utc,run_id,milestone,experiment,arm,instance_id,n_val,draw,model_requested,model_returned,"
          "provider,service_tier,reasoning_effort,n_calls,input_tokens,cached_input_tokens,output_tokens,"
          "reasoning_tokens,cost_usd_list,cost_usd_billed_est,price_source_date,cpu_core_hours,git_commit,notes")


def line(ms, exp, req, ret, prov, calls, lst, billed, cpu):
    return f"2026-12-01T00:00:00Z,r,{ms},{exp},F1,i,200,0,{req},{ret},{prov},flex,medium,{calls},1,0,1,0,{lst},{billed},2026-10-01,{cpu},abc,"


ROWS = [
    line("M1", "m1-pilot", "gpt-6-luna", "gpt-6-luna", "openai", 10, "1.5", "1.2", "2.25"),   # list larger
    line("M1", "m1-pilot", "gpt-6-luna", "", "openai", 3, "0.5", "", "0.5"),                  # billed empty
    line("M2", "gate-judge", "claude-haiku-5-5", "claude-haiku-5-5", "anthropic", 7, "0.1", "0.4", ""),  # billed larger
    line("M4", "m4-sonnet", "claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic", 100, "2", "2", "10.4"),
    line("M4", "m4-sonnet", "claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic", 50, "1", "0.9", "3.1"),
]


def write(tmp_path, rows=ROWS, header=HEADER, name="costs.csv"):
    p = tmp_path / name
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(header + "\n" + "".join(r + "\n" for r in rows))
    return p


def test_totals_follow_the_larger_of_list_and_billed(tmp_path):
    rows = sp.parse(write(tmp_path).read_bytes())
    s = sp.summarise(rows)
    t = s["total"]
    assert t["rows"] == 5 and t["n_calls"] == 170
    assert t["usd"] == pytest.approx(1.5 + 0.5 + 0.4 + 2 + 1)
    assert t["cpu_core_hours"] == pytest.approx(2.25 + 0.5 + 10.4 + 3.1)
    assert t["cpu_core_hours_whole"] == 16
    assert t["usd"] == pytest.approx(llm.spent_usd(tmp_path / "costs.csv"))


def test_groups_by_milestone_and_experiment(tmp_path):
    s = sp.summarise(sp.parse(write(tmp_path).read_bytes()))
    bm = {r["milestone"]: r for r in s["by_milestone"]}
    assert set(bm) == {"M1", "M2", "M4"}
    assert bm["M1"]["usd"] == pytest.approx(2.0) and bm["M1"]["rows"] == 2 and bm["M1"]["n_calls"] == 13
    assert bm["M4"]["usd"] == pytest.approx(3.0) and bm["M4"]["cpu_core_hours"] == pytest.approx(13.5)
    be = {(r["milestone"], r["experiment"]): r for r in s["by_experiment"]}
    assert be[("M2", "gate-judge")]["usd"] == pytest.approx(0.4)
    assert sum(r["usd"] for r in s["by_experiment"]) == pytest.approx(s["total"]["usd"])
    for m in llm_milestones(tmp_path):
        assert bm[m]["usd"] == pytest.approx(llm.spent_usd(tmp_path / "costs.csv", milestone=m))


def llm_milestones(tmp_path):
    return ("M1", "M2", "M4")


def test_returned_strings(tmp_path):
    rows = ROWS + [line("M3", "m3-second-proposer", "zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash", "deepinfra", 1,
                        "0.1", "0.1", "0")]
    s = sp.summarise(sp.parse(write(tmp_path, rows).read_bytes()))
    m = {(x["provider"], x["model_requested"]): x for x in s["models"]}
    luna = m[("openai", "gpt-6-luna")]
    assert luna["rows"] == 2 and luna["returned"] == {"gpt-6-luna": 1} and luna["rows_without_returned"] == 1
    assert luna["returned_matches_requested"] is True
    assert m[("deepinfra", "zai-org/GLM-5.3")]["returned_matches_requested"] is False
    assert m[("anthropic", "claude-sonnet-5-5")]["returned"] == {"claude-sonnet-5-5": 2}


@pytest.mark.parametrize("mutate,msg", [
    (lambda h, r: (h.replace(",cpu_core_hours", ",cpu_hours"), r), "lacks the columns"),
    (lambda h, r: (h, []), "no rows"),
    (lambda h, r: (h, [r[0].replace(",1.5,", ",abc,")]), "not a number"),
    (lambda h, r: (h, [r[0].replace(",1.5,", ",-1.5,")]), "non-negative"),
    (lambda h, r: (h, [r[0].replace(",1.5,", ",nan,")]), "non-negative"),
    (lambda h, r: (h, [r[0].replace(",M1,", ",,")]), "no milestone"),
    (lambda h, r: (h, [r[0].replace(",10,1,0,1,0,", ",x,1,0,1,0,")]), "n_calls"),
])
def test_refusals(tmp_path, mutate, msg):
    h, r = mutate(HEADER, list(ROWS))
    with pytest.raises(sp.Refused, match=msg):
        sp.parse(write(tmp_path, r, h).read_bytes()) if msg in ("lacks the columns", "no rows", "no milestone") \
            else sp.summarise(sp.parse(write(tmp_path, r, h).read_bytes()))


def test_not_utf8(tmp_path):
    p = tmp_path / "costs.csv"
    p.write_bytes(HEADER.encode() + b"\n\xff\xfe\n")
    with pytest.raises(sp.Refused, match="UTF-8"):
        sp.parse(p.read_bytes())


def test_run_writes_three_files_and_refuses_a_second_time(tmp_path):
    costs = write(tmp_path)
    out = tmp_path / "out"
    res = sp.run("m4-spend-test", costs=costs, out=out, argv=["--run-id", "m4-spend-test"])
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json", "summary.md"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["total"]["usd"] == pytest.approx(5.4)
    assert meta["spent_usd_check"] == pytest.approx(5.4)
    assert meta["inputs"][0]["rows"] == 5
    for name in ("meta.json", "summary.json", "summary.md"):
        b = (out / name).read_bytes()
        assert b"\r\n" not in b
        t = b.decode("utf-8")
        assert not re.search(r"[A-Za-z]:[\\/]", t) and "Users" not in t
    assert len(res["written"]) == 3
    with pytest.raises(sp.Refused, match="already holds"):
        sp.run("m4-spend-test", costs=costs, out=out)


def test_run_refuses_a_bad_id(tmp_path):
    with pytest.raises(sp.Refused, match="safe id"):
        sp.run("../x", costs=write(tmp_path), out=tmp_path / "o")


def test_cli_prints_no_absolute_path(tmp_path, capsys):
    costs = write(tmp_path)
    rc = sp.main(["--run-id", "m4-spend-cli", "--costs", str(costs), "--out", str(tmp_path / "o")])
    out = capsys.readouterr()
    assert rc == 0
    assert not re.search(r"[A-Za-z]:[\\/]", out.out + out.err) and "Users" not in out.out
    assert "read 5 rows" in out.out


def test_cli_refusal_exit_code(tmp_path, capsys):
    rc = sp.main(["--run-id", "m4-spend-cli", "--costs", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "o")])
    assert rc == 2
    assert "cannot be read" in capsys.readouterr().err
