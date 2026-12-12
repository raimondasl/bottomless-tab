"""M3's committed session lists (analysis/m3_sessions.py; the M3 runbook, docs/m3-runbook.md, section 4): each block's
lists, read as the runner reads an --only-file list, are its config's loops in the config's own order, cut into
slices of at most the block's size, each at most CAP_GB by the start check's own formula; the committed files are the
plan's, byte for byte."""

from __future__ import annotations

from analysis import m3_budget as mb
from analysis import m3_sessions as ms
from harness import config, runner


def test_the_committed_lists_are_the_plans():
    assert ms.check() == 0
    assert set(ms.files()) == set(ms.OUT.glob("*.txt"))


def test_each_blocks_lists_partition_its_config_in_order_within_size_and_cap():
    cfgs = mb.load_blocks()
    sizes = mb.all_sizes(*cfgs.values())
    p = ms.plan(cfgs)
    want_counts = {"m3-real-greedy": [120], "m3-online-confirmation": [48] * 5, "m3-real-online": [120],
                   "m3-second-proposer": [8] * 7 + [4]}
    for block, cfg in cfgs.items():
        files = [ms.OUT / f"{block}-s{k}.txt" for k in range(1, len(p[block]) + 1)]
        read = [config.read_selection(f) for f in files]
        assert [len(r) for r in read] == want_counts[block]
        assert [i for r in read for i in r] == [s.loop_id for s in cfg.loops]  # the config's own order, every loop
        for r, x in zip(read, p[block]):
            assert len(r) <= ms.SIZES[block] and r == x["ids"]
            assert [s.loop_id for s in cfg.select(r)] == r  # the runner's selection keeps the list's order
            gb = sum(runner.projected_bytes(s, s.max_attempts + 1, s.K, *mb.layout_of(s, sizes))
                     for s in cfg.select(r)) / mb.GB
            assert gb == x["gb"] <= ms.CAP_GB


def test_a_list_over_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(ms, "CAP_GB", 50.0)
    try:
        ms.plan()
    except ValueError as e:
        assert "m3-online-confirmation" in str(e) and "above 50 GB" in str(e)
    else:
        raise AssertionError("a list above the cap was not refused")
