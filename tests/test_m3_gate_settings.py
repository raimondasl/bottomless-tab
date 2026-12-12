"""The real-data gate runs' settings files (harness/configs/gates/m3-real-*-settings.json; PREREG section 5.11; the
before-M3 amendment's entry 33, whose choices 1-4 the researcher approved on 2026-11-09).

Each file is M2's frozen settings for its gate (the judge's and Occam's committed files, which the freeze record pins;
the replays' defaults, whose hashes the record also pins) with exactly ``gates.common.REAL_SETTINGS[gate]`` applied, and
nothing else: the real loop sample's seed string, Occam at B in {0, 32} only with no subsample, and the paid gates'
calls booked to M3. A run names its settings and nothing is substituted (entry 33, choice 3), so every field is
written out, in the freeze record's canonical JSON.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from analysis.prereg_freeze_record import canonical
from bottomless.seeds import REPO_ROOT
from gates import common, judge, occam, replay

CFG = REPO_ROOT / "harness" / "configs" / "gates"
GATES = ("judge", "occam", *replay.GATES)


def _load(gate: str, obj: dict | None):
    if gate == "judge":
        return judge.settings_from_json(obj)
    if gate == "occam":
        return occam.settings_from_json(obj)
    return replay.settings_from_json(gate, obj)


def _m2(gate: str):
    """M2's settings for ``gate``: its committed file for the paid gates, the defaults for the replays."""
    if gate in ("judge", "occam"):
        return _load(gate, json.loads((CFG / f"m2-{gate}-settings.json").read_text(encoding="utf-8")))
    return _load(gate, None)


@pytest.mark.parametrize("gate", GATES)
def test_each_real_settings_file_is_m2s_with_only_the_real_settings_applied(gate):
    path = CFG / f"m3-real-{gate}-settings.json"
    raw = path.read_bytes()
    s = _load(gate, json.loads(raw.decode("utf-8")))
    assert raw == canonical(common.settings_dict(s))  # canonical, every field written out
    want = replace(_m2(gate), **common.REAL_SETTINGS[gate])
    assert common.settings_dict(s) == common.settings_dict(want)
    assert common.settings_hash(s) == common.settings_hash(want)
    for k, v in common.REAL_SETTINGS[gate].items():
        assert getattr(s, k) == v, (gate, k)
    # what differs from M2's is the real-data keys only
    m2, real = common.settings_dict(_m2(gate)), common.settings_dict(s)
    assert set(m2) == set(real)
    assert {k for k in m2 if m2[k] != real[k]} <= set(common.REAL_SETTINGS[gate])


def test_the_paid_gates_book_to_m3_and_occam_runs_b_0_and_32_only():
    j = _load("judge", json.loads((CFG / "m3-real-judge-settings.json").read_text(encoding="utf-8")))
    o = _load("occam", json.loads((CFG / "m3-real-occam-settings.json").read_text(encoding="utf-8")))
    assert j.milestone == o.milestone == "M3"
    assert tuple(o.main_B) == (0, 32) and tuple(o.sub_B) == () and o.subsample_probability == 0.0
    for gate in ("occam", *replay.GATES):
        s = _load(gate, json.loads((CFG / f"m3-real-{gate}-settings.json").read_text(encoding="utf-8")))
        assert s.loop_sample_seed == common.REAL_LOOP_SAMPLE_SEED == "bottomless-gates-loop-sample-real-v1"
