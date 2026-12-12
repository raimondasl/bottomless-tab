"""285H support in the harness (docs/h285-support-design.md): machine profiles, scaled limits and prompt figures, the
host check, slots per machine, the work-folder rename retry and the mixed-machine flag of the loop summary.

The hard requirement first: with the N100 profile every rendered prompt, limit and spec field is byte for byte what
the code before this change gave. ``tests/fixtures/n100_prompts_3a928ee.json`` was made at 3a928ee (the commit this
branch starts from) by rendering every committed config's loops with that code (the fixture's comment says how); the
live pilot's specs and keys are checked against its own committed meta.json (``results/loops/pilot-luna-20261010``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import loop_summary as LS
from analysis import memlog
from bottomless.seeds import REPO_ROOT
from harness import config, evaluator, machines, prompt, records, rules, runner, slots
from harness.sandbox import Limits
from loop_fakes import bypass_sandbox_gates, config_dict, roots, stand_in_host
from synthetic_logs import SEEDSWAP, make_spec, simulate, write_run

CONFIGS = REPO_ROOT / "harness" / "configs"
FIXTURE = json.loads((REPO_ROOT / "tests" / "fixtures" / "n100_prompts_3a928ee.json").read_text(encoding="utf-8"))
LIVE_META = REPO_ROOT / "results" / "loops" / "pilot-luna-20261010" / "meta.json"
H285 = machines.PROFILES["h285"]
# The profile's factor: the 285H grid's 0.292 since the M2 configs' PR (results/decisions.md, 2026-10-17, item 1), so a
# test below that reads the profile (an h285 config, a pinned spec, a run) tests the grid's limits and figures
F = H285.time_factor
# G1's factor, 0.303 (results/decisions.md, 2026-10-14 (late night), item 9), at which the 285H's trial loops ran: the
# tests of the scaling arithmetic at G1's figures, and of a variant run at two factors, name it explicitly
G1_F = machines.G1_FACTOR


def _stand_in_data():
    return SimpleNamespace(key=b"stand-in", instance=lambda iid: SimpleNamespace(card_hash=lambda: "c" * 64),
                           delta_headroom=lambda iid, card_hash: 0.001)


def _pinned(name: str | None = None, cfg: dict | None = None) -> list[config.LoopSpec]:
    """A config's loops pinned by the runner with stand-in data: a Bottomless-real config (M3's) on stand-ins of the
    pinned datasets (``test_m3_configs.real_stand_in``), since the runner pins real loops on real data only."""
    c = config.load_config(CONFIGS / name) if name else config.parse_config(cfg)
    if c.has_real_data():
        from test_m3_configs import real_stand_in

        return runner.pin_specs(list(c.loops), real_stand_in())[0]
    return runner.pin_specs(list(c.loops), _stand_in_data())[0]


def _spec_sha(s: config.LoopSpec) -> str:
    j = s.to_json()
    j.pop("science_hash")
    j.pop("host_packages")
    return hashlib.sha256(json.dumps(j, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# the hard requirement: the N100 is unchanged byte for byte ---------------------------------------------------------
def test_every_committed_config_renders_its_specs_keys_and_prompts_as_before():
    """Every config the fixture holds (the committed configs at 3a928ee, all of them N100 configs), pinned by the
    runner's own pin_specs: each loop's spec (without the science hash, which this change moves, and the host
    packages), experiment key, system messages (two stand-in data summaries) and stated predict budget equal the
    fixture made with the code before this change. A config committed later (the 285H's own, say) is not in the
    fixture: it only has to parse and pin."""
    summaries = FIXTURE["summaries"]
    paths = sorted(CONFIGS / name for name in FIXTURE["configs"])
    from test_m3_configs import NOT_RUN_CONFIGS
    from test_m4_sonnet_configs import M4_SONNET_NOT_RUN

    for path in sorted(set(CONFIGS.glob("*.json")) - set(paths)):
        if path.name in (*NOT_RUN_CONFIGS, *M4_SONNET_NOT_RUN):
            continue
        assert _pinned(path.name), path.name
    n = 0
    for path in paths:
        want = FIXTURE["configs"][path.name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want["config_sha256"], path.name
        assert config.load_config(path).machine == machines.REFERENCE
        for s in _pinned(path.name):
            assert s.machine is None and s.machine_time_factor is None
            assert not set(config.MACHINE_FIELDS) & set(s.to_json())
            ps = prompt.settings_from_spec(s)
            got = " ".join([_spec_sha(s), config.experiment_key_id(s)[:16],
                            *[_sha(prompt.render_system(ps, p, k, text)) for p, k, text in summaries],
                            str(rules.pred_budget_s(**s.predict_time))])
            assert got == want["loops"][s.loop_id], (path.name, s.loop_id)
            n += 1
    assert n == sum(len(c["loops"]) for c in FIXTURE["configs"].values()) == 232


def test_the_pilot_system_prompt_is_byte_identical():
    """The live pilot's spec (m1-pilot-luna-h80.json, first loop) renders the system message the fixture holds in
    full, byte for byte."""
    ex = FIXTURE["example"]
    s = next(x for x in _pinned(ex["config"]) if x.loop_id == ex["loop_id"])
    summary = next(t for p, k, t in FIXTURE["summaries"] if (p, k) == (ex["p"], ex["k"]))
    text = prompt.render_system(prompt.settings_from_spec(s), ex["p"], ex["k"], summary)
    assert text.encode("utf-8") == ex["system"].encode("utf-8")
    assert prompt.SPEED_LINE in text and "fit has 300 seconds" in text and "about 5 seconds per" in text


def test_the_n100_template_versions_limits_and_speed_line_are_unchanged():
    assert prompt.TEMPLATE_VERSION == prompt.template_version() == FIXTURE["template_version"]
    assert prompt.HEADROOM_TEMPLATE_VERSION == prompt.template_version(headroom_rule=True) \
        == FIXTURE["headroom_template_version"]
    assert prompt.spec_template_version(None) == prompt.spec_template_version(None, None) == prompt.TEMPLATE_VERSION
    assert prompt.spec_template_version(0.8, None) == prompt.HEADROOM_TEMPLATE_VERSION
    assert config.base_template_version(0.8) == config.base_template_version(0.8, None) == prompt.TEMPLATE_VERSION
    assert prompt.SPEED_LINE == FIXTURE["speed_line"] and asdict(Limits()) == FIXTURE["limits"]
    lim = asdict(Limits())
    assert machines.scale_limits(lim, None) is lim
    assert machines.scale_predict_time(config.DEFAULTS["predict_time"], None) is config.DEFAULTS["predict_time"]
    assert machines.scale_seconds(1500.0, None) == 1500.0


def test_the_live_pilot_keeps_its_specs_and_keys(monkeypatch):
    """The live pilot's config (pilot-luna-20261010, m1-pilot-luna-h80.json), pinned with the values its run pinned:
    every spec is the stored one except the science hash (this change touches prompt.py and evaluator.py, so the
    live run's loops cannot resume under this code), and every experiment key id is the stored one."""
    meta = json.loads(LIVE_META.read_text(encoding="utf-8"))["start"]
    stored = meta["loops"]
    cfg = config.load_config(CONFIGS / "m1-pilot-luna-h80.json")
    assert cfg.sha256 == meta["config_sha256"] and sorted(cfg.loop_ids()) == sorted(stored)
    one = next(iter(stored.values()))
    data = SimpleNamespace(key=b"not-the-master-key",
                           instance=lambda iid: SimpleNamespace(card_hash=lambda: meta["card_hashes"][iid]),
                           delta_headroom=lambda iid, h: next(x["delta_headroom"] for x in stored.values()
                                                              if x["instance_id"] == iid))
    monkeypatch.setattr(runner, "fingerprint", lambda key: one["key_fingerprint"])
    monkeypatch.setattr(config, "host_package_versions", lambda: dict(one["host_packages"]))
    pinned, _ = runner.pin_specs(list(cfg.loops), data)
    assert {s.science_hash for s in pinned} != {meta["code_hashes"]["science"]["llm"]}
    for s in pinned:
        want = dict(stored[s.loop_id])
        assert config.experiment_key_id(s) == want.pop("experiment_key_id"), s.loop_id
        assert config.spec_differences(want, s) == ["science_hash"], s.loop_id
        assert s.limits == meta["limits"] and s.template_version == meta["template_version"]


# machine profiles ----------------------------------------------------------------------------------------------------
def test_the_profiles_the_g1_factor_and_the_grids_factor():
    """n100 is the reference (factor 1, 3 slots, today's behaviour); h285 has the 6 slots G1 decided and, since the M2
    configs' PR, the grid's factor 0.292 (results/decisions.md, 2026-10-17, item 1: the researcher's decision after the
    load trial, the proposal stated in advance on #89, the nearest of design §4's readings below 0.303); G1's factor
    (results/decisions.md, 2026-10-14 (late night), item 9 and the correction to proposal 9), the default reading the
    design derives from the committed figures (0.199 x 1.466 x 1.037, rounded half to even to 3 decimals), stays as
    ``G1_FACTOR``, the factor the trial loops ran at; no longer provisional."""
    n100 = machines.PROFILES["n100"]
    assert machines.REFERENCE == "n100" and n100.reference and n100.time_factor == 1.0 and n100.slots == 3
    assert not n100.provisional and n100.logical_cpus == 4
    assert not H285.provisional and H285.slots == 6 and H285.logical_cpus == 16 and not H285.reference
    assert "2026-10-17, item 1" in H285.source and "2026-10-14 (late night)" in H285.source
    assert H285.time_factor == F == 0.292  # the grid's factor (decisions 2026-10-17, item 1)
    exact, rounded = machines.factor_reading()
    assert exact == Decimal("0.199") * Decimal("1.466") * Decimal("1.037") == Decimal("0.302528158")
    assert rounded == Decimal("0.303") and G1_F == float(rounded) == 0.303  # G1's: the default reading
    readings = {k: str(machines.factor_reading(k)[1]) for k in machines.FACTOR_READINGS}
    assert list(readings.values()) == ["0.303", "0.279", "0.318", "0.292", "0.269", "0.206"]
    # 0.292 is the nearest reading below G1's 0.303 (and 0.318 the nearest above), as #89 stated before the reading
    below = max(Decimal(v) for v in readings.values() if Decimal(v) < rounded)
    above = min(Decimal(v) for v in readings.values() if Decimal(v) > rounded)
    assert (below, above) == (Decimal("0.292"), Decimal("0.318")) and float(below) == F
    assert machines.factor_reading("no hot/cool: predict at 3 x 6-over-3 (call, median)")[1] == below
    for p in machines.PROFILES.values():
        machines.validate(p)
    with pytest.raises(ValueError):
        machines.validate(replace(H285, time_factor=0.0))
    with pytest.raises(ValueError):
        machines.validate(replace(machines.PROFILES["n100"], time_factor=0.5))
    with pytest.raises(KeyError):
        machines.profile("m1")
    assert machines.profile(None) is machines.PROFILES["n100"]


def test_the_committed_records_hold_the_profiles_inputs():
    """Each input of the factor is in the committed summary it cites; each profile's processor is in a committed
    record of that machine."""
    for key, (value, source) in machines.FACTOR_INPUTS.items():
        path = REPO_ROOT / source.split(" ")[0]
        assert value in path.read_text(encoding="utf-8"), key
    calib = json.loads((REPO_ROOT / "results/machine-calibration/calib-20261010-h285/machine.json")
                       .read_text(encoding="utf-8"))
    assert calib["platform"]["processor"] == H285.processor and len(calib["cpu_sets"]) == H285.logical_cpus
    timing = json.loads((REPO_ROOT / "results/timing/timing-20261004-sbx3-a/meta.json").read_text(encoding="utf-8"))
    assert timing["cpu"] == machines.PROFILES["n100"].processor


def test_scaled_limits_are_exact_decimals():
    """At G1's 0.303 (the trial loops' limits, PREREG section 5.4's table) and at the grid's 0.292 (the profile's)."""
    assert [machines.scale_seconds(x, G1_F) for x in (300.0, 30.0, 270.0, 60.0, 1500.0)] == \
        [90.9, 9.1, 81.8, 18.2, 454.5]
    assert [machines.scale_seconds(x, F) for x in (300.0, 30.0, 270.0, 60.0, 1500.0)] == \
        [87.6, 8.8, 78.8, 17.5, 438.0]
    assert machines.scale_seconds(0.25, 0.5) == 0.1 and machines.scale_seconds(0.35, 0.5) == 0.2  # half to even
    assert machines.scale_limits(asdict(Limits()), G1_F) == {"cpus": 1.0, "memory": "3g", "pids": 128,
                                                             "train_seconds": 90.9, "predict_seconds": 90.9,
                                                             "tmpfs": "512m"}
    assert machines.scale_limits(asdict(Limits()), F) == {"cpus": 1.0, "memory": "3g", "pids": 128,
                                                          "train_seconds": 87.6, "predict_seconds": 87.6,
                                                          "tmpfs": "512m"}
    assert machines.spec_fields("n100") == {"machine": None, "machine_time_factor": None} == machines.spec_fields(None)
    assert machines.spec_fields("h285") == {"machine": "h285", "machine_time_factor": F}


# identity -----------------------------------------------------------------------------------------------------------
def test_a_host_declares_its_machine_in_a_file_or_the_environment(tmp_path):
    f = tmp_path / "machine_id"
    assert machines.declared({}, f) == (None, None)
    f.write_text("﻿h285\r\n# a note\n", encoding="utf-8")
    assert machines.declared({}, f) == ("h285", "private/machine_id")
    assert machines.declared({"BLL_MACHINE": " n100 "}, f) == ("n100", "BLL_MACHINE")
    assert machines.declared({"BLL_MACHINE": ""}, f) == ("h285", "private/machine_id")
    f.write_text("\n\n", encoding="utf-8")
    assert machines.declared({}, f) == (None, None)
    # a file that is not UTF-8 text (Windows PowerShell 5.1's `>` and Out-File write UTF-16 with a byte-order mark)
    # declares nothing: the fewest slots and a refusal that says why, never a traceback at import (harness.slots)
    f.write_text("h285\r\n", encoding="utf-16")
    assert f.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    assert machines.declared({}, f) == (None, machines.MACHINE_ID_UNREADABLE)
    assert machines.host_profile({}, f, H285.hardware()) is None and machines.host_slots({}, f, H285.hardware()) == 3
    assert machines.declared({"BLL_MACHINE": "h285"}, f) == ("h285", "BLL_MACHINE")
    name, where = machines.declared({}, f)
    with pytest.raises(machines.MachineMismatch, match=r"does not say which it is \(private/machine_id \(unreadable"):
        machines.check_host("h285", {"declared": name, "declared_from": where, "hardware": H285.hardware()})
    assert os.environ["BLL_MACHINE"] == "n100"  # the suite's own declaration (conftest)
    hw = machines.host_hardware()
    assert set(hw) == {"processor", "logical_cpus"} and hw["logical_cpus"] == os.cpu_count()


def test_the_host_command_shows_what_a_detached_run_reads(capsys, monkeypatch):
    """``harness.machines host`` (design §7's setup check) shows the file's declaration apart from the variable's: a
    detached run does not inherit the shell's BLL_MACHINE, so with the variable set the output says so."""
    assert machines.main(["host"]) == 0  # the suite sets BLL_MACHINE=n100 (conftest)
    out = json.loads(capsys.readouterr().out)
    assert out["declared"] == "n100" and out["declared_from"] == "BLL_MACHINE" and "file_declares" in out
    assert "does not inherit it" in out["note"]
    monkeypatch.delenv("BLL_MACHINE")
    assert machines.main(["host"]) == 0
    out = json.loads(capsys.readouterr().out)
    name, where = machines.declared({})  # this checkout's own private/machine_id, if any
    assert "note" not in out and (out["declared"], out["declared_from"]) == (name, where)
    assert out["file_declares"] == (name or where)


@pytest.mark.parametrize("host,why", [
    ({"declared": None, "hardware": H285.hardware()}, "does not say which it is"),
    ({"declared": "m1", "declared_from": "BLL_MACHINE", "hardware": H285.hardware()}, "no machine profile"),
    ({"declared": "n100", "declared_from": "private/machine_id", "hardware": H285.hardware()}, "declares 'n100'"),
    ({"declared": "h285", "hardware": machines.PROFILES["n100"].hardware()}, "copied private/"),
    ({"declared": "h285", "hardware": {**H285.hardware(), "logical_cpus": 12}}, "copied private/"),
])
def test_the_host_check_refuses_another_machine(host, why):
    with pytest.raises(machines.MachineMismatch, match=why):
        machines.check_host("h285", host)


def test_the_host_check_passes_on_its_own_machine():
    rec = machines.check_host("h285", stand_in_host("h285"))
    assert rec == {"profile": "h285", "time_factor": F, "slots": 6, "provisional": False, "declared": "h285",
                   "declared_from": "test", "hardware": H285.hardware()}
    assert machines.check_host(None, stand_in_host("n100"))["profile"] == "n100"
    with pytest.raises(machines.MachineMismatch, match="the run is for machine 'n100'"):
        machines.check_host(None, stand_in_host("h285"))  # an N100 config on the 285H


def test_slots_come_from_the_host_s_profile(tmp_path):
    f = tmp_path / "machine_id"
    n100, h285 = machines.PROFILES["n100"].hardware(), H285.hardware()
    assert machines.host_slots({"BLL_MACHINE": "h285"}, f, h285) == 6
    assert machines.host_slots({"BLL_MACHINE": "n100"}, f, n100) == 3
    assert machines.host_slots({"BLL_MACHINE": "h285"}, f, n100) == 3  # a copied declaration: the fewest slots
    assert machines.host_slots({"BLL_MACHINE": "n100"}, f, h285) == 3
    assert machines.host_slots({}, f, h285) == 3  # no declaration
    assert machines.host_slots({"BLL_MACHINE": "zz"}, f, h285) == 3
    assert slots.N_SLOTS == 3  # the suite declares the N100 (conftest), so 3 on any machine
    assert slots.SlotPool(tmp_path / "slots", runs_dirs=()).n == slots.N_SLOTS
    out = subprocess.run([sys.executable, "-c", "from harness import slots; print(slots.N_SLOTS)"],
                         capture_output=True, text=True, cwd=REPO_ROOT, timeout=120,
                         env={**os.environ, "BLL_MACHINE": "h285"})
    want = 6 if machines.matches(H285, machines.host_hardware()) else 3
    assert out.returncode == 0 and out.stdout.strip() == str(want), out.stderr


def test_a_memlog_sampler_takes_no_slot(tmp_path):
    runs = tmp_path / "runs"
    for name in ("memlog-trial1", "loops-pilot", "timing-heavy"):
        (runs / name).mkdir(parents=True)
        (runs / name / "launch.json").write_text(json.dumps({"name": name, "pid": os.getpid(), "created": None}),
                                                 encoding="utf-8")
    assert slots.live_refhpo_workers([runs]) == 1  # only timing-heavy counts


# run configs and specs -----------------------------------------------------------------------------------------------
H285_CFG = {**config_dict(), "machine": "h285"}


def test_an_h285_config_scales_its_limits_and_records_the_machine():
    """By the profile's factor, the grid's 0.292 (decisions 2026-10-17, item 1)."""
    cfg = config.parse_config(H285_CFG)
    s = cfg.loops[0]
    assert cfg.machine == "h285" and (s.machine, s.machine_time_factor) == ("h285", F) == ("h285", 0.292)
    assert s.predict_time == {"overhead_s": 8.8, "per_million_rows_s": 78.8, "floor_s": 17.5} and s.cv_seconds == 438.0
    j = s.to_json()
    assert j["machine"] == "h285" and j["machine_time_factor"] == F and config.LoopSpec.from_json(j) == s
    ref = config.parse_config(config_dict()).loops[0]
    assert config.parse_config({**config_dict(), "machine": "n100"}).loops[0].to_json() == ref.to_json()
    assert config.parse_config({**config_dict(), "machine": "n100"}).machine == "n100" == \
        config.parse_config(config_dict()).machine
    assert config.spec_differences(ref.to_json(), s) == ["cv_seconds", "machine", "machine_time_factor",
                                                        "predict_time"]
    with pytest.raises(config.SpecMismatch, match="machine"):
        config.check_resume(j, ref)
    # explicit predict-time settings are N100 seconds too
    t = config.parse_config({**H285_CFG, "predict_time": {"per_million_rows_s": 290}, "cv_seconds": 1000}).loops[0]
    assert t.predict_time["per_million_rows_s"] == 84.7 and t.cv_seconds == 292.0


def test_the_machine_is_run_level_and_must_be_known():
    with pytest.raises(config.ConfigError, match="machine must be one of"):
        config.parse_config({**config_dict(), "machine": "N100"})
    with pytest.raises(config.ConfigError, match="run-level"):
        config.parse_config({**config_dict(), "groups": [{"experiment": "m1-a", "machine": "h285"}]})


def test_a_scaled_config_whose_figures_would_be_false_is_refused(monkeypatch):
    monkeypatch.setitem(machines.PROFILES, "tiny", machines.Profile("tiny", 0.001, 3, "x", 1))
    with pytest.raises(config.ConfigError, match="rounds to 0 s|budget must be above 0"):
        config.parse_config({**config_dict(), "machine": "tiny"})
    monkeypatch.setitem(machines.PROFILES, "slow", machines.Profile("slow", 10.0, 3, "x", 1))
    s = config.parse_config({**config_dict(), "machine": "slow"}).loops[0]
    assert s.predict_time["per_million_rows_s"] == 2700.0
    # a rate whose stated budget would reach the speed line's figure makes the line false: refused (at 300 s per
    # 10^6 rows, as the N100's own test refuses a stated budget of 6)
    with pytest.raises(config.ConfigError, match="speed line above"):
        config.parse_config({**H285_CFG, "predict_time": {"per_million_rows_s": 300}})


def test_pinning_an_h285_spec_scales_its_train_limit_and_pins_the_scaled_template_versions():
    """At the profile's factor, the grid's 0.292; the template versions are those at any factor (PREREG section 5.4:
    the factor's value is not hashed)."""
    s = _pinned(cfg=H285_CFG)[0]
    assert s.limits["train_seconds"] == 87.6 and s.limits["predict_seconds"] == 87.6 and s.is_pinned()
    assert s.template_version == prompt.SCALED_TEMPLATE_VERSION and s.base_template_version is None
    h = _pinned(cfg={**H285_CFG, "accept_predict_headroom": 0.8, "full_scoring": {"default": "all"}})[0]
    assert h.template_version == prompt.SCALED_HEADROOM_TEMPLATE_VERSION
    assert h.base_template_version == prompt.SCALED_TEMPLATE_VERSION and h.is_pinned()
    versions = {prompt.TEMPLATE_VERSION, prompt.HEADROOM_TEMPLATE_VERSION, prompt.SCALED_TEMPLATE_VERSION,
                prompt.SCALED_HEADROOM_TEMPLATE_VERSION}
    assert len(versions) == 4
    n = _pinned(cfg=config_dict())[0]
    key_h, key_n = config.experiment_key(s), config.experiment_key(n)
    assert key_h["machine"] == "h285" and key_h["machine_time_factor"] == F and "machine" not in key_n
    assert config.experiment_key_id(s) != config.experiment_key_id(n)
    assert config.experiment_key_id(h) == config.experiment_key_id(replace(s, accept_predict_headroom=0.8,
                                                                           base_template_version=s.template_version,
                                                                           template_version="x" * 64))
    with pytest.raises(config.ConfigError, match="set together"):
        config.experiment_key(replace(s, machine_time_factor=None))
    with pytest.raises(config.ConfigError, match="set together"):
        config.experiment_key(replace(n, machine="n100", machine_time_factor=1.0))


# the prompt on the 285H ----------------------------------------------------------------------------------------------
def test_the_figure_rule():
    cases = {1.636: "1.6", 2.0: "2.0", 9.99: "9.9", 10.0: "10", 90.9: "90", 0.05: "0.0", 0.1: "0.1", 454.5: "454"}
    assert {x: prompt.machine_figure(x) for x in cases} == cases
    assert prompt.machine_figure(Decimal("1.7")) == "1.7" and prompt.machine_figure(0.3) == "0.3"  # never 0.29...
    with pytest.raises(ValueError):
        prompt.machine_figure(-1.0)
    assert prompt.budget_figure({"per_million_rows_s": 85.0}) == "1.7"  # 85 x 0.02 = 1.7 exactly, not 1.69...
    # G1's 0.303 (the trial loops' prompts) and the grid's 0.292 (the profile's: the M2 loops' prompts)
    assert prompt.speed_figure(G1_F) == "1.8" and prompt.budget_figure({"per_million_rows_s": 81.8}) == "1.6"
    assert prompt.speed_figure(F) == "1.7" and prompt.budget_figure({"per_million_rows_s": 78.8}) == "1.5"
    with pytest.raises(ValueError, match="above 0"):
        prompt.check_figures({"pred_budget": "0.0", "speed": "0.1"})
    with pytest.raises(ValueError, match="speed line above"):
        prompt.check_figures({"pred_budget": "1.8", "speed": "1.8"})


def test_the_h285_system_message_differs_only_in_its_three_figures():
    """The h285 system message is the N100 message of the same loop with fit's seconds, the predict budget and the
    speed line's figure replaced (87, 1.5, 1.7 at the profile's factor, the grid's 0.292; the trial configs' 90, 1.6,
    1.8 at G1's 0.303 are checked in tests/test_gates_llm.py), every line within TEXT_WIDTH."""
    n, h = _pinned(cfg={**config_dict(), "accept_predict_headroom": 0.8, "full_scoring": {"default": "all"}})[0], \
        _pinned(cfg={**H285_CFG, "accept_predict_headroom": 0.8, "full_scoring": {"default": "all"}})[0]
    summary = "TRAINING DATA (stand-in)"
    tn = prompt.render_system(prompt.settings_from_spec(n), 6, 3, summary)
    th = prompt.render_system(prompt.settings_from_spec(h), 6, 3, summary)
    assert th == tn.replace("fit has 300 seconds", "fit has 87 seconds").replace(
        "about 5 seconds per\n  20,000 rows", "about 1.5 seconds per\n  20,000 rows").replace(
        prompt.SPEED_LINE, prompt.SCALED_SPEED_LINE.format(speed="1.7"))
    assert th != tn and th.count(prompt.headroom_line(0.8)) == 1 and prompt.leaks(th) == []
    assert prompt.SCALED_SPEED_LINE.format(speed=str(prompt.SPEED_REFERENCE_S)) == prompt.SPEED_LINE
    assert prompt.FIGURE_RULE in json.dumps(prompt.template_parts(scaled=True))
    for factor in (0.05, F, G1_F, 1.66, 1.67, machines.MAX_FACTOR):  # the widest figures a factor can give
        ps = replace(prompt.settings_from_spec(h), machine_time_factor=factor,
                     train_seconds=machines.scale_seconds(300.0, factor),
                     predict_time=machines.scale_predict_time(dict(config.DEFAULTS["predict_time"]), factor))
        text = prompt.render_system(ps, 40, 10, summary)
        figured = [ln for ln in text.splitlines() if "fit has" in ln or "For scale" in ln or "20,000 rows" in ln]
        assert len(figured) == 4 and max(map(len, figured)) <= prompt.TEXT_WIDTH, factor
        assert prompt.utf8_len(text) <= prompt.SYSTEM_MAX_BYTES


def test_the_scaled_template_version_covers_the_scaled_texts(monkeypatch):
    base, scaled = prompt.template_version(), prompt.template_version(scaled=True)
    for name in ("SCALED_SPEED_LINE", "FIGURE_RULE"):
        with monkeypatch.context() as m:
            m.setattr(prompt, name, getattr(prompt, name) + " ")
            assert prompt.template_version(scaled=True) != scaled and prompt.template_version() == base, name
    with monkeypatch.context() as m:
        m.setattr(prompt, "SPEED_REFERENCE_S", 7)
        assert prompt.template_version(scaled=True) != scaled and prompt.template_version() == base


def test_an_unpinned_h285_spec_does_not_render_the_n100_train_limit():
    with pytest.raises(ValueError, match="pin it first"):
        prompt.settings_from_spec(config.parse_config(H285_CFG).loops[0])


# the runner ----------------------------------------------------------------------------------------------------------
def test_a_paid_run_on_a_provisional_profile_is_refused(monkeypatch):
    """The refusal stays for any provisional profile (a stand-in: h285 marked provisional again); with the G1 values
    the h285 profile is not provisional, so a paid h285 run is no longer refused for it."""
    llm = {**H285_CFG, "proposer": {"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m",
                                    "tier": "default", "max_tokens": 100}, "max_usd": 1.0}
    runner.refuse_unsupported(list(config.parse_config(llm).loops), fake_sandbox=False)  # the G1 values
    monkeypatch.setitem(machines.PROFILES, "h285", replace(H285, provisional=True))
    with pytest.raises(runner.RunRefused, match="provisional"):
        runner.refuse_unsupported(list(config.parse_config(llm).loops), fake_sandbox=False)
    runner.refuse_unsupported(list(config.parse_config(H285_CFG).loops), fake_sandbox=False)  # unpaid: allowed
    llm_n100 = {**llm, "machine": "n100"}
    runner.refuse_unsupported(list(config.parse_config(llm_n100).loops), fake_sandbox=False)


def test_check_machine(tmp_path):
    cfg = config.parse_config(H285_CFG)
    rec = runner.check_machine(cfg, roots(tmp_path, host="h285"))
    assert rec["check"] == "passed" and rec["profile"] == "h285"
    with pytest.raises(runner.RunRefused, match="machine: the run is for machine 'h285'"):
        runner.check_machine(cfg, roots(tmp_path))  # an h285 config on the N100
    with pytest.raises(runner.RunRefused, match="the run is for machine 'n100'"):
        runner.check_machine(config.parse_config(config_dict()), roots(tmp_path, host="h285"))
    skipped = runner.check_machine(cfg, roots(tmp_path), fake_sandbox=True)
    assert skipped["check"] == "skipped (fake sandbox)" and skipped["profile"] == "h285"


def test_prepare_checks_the_machine_before_the_image_check(monkeypatch, tmp_path):
    """``runner.prepare`` (real sandbox) refuses a config for another machine before the image check and before any
    starter is built; on the config's machine it gets past the check to the image check (stopped there: no Docker)."""
    def image():
        raise RuntimeError("the image check ran")

    monkeypatch.setattr(runner, "check_image", image)
    h285 = config.parse_config(H285_CFG)
    with pytest.raises(runner.RunRefused, match="machine: the run is for machine 'h285'"):
        runner.prepare(h285, runner.Options(), roots(tmp_path))  # an h285 config on the N100
    with pytest.raises(runner.RunRefused, match="machine: the run is for machine 'n100'"):
        runner.prepare(config.parse_config(config_dict()), runner.Options(), roots(tmp_path, host="h285"))
    with pytest.raises(RuntimeError, match="the image check ran"):
        runner.prepare(h285, runner.Options(), roots(tmp_path, host="h285"))
    assert not (tmp_path / "LOCAL").exists() and not (tmp_path / "raw").exists()


def test_the_diagnostic_evaluates_only_on_its_source_loops_machine():
    """harness.diag evaluates replies under the source loops' pinned limits, which are their machine's: it refuses
    another host (``diag.check_machine``; its run and recheck paths call it before anything is written, tested in
    test_diag.py) and source loops of two machines."""
    from harness import diag

    n100 = {"L1": {"instance_id": "x"}}
    h285 = {"L2": {"instance_id": "x", "machine": "h285", "machine_time_factor": F}}
    assert diag.check_machine(n100, stand_in_host("n100")) == "n100"
    assert diag.check_machine(h285, stand_in_host("h285")) == "h285"
    with pytest.raises(SystemExit, match="machine: the run is for machine 'h285'.*the source loops' limits"):
        diag.check_machine(h285, stand_in_host("n100"))
    with pytest.raises(SystemExit, match="machine: the run is for machine 'n100'"):
        diag.check_machine(n100, stand_in_host("h285"))
    with pytest.raises(SystemExit, match="more than one machine"):
        diag.check_machine({**n100, **h285}, stand_in_host("h285"))


def _sandbox_session(monkeypatch, tmp_path, host: str, cfg: dict, loop_data):
    """A real-sandbox session (no --fake-sandbox) with Docker's gates bypassed and the fake evaluator underneath."""
    from harness.evaluator import FakeSandboxEvaluator

    bypass_sandbox_gates(monkeypatch.setattr)
    real = runner.Session._evaluator

    def ev(self, mode):
        if mode == "sandbox" and mode not in self.evaluators:
            self.evaluators[mode] = FakeSandboxEvaluator(self.token)
        return real(self, mode)

    monkeypatch.setattr(runner.Session, "_evaluator", ev)
    return runner.Session(config.parse_config(cfg), "m", runner.Options(), roots(tmp_path, host=host), loop_data)


def test_the_runner_refuses_an_h285_run_on_the_n100_before_its_partition_and_meta_start(
        monkeypatch, tmp_path, loop_data):
    """Refused before partition.json and the meta start block are written (like every other refusal, after the
    session made its run folders, took run.lock and opened its logs; design §3.5)."""
    s = _sandbox_session(monkeypatch, tmp_path, "n100", {**H285_CFG, "K": 2, "max_attempts": 3}, loop_data)
    with pytest.raises(runner.RunRefused, match="machine: the run is for machine 'h285'"):
        s.run()
    records.close_jsonl()
    assert not (tmp_path / "committed" / "m" / "partition.json").exists()
    assert not (tmp_path / "committed" / "m" / "meta.json").exists()


def test_the_machine_check_comes_before_the_paid_start_up(monkeypatch, tmp_path, loop_data):
    """An N100 paid config on the 285H is refused for the machine before the paid start-up runs: no clean-tree check,
    no red-team gate, no paid.lock, no key read."""
    llm = {**config_dict(K=2, max_attempts=3), "max_usd": 1.0,
           "proposer": {"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m", "tier": "default",
                        "max_tokens": 100}}
    rts = replace(roots(tmp_path, host="h285"), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    monkeypatch.setattr(runner, "redteam_gate", lambda *a, **k: pytest.fail("the paid start-up ran"))
    with pytest.raises(runner.RunRefused, match="the run is for machine 'n100'"):
        runner.Session(config.parse_config(llm), "p", runner.Options(), rts, loop_data).run()
    records.close_jsonl()
    assert not (rts.raw / "paid.lock").exists() and not (rts.committed / "p" / "meta.json").exists()


def test_an_h285_run_on_the_h285_records_its_machine_and_runs_under_scaled_limits(monkeypatch, tmp_path, loop_data):
    s = _sandbox_session(monkeypatch, tmp_path, "h285", {**H285_CFG, "K": 2, "max_attempts": 3}, loop_data)
    out = s.run()
    records.close_jsonl()
    assert out["exit_reason"] == "done", out
    meta = records.read_json(tmp_path / "committed" / "m" / "meta.json")["start"]
    assert meta["machine"]["profile"] == "h285" and meta["machine"]["check"] == "passed"
    assert meta["limits"]["train_seconds"] == 87.6  # the profile's factor, the grid's 0.292
    assert meta["template_version"] == prompt.SCALED_TEMPLATE_VERSION
    start = records.read_jsonl(tmp_path / "committed" / "m" / "sessions.jsonl")[0]
    assert start["machine"]["declared"] == "h285"
    spec = records.read_json(tmp_path / "raw" / "m" / "loops" / s.cfg.loops[0].loop_id / "spec.json")
    assert spec["machine"] == "h285" and spec["predict_time"]["overhead_s"] == 8.8
    recs = records.read_jsonl(tmp_path / "raw" / "m" / "loops" / s.cfg.loops[0].loop_id / "proposals.jsonl")
    timeouts = [r["predict_timeout_s"] for r in recs if r.get("predict_timeout_s") is not None]
    # the scaled predict time rule was enforced: its floor (17.5 s), not the N100's (60 s), on the test's small stream
    assert timeouts and all(spec["predict_time"]["floor_s"] <= t < config.DEFAULTS["predict_time"]["floor_s"]
                            for t in timeouts)


# the red-team gate per machine (option 9) ------------------------------------------------------------------------------
N100_HW = machines.PROFILES["n100"].hardware()


def test_host_machine_is_the_declared_profile_or_the_n100_when_nothing_is_declared():
    """What the red-team records and the gate requires (``machines.host_machine``): the declared profile, or the
    reference when nothing is declared; ``check_host``'s checks apply either way."""
    assert machines.host_machine(stand_in_host("n100"))["profile"] == "n100"
    assert machines.host_machine(stand_in_host("h285"))["profile"] == "h285"
    rec = machines.host_machine({"declared": None, "declared_from": None, "hardware": N100_HW})
    assert rec["profile"] == "n100" and rec["declared_from"] == "nothing declared: the reference"
    for host, why in (
            ({"declared": None, "declared_from": None, "hardware": H285.hardware()},  # a 285H checkout without its
             "declares no machine, and its processor"),  # own private/machine_id is not taken for the N100
            ({"declared": None, "declared_from": machines.MACHINE_ID_UNREADABLE, "hardware": N100_HW}, "unreadable"),
            ({"declared": "m1", "declared_from": "test", "hardware": N100_HW}, "no machine profile"),
            ({"declared": "h285", "declared_from": "test", "hardware": N100_HW}, "copied private/"),
            ({"declared": "n100", "declared_from": "test", "hardware": H285.hardware()}, "copied private/")):
        with pytest.raises(machines.MachineMismatch, match=re.escape(why)) as e:
            machines.host_machine(host)
        assert "the run is for" not in str(e.value)  # no run config here (the red-team, the gate)
        if host["declared"] is None:
            assert "write its profile name (n100 or h285) to private/machine_id" in str(e.value)


def test_host_machine_reads_this_host_by_default(monkeypatch):
    monkeypatch.setattr(machines, "this_host", lambda: stand_in_host("h285"))
    assert machines.host_machine()["profile"] == "h285"


def _redteam_records(root: Path, monkeypatch, *recs: tuple[str, dict]) -> None:
    """Passing red-team records under ``root``, oldest first (mtimes one minute apart); each is (run id, fields to
    change). ``machine`` set to ``...`` drops the field (a record written before option 9)."""
    from harness.redteam import attacks

    monkeypatch.setattr(attacks, "EXPECTED", {"train": ["a"]}, raising=False)
    good = {"passed": True, "real_engine": True, "git_dirty_tracked": False, "git_untracked_code": False,
            "image_id": config.APPROVED_IMAGE_ID, "redteam_hash": config.redteam_hash(),
            "attacks_by_mode": {"train": ["a"]}, "git_commit": "c"}
    t0 = datetime(2026, 10, 13, tzinfo=timezone.utc).timestamp()
    for i, (run_id, over) in enumerate(recs):
        meta = {**good, "run_id": run_id, **over}
        if meta.get("machine", None) is ...:
            meta.pop("machine")
        (root / run_id).mkdir(parents=True)
        (root / run_id / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        os.utime(root / run_id / "meta.json", (t0 + 60 * i, t0 + 60 * i))


def test_the_red_team_gate_accepts_only_this_machine_s_newest_passing_record(tmp_path, monkeypatch):
    """Records of both machines under one root: each machine's gate takes the newest passing record of its own
    machine; a record without the field (written before option 9) is the N100's; a record naming no machine (null)
    is nobody's."""
    root = tmp_path / "redteam"
    _redteam_records(root, monkeypatch, ("n100-old", {"machine": ...}), ("n100-new", {"machine": "n100"}),
                     ("n100-failed", {"machine": "n100", "passed": False}), ("h285-a", {"machine": "h285"}),
                     ("nobody", {"machine": None}), ("h285-failed", {"machine": "h285", "passed": False}))
    n100 = runner.redteam_gate(root, host=stand_in_host("n100"))
    assert n100["redteam_run_id"] == "n100-new" and n100["redteam_machine"] == "n100"  # newer h285 ones not taken
    h285 = runner.redteam_gate(root, host=stand_in_host("h285"))
    assert h285["redteam_run_id"] == "h285-a" and h285["redteam_machine"] == "h285"
    # no declaration on the N100's hardware is the N100
    assert runner.redteam_gate(root, host={"declared": None, "declared_from": None,
                                           "hardware": N100_HW})["redteam_run_id"] == "n100-new"
    monkeypatch.setattr(machines, "this_host", lambda: stand_in_host("h285"))  # no host given: this machine's
    assert runner.redteam_gate(root)["redteam_run_id"] == "h285-a"


def test_an_old_record_without_the_field_gates_the_n100_only(tmp_path, monkeypatch):
    root = tmp_path / "redteam"
    _redteam_records(root, monkeypatch, ("old", {"machine": ...}))
    assert runner.redteam_gate(root, host=stand_in_host("n100"))["redteam_run_id"] == "old"
    with pytest.raises(runner.RunRefused, match=re.escape("no red-team run of this machine (h285)")) as e:
        runner.redteam_gate(root, host=stand_in_host("h285"))
    assert "no record of the h285 under" in str(e.value) and "of another machine: n100 1" in str(e.value)
    null = tmp_path / "null"
    _redteam_records(null, monkeypatch, ("nobody", {"machine": None}))  # a null machine is not a missing field
    with pytest.raises(runner.RunRefused, match=re.escape("of another machine: None 1")):
        runner.redteam_gate(null, host=stand_in_host("n100"))
    (null / "list").mkdir()
    (null / "list" / "meta.json").write_text("[]", encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="list: not a JSON object"):
        runner.redteam_gate(null, host=stand_in_host("n100"))


def test_a_record_of_another_machine_is_refused_and_the_refusal_names_the_missing_machine(tmp_path, monkeypatch):
    root = tmp_path / "redteam"
    _redteam_records(root, monkeypatch, ("h285-a", {"machine": "h285"}), ("h285-b", {"machine": "h285"}),
                     ("n100-failed", {"machine": "n100", "passed": False}))
    with pytest.raises(runner.RunRefused, match=re.escape("no red-team run of this machine (n100)")) as e:
        runner.redteam_gate(root, host=stand_in_host("n100"))
    msg = str(e.value)
    assert "n100-failed: not passed" in msg and "on the n100" in msg and "of another machine: h285 2" in msg
    assert "h285-a" not in msg and "h285-b" not in msg  # another machine's records are only counted
    assert runner.redteam_gate(root, host=stand_in_host("h285"))["redteam_run_id"] == "h285-b"


def test_the_red_team_gate_refuses_a_host_whose_machine_cannot_be_told(tmp_path, monkeypatch):
    root = tmp_path / "redteam"
    _redteam_records(root, monkeypatch, ("old", {"machine": ...}), ("h285-a", {"machine": "h285"}))
    for host in ({"declared": None, "declared_from": None, "hardware": H285.hardware()},  # a 285H checkout with no
                 # private/machine_id: not the N100, so the N100's record does not gate it
                 {"declared": None, "declared_from": machines.MACHINE_ID_UNREADABLE, "hardware": H285.hardware()},
                 {"declared": "n100", "declared_from": "test", "hardware": H285.hardware()}):
        with pytest.raises(runner.RunRefused, match="needs this host's machine"):
            runner.redteam_gate(root, host=host)


def test_the_red_team_refuses_a_host_whose_machine_cannot_be_told_before_writing_anything(tmp_path, monkeypatch):
    from harness.redteam import run as rt

    def past_the_check(*a, **k):
        raise AssertionError("the red-team ran past its machine check")

    monkeypatch.setattr(rt, "git_state", past_the_check)  # a regression fails here, before any docker call
    monkeypatch.setattr(rt.sandbox, "_docker_quiet", past_the_check)
    with pytest.raises(machines.MachineMismatch, match="copied private/"):
        rt.run("rt-x", out_root=tmp_path / "redteam", local=tmp_path / "LOCAL",
               host={"declared": "h285", "declared_from": "test", "hardware": N100_HW})
    assert not (tmp_path / "redteam").exists() and not (tmp_path / "LOCAL").exists()


def test_every_caller_gives_the_red_team_gate_its_host(monkeypatch, tmp_path, loop_data):
    """The loop runner's paid start-up and the gate runner's sandbox checks pass their ``host`` (the stand-in here),
    not this machine's (harness/diag.py is covered in test_diag.py)."""
    from gates import common

    seen = []

    def gate(root, repo=None, host=None):
        seen.append(host)
        raise runner.RunRefused("stopped at the red-team gate")

    monkeypatch.setattr(runner, "redteam_gate", gate)
    monkeypatch.setattr(runner, "check_image", lambda: "img")
    with pytest.raises(runner.RunRefused, match="stopped at the red-team gate"):
        common.sandbox_checks(True, SimpleNamespace(redteam=tmp_path / "rt", host=stand_in_host("h285")), fake=False)
    llm = {**config_dict(K=2, max_attempts=3), "max_usd": 1.0,
           "proposer": {"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m", "tier": "default",
                        "max_tokens": 100}}
    rts = replace(roots(tmp_path, host="h285"), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    s = runner.Session(config.parse_config(llm), "p", runner.Options(), rts, loop_data)
    with pytest.raises(runner.RunRefused, match="stopped at the red-team gate"):
        s._paid_start([], [], {"git_dirty_tracked": False, "git_untracked_code": False})
    records.close_jsonl()
    assert seen == [stand_in_host("h285"), stand_in_host("h285")]


# the work-folder rename retry ------------------------------------------------------------------------------------------
def _ev(tmp_path, events):
    return evaluator.SandboxEvaluator("rt", tmp_path / "w", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15,
                                      on_event=events.append)


def test_the_rename_is_retried_on_permission_error(monkeypatch, tmp_path):
    events, calls = [], []
    real = os.replace

    def flaky(src, dst):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError(13, "Access is denied", str(src))
        real(src, dst)

    monkeypatch.setattr(evaluator.os, "replace", flaky)
    ev = _ev(tmp_path, events)
    d = ev._new_folder(ev.work_root, "abc123")
    assert d.is_dir() and (d / evaluator.OWNER).is_file() and len(calls) == 3
    assert [e["event"] for e in events] == ["work_folder_rename_retry"]
    e = events[0]
    assert e["ok"] is True and e["tries"] == 3 and e["folder"] == "abc123" and 0.02 <= e["waited_s"] <= 0.05
    assert e["error"] == "PermissionError errno=13 winerror=None"  # no host path in the event


def test_the_rename_gives_up_after_its_deadline_and_other_errors_are_not_retried(monkeypatch, tmp_path):
    events, sleeps = [], []
    clock = [0.0]

    def fake_sleep(s):
        sleeps.append(s)
        clock[0] += s

    def denied(src, dst):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(evaluator.os, "replace", denied)
    ev = _ev(tmp_path, events)
    with pytest.raises(PermissionError):
        ev._rename(tmp_path / "a", tmp_path / "b", "b", clock=lambda: clock[0], sleep=fake_sleep)
    assert sum(sleeps) == pytest.approx(evaluator.RENAME_RETRY_S) and sleeps[:3] == [0.01, 0.02, 0.04]
    assert events[-1]["ok"] is False and events[-1]["tries"] == len(sleeps) + 1

    def exists(src, dst):
        raise FileExistsError(17, "exists")

    events.clear()
    monkeypatch.setattr(evaluator.os, "replace", exists)
    with pytest.raises(FileExistsError):
        ev._rename(tmp_path / "a", tmp_path / "b", "b", clock=lambda: 0.0, sleep=lambda s: pytest.fail("slept"))
    assert events == []


def test_a_clean_rename_logs_nothing(tmp_path):
    events = []
    ev = _ev(tmp_path, events)
    assert ev._new_folder(ev.work_root, "clean1").is_dir() and events == []


# the loop summary --------------------------------------------------------------------------------------------------
def test_the_summary_flags_variants_whose_loops_ran_on_two_machines(tmp_path):
    rng = np.random.default_rng(12)
    a = make_spec(None, draws=[0])
    b = make_spec(None, draws=[1], machine="h285")  # at the profile's factor, the grid's 0.292
    assert "machine" not in a and b["machine"] == "h285" and b["predict_time"]["overhead_s"] == 8.8
    write_run(tmp_path, "n100run", [(a, *simulate(SEEDSWAP, a, rng))])
    write_run(tmp_path, "h285run", [(b, *simulate(SEEDSWAP, b, rng))])
    kw = dict(raw_root=tmp_path / "raw", committed_root=tmp_path / "committed", ref_root=tmp_path / "ref-hpo")
    one = LS.summarise(["n100run"], **kw)
    assert one["machine_mix"] == {"machines": ["n100"], "variants": [],
                                  "factors": [{"machine": "n100", "machine_time_factor": None, "loops": 1}]}
    assert [r["machine"] for r in one["loops"]] == ["n100"] and one["loops"][0]["machine_time_factor"] is None
    assert "Machines" not in LS.render(LS.clean(one), "test")
    both = LS.summarise(["n100run", "h285run"], **kw)
    mix = both["machine_mix"]
    assert mix["machines"] == ["h285", "n100"] and len(mix["variants"]) == 1
    assert mix["variants"][0]["values"] == [{"machine": "h285", "machine_time_factor": F, "loops": 1},
                                            {"machine": "n100", "machine_time_factor": None, "loops": 1}]
    cells = {r["machine"]: r["cell_id"] for r in both["loops"]}
    assert cells["h285"] != cells["n100"] and len({r["variant_id"] for r in both["loops"]}) == 1
    md = LS.render(LS.clean(both), "test")
    assert "- Machines: h285 (factor 0.292), n100" in md and "**Machines mixed" in md
    assert "1 loop(s) on h285 (factor 0.292)" in md


def test_the_summary_flags_a_variant_run_on_one_machine_at_two_factors(tmp_path, monkeypatch):
    """One variant on the 285H at two factors (as the trial loops at G1's 0.303 and grid loops at the profile's 0.292
    would be, were they pooled): the variant is one (the factor is keyed in the cell, not the proposer), and its
    pooled rows mix two sets of limits, so the variant is flagged as one on two machines is."""
    rng = np.random.default_rng(13)
    with monkeypatch.context() as m:  # the profile as it stood at G1, when the trial loops ran
        m.setitem(machines.PROFILES, "h285", replace(H285, time_factor=G1_F))
        a = make_spec(None, draws=[0], machine="h285")
    b = make_spec(None, draws=[1], machine="h285")
    assert (a["machine_time_factor"], b["machine_time_factor"]) == (G1_F, F) == (0.303, 0.292)
    assert (a["predict_time"]["per_million_rows_s"], b["predict_time"]["per_million_rows_s"]) == (81.8, 78.8)
    write_run(tmp_path, "h285a", [(a, *simulate(SEEDSWAP, a, rng))])
    write_run(tmp_path, "h285b", [(b, *simulate(SEEDSWAP, b, rng))])
    kw = dict(raw_root=tmp_path / "raw", committed_root=tmp_path / "committed", ref_root=tmp_path / "ref-hpo")
    for run in ("h285a", "h285b"):  # one factor alone: named, not flagged
        alone = LS.summarise([run], **kw)["machine_mix"]
        assert alone["machines"] == ["h285"] and alone["variants"] == [] and len(alone["factors"]) == 1
    both = LS.summarise(["h285a", "h285b"], **kw)
    mix = both["machine_mix"]
    assert mix["machines"] == ["h285"] and len({r["variant_id"] for r in both["loops"]}) == 1
    want = [{"machine": "h285", "machine_time_factor": F, "loops": 1},
            {"machine": "h285", "machine_time_factor": G1_F, "loops": 1}]
    assert mix["factors"] == want and [v["values"] for v in mix["variants"]] == [want]
    md = LS.render(LS.clean(both), "test")
    assert "- Machines: h285 (factor 0.292), h285 (factor 0.303)" in md and "**Machines mixed" in md
    assert "1 loop(s) on h285 (factor 0.292), 1 loop(s) on h285 (factor 0.303)." in md


# the memory log -----------------------------------------------------------------------------------------------------
TYPEPERF = ('"(PDH-CSV 4.0) (Coordinated Universal Time)(0)","\\\\BOX\\Memory\\Committed Bytes",'
            '"\\\\BOX\\Memory\\Commit Limit","\\\\BOX\\Memory\\% Committed Bytes In Use"\r\n'
            '"10/12/2026 01:00:00.123","12884901888.000000","34359738368.000000","37.500000"\r\n'
            'Exiting, please wait...\r\nThe command completed successfully.\r\n')


def test_memlog_parses_one_sample():
    assert memlog.parse_vmmem('{"Id": 4, "PrivateMemorySize64": 1073741824}') == (2 ** 30, 1, None)
    assert memlog.parse_vmmem('[{"Id": 4, "PrivateMemorySize64": 10}, {"Id": 5, "PrivateMemorySize64": 5}]') == \
        (15, 2, None)
    assert memlog.parse_vmmem(None)[2] and memlog.parse_vmmem("oops")[2] == "vmmem: not JSON"
    assert memlog.parse_vmmem('{"Id": 4}')[2] == "vmmem: no PrivateMemorySize64"
    got, why = memlog.parse_commit(TYPEPERF)
    assert got == {"committed_bytes": 12884901888.0, "commit_limit_bytes": 34359738368.0, "commit_pct": 37.5}
    assert why is None
    assert memlog.parse_commit("")[1] == "commit: no typeperf sample"
    part, why = memlog.parse_commit(TYPEPERF.replace('"37.500000"', '" "'))
    assert part["commit_pct"] is None and why == "commit: no commit_pct"

    def query(args):
        if args[0] == "typeperf":
            return {"rc": 0, "out": TYPEPERF}
        return {"rc": 1, "out": "", "err": "no vmmemWSL"}

    t = datetime(2026, 10, 12, 1, 0, tzinfo=timezone.utc)
    row = memlog.sample(query, 300, lambda: t)
    assert row["utc"] == t.isoformat() and row["vmmem_private_bytes"] is None and row["commit_pct"] == 37.5
    assert row["error"].startswith("vmmem:")


def _series(minutes: list[int], vm_gib, pct, errors=None) -> str:
    t0 = datetime(2026, 10, 12, 0, 0, tzinfo=timezone.utc)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(memlog.COLUMNS)
    for i, m in enumerate(minutes):
        w.writerow([(t0 + timedelta(minutes=m)).isoformat(), 300, int(vm_gib(m) * memlog.GIB), 1,
                    int(pct(m) / 100 * 32 * memlog.GIB), 32 * memlog.GIB, pct(m), (errors or {}).get(i, "")])
    return buf.getvalue()


def test_memlog_summarises_a_series():
    minutes = list(range(0, 180, 5)) + [200, 205, 210]  # a 20-minute gap after 175
    text = _series(minutes, lambda m: 4.0 + m / 60.0 * 0.5, lambda m: 40.0 + (10.0 if m == 100 else 0.0),
                   errors={3: "vmmem: no PrivateMemorySize64"})
    samples, bad = memlog.read_rows(text + "not-a-time,300,1,1,1,1,1,\n")
    assert bad == 1 and len(samples) == len(minutes)
    s = memlog.summarise_rows(samples, bad, wsl_memory_gib=20.0)
    vm = s["measures"]["vmmem_gib"]
    assert s["samples"] == 39 and s["failed_samples"] == 1 and s["hours"] == pytest.approx(3.5)
    assert vm["slope_per_hour"] == pytest.approx(0.5) and vm["peak"] == pytest.approx(4.0 + 3.5 * 0.5)
    assert vm["first_hour_median"] == pytest.approx(4.0 + 27.5 / 60 * 0.5)
    assert s["gaps"] == [{"from_utc": "2026-10-12T02:55:00+00:00", "to_utc": "2026-10-12T03:20:00+00:00",
                          "minutes": 25.0}]
    pct = s["measures"]["commit_pct"]
    assert pct["peak"] == 50.0 and pct["peak_utc"] == "2026-10-12T01:40:00+00:00" and pct["median"] == 40.0
    assert s["vmmem_peak_share_of_wsl_memory"] == pytest.approx(vm["peak"] / 20.0)
    assert s["commit_limit_gib"] == pytest.approx(32.0)
    md = memlog.render("trial1", s, "results/raw/memlog/trial1.csv", "test")
    assert "| WSL memory (vmmemWSL private bytes) | GiB | 39 |" in md and "+0.500 |" in md
    assert "What this does not show" in md and "(25.0 min)" in md
    assert memlog.summarise_rows([], 2) == {"samples": 0, "unreadable_rows": 2}
    assert "No samples" in memlog.render("x", {"samples": 0, "unreadable_rows": 2}, "x.csv", "test")


def test_memlog_run_appends_resumes_and_stops(tmp_path):
    t = [datetime(2026, 10, 12, 0, 0, tzinfo=timezone.utc)]

    def clock():
        return t[0]

    def wait(s):
        t[0] += timedelta(seconds=s)

    def query(args):
        return {"rc": 0, "out": TYPEPERF if args[0] == "typeperf" else '{"PrivateMemorySize64": 2147483648}'}

    out = memlog.run("t1", interval_s=300, hours=1.0, raw=tmp_path, query=query, wait=wait, clock=clock)
    assert out == {"samples": 12, "ended": "hours"}
    rows = (tmp_path / "t1.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == ",".join(memlog.COLUMNS) and len(rows) == 13
    (tmp_path / "t1.STOP").write_text("stop", encoding="utf-8")  # left from before: removed at the start, recorded
    start2 = t[0]

    def wait_then_stop(s):  # `stop` 7 minutes in: after the second sample
        wait(s)
        if t[0] >= start2 + timedelta(minutes=7):
            (tmp_path / "t1.STOP").write_text("stop", encoding="utf-8")

    out = memlog.run("t1", interval_s=300, hours=5.0, raw=tmp_path, query=query, wait=wait_then_stop, clock=clock)
    assert out["ended"] == "stop" and out["samples"] == 2
    samples, bad = memlog.read_rows((tmp_path / "t1.csv").read_text(encoding="utf-8"))
    assert len(samples) == 14 and bad == 0 and samples[12]["error"] == "a STOP file from before was removed"
    assert samples[0]["vmmem_gib"] == 2.0 and not (tmp_path / "t1.lock").exists()
    assert records.take_lock(tmp_path / "t1.lock", purpose="memlog")  # held: a second sampler is refused
    try:
        with pytest.raises(SystemExit, match="another memlog sampler"):
            memlog.run("t1", raw=tmp_path, query=query, wait=wait, clock=clock)
    finally:
        records.release_lock(tmp_path / "t1.lock")


def test_memlog_summarise_writes_its_files(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    text = _series(list(range(0, 30, 5)), lambda m: 3.0, lambda m: 30.0)
    (raw / "trial2.csv").write_bytes(text.encode("utf-8"))
    s = memlog.summarise("trial2", raw=raw, out_root=out, command="test")
    assert s["samples"] == 6 and {p.name for p in (out / "trial2").iterdir()} == {"summary.md", "summary.json",
                                                                                   "meta.json"}
    meta = json.loads((out / "trial2" / "meta.json").read_text(encoding="utf-8"))
    assert meta["source_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest() and meta["name"] == "trial2"
    assert not memlog.valid_name("../x") and memlog.valid_name("trial-1.a")
