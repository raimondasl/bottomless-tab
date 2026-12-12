"""The slow Docker test of the gates: a fresh-seed replay (gates/replay.py) through the real sandbox
(``SandboxEvaluator``, the approved image) on the synthetic records of ``gate_fakes.source_run`` (two scripted F1
loops on the public test key, run on the fake sandbox). No real loop record is read and no gate performance is
computed.

    uv run pytest -q -m slow tests/test_gates_docker.py

It takes a machine-wide CPU slot for its duration (skipped when none is eligible) and is skipped without Docker or
the image. The replays' own slots come from a pool under the test's folder.
"""

from __future__ import annotations

import numpy as np
import pytest

from gate_fakes import FIXTURE_SCOPE, SAMPLE_SEED, source_run
from gates import common, replay
from harness import config, records, sandbox
from harness.evaluator import LABEL_RUNNER, SandboxEvaluator
from harness.slots import NoSlot, SlotPool, slots_root

pytestmark = pytest.mark.slow


def _image_ready() -> bool:
    p = sandbox._docker_quiet("image", "inspect", "--format", "{{.Id}}", config.APPROVED_IMAGE_ID)
    return p is not None and p.returncode == 0 and p.stdout.decode().strip() == config.APPROVED_IMAGE_ID


@pytest.fixture(scope="module")
def machine_slot():
    if not _image_ready():
        pytest.skip(f"Docker or the image {config.APPROVED_IMAGE_ID} is not available")
    pool = SlotPool(slots_root(), token="slowgates")
    try:
        slot = pool.acquire(holder="tests/test_gates_docker.py", wait=False)
    except NoSlot:
        pytest.skip("no eligible machine-wide CPU slot")
    yield slot
    slot.release()


def test_fresh_seed_replay_in_the_real_sandbox(loop_data, tmp_path, machine_slot):
    kit = source_run(tmp_path / "src", loop_data)
    ev = SandboxEvaluator("slowgates", tmp_path / "LOCAL" / "gates" / "work", disk_floor_gb=0.0)
    s = replay.FreshSeedSettings(**FIXTURE_SCOPE, loop_sample_seed=SAMPLE_SEED)  # both loops sampled
    out = tmp_path / "gates"
    res = replay.run("fresh-seed", "g-docker", ["r1"], s, roots=kit.roots, data=loop_data, evaluator=ev,
                     out_root=out, git={"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False},
                     design_configs=[kit.design])
    assert res["exit_reason"] == "completed" and res["done"] == res["units"] > 0
    meta = records.read_json(out / "g-docker" / "meta.json")
    assert meta["sessions"][0]["evaluator"] == "sandbox" and meta["sessions"][0]["image_id"] == config.APPROVED_IMAGE_ID
    units = common.read_units(out / "g-docker")
    assert all(u["status"] == "ok" for u in units.values()), [u for u in units.values() if u["status"] != "ok"]
    info = replay.decide("fresh-seed", "g-docker", roots=kit.roots, data=loop_data, out_root=out)
    edits = common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))
    assert info["pending"] == 0 and info["decided"] == info["results"] == len(edits)
    # the edits' train.py ignore their seed (logistic regressions), so each replay in the container reproduces the
    # loop's logged V of that train.py, which the fake sandbox computed on the host with the same libraries
    decs = records.read_jsonl(out / "g-docker" / "decisions.jsonl")
    for d, e in zip(sorted(decs, key=lambda x: (x["loop_id"], x["a"])), sorted(edits, key=lambda x: x.key)):
        n = d["n_val"]
        logged = e.arrays("child")["v_ll"][:n]
        for uid in d["units"]["child"]:
            got = records.read_arrays(out / "g-docker" / units[uid]["arrays"])["v_ll"][:n]
            assert abs(float(got.mean()) - float(logged.mean())) < 1e-6, (d["edit"], uid)
        assert np.ptp(d["dV"]) < 1e-9 and d["dV_mean"] == pytest.approx(float(
            e.arrays("parent")["v_ll"][:n].mean() - logged.mean()), abs=1e-6)
    p = sandbox._docker_quiet("ps", "-a", "--filter", f"label={LABEL_RUNNER}=slowgates", "--format", "{{.Names}}")
    assert p is not None and p.stdout.decode().strip() == ""  # every container removed
    assert [d.name for d in ev.work_root.iterdir()] == []  # every work folder removed
    records.close_jsonl()
