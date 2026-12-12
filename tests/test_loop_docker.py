"""The slow Docker test (design §11): one F1 loop and one F0 loop end to end through the real sandbox
(``SandboxEvaluator``, ``Sandbox(launch="create_start")``, the approved image), on the public test key, a generated
instance and a small private set, K = 4, with the scripted replies of ``harness/fixtures/fake_replies/docker.json``
(a valid model, a custom-class model, a train error, a batch-dependent model and an output flood), the purity check
on every valid proposal and the CV mode; the F1 loop is killed once mid-train and resumed.

    uv run pytest -q -m slow tests/test_loop_docker.py

It takes a machine-wide CPU slot (skipped when none is eligible, for example while ref-hpo holds them) and is
skipped without Docker or the image. Run it after ref-hpo ends.
"""

from __future__ import annotations

import pytest

from harness import config, records, sandbox
from harness.evaluator import LABEL_RUNNER, SandboxEvaluator
from harness.proposer import make_proposer
from harness.slots import NoSlot, SlotPool, slots_root
from loop_fakes import Crash, LoopKit, crash_at

pytestmark = pytest.mark.slow


def _image_ready() -> bool:
    p = sandbox._docker_quiet("image", "inspect", "--format", "{{.Id}}", config.APPROVED_IMAGE_ID)
    return p is not None and p.returncode == 0 and p.stdout.decode().strip() == config.APPROVED_IMAGE_ID


@pytest.fixture(scope="module")
def machine_slot():
    if not _image_ready():
        pytest.skip(f"Docker or the image {config.APPROVED_IMAGE_ID} is not available")
    pool = SlotPool(slots_root(), token="slowtest")
    try:
        slot = pool.acquire(holder="tests/test_loop_docker.py", wait=False)
    except NoSlot:
        pytest.skip("no eligible machine-wide CPU slot (ref-hpo holds them); run after ref-hpo ends")
    yield slot
    slot.release()


def test_f1_and_f0_loops_in_the_real_sandbox_with_a_kill_and_resume(loop_data, tmp_path, machine_slot):
    ev = SandboxEvaluator("slowtest", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0)
    kit = LoopKit(tmp_path, loop_data, {"arms": ["F1", "F0"], "K": 4, "max_attempts": 10,
                                        "purity": {"sample_rate": 1.0},
                                        "proposer": {"label": "fake", "kind": "scripted",
                                                     "params": {"script": "docker"}}}, evaluator=ev)
    f1, f0 = sorted(kit.specs, key=lambda s: s.arm != "F1")
    assert (f1.arm, f0.arm) == ("F1", "F0")
    with pytest.raises(Crash):
        kit.loop(spec=f1, fault=crash_at("mid_train", 2)).run()
    kit.kill(spec=f1)
    prop = make_proposer(f1.proposer)
    assert kit.loop(prop, spec=f1).run()["exit_reason"] == "done"
    recs = kit.records(f1)
    assert [r["a"] for r in recs] == list(range(len(recs))) and recs[-1]["t"] == 4
    by_a = {r["a"]: r for r in recs}
    assert by_a[1]["status"] == by_a[2]["status"] == "valid"  # the custom class pickles with the epilogue
    # the proposal's own error output reaches the proposer (A4); scikit-learn raises InvalidParameterError, a
    # ValueError subclass whose name does not contain "ValueError", so the check reads the traceback's content
    details = by_a[3]["shown_text"]["details"] or ""
    assert by_a[3]["failure_kind"] == "train_error"
    assert "Traceback" in details and "PolynomialFeatures" in details and "'degree' parameter" in details
    assert (by_a[4]["failure_kind"], by_a[4]["purity_checked"]) == ("impure", True)
    assert by_a[5]["failure_kind"] == "output_flood"
    assert all(r["purity_ok"] for r in recs if r["a"] > 0 and r["status"] == "valid")
    assert 2 not in prop.calls  # the attempt killed mid-train reused its stored reply
    assert kit.loop(spec=f0).run()["exit_reason"] == "done"
    r0 = kit.records(f0)
    assert all(r["cv_ll"] is not None and len(r["cv_fold_ll"]) == 5 for r in r0 if r["status"] == "valid")
    p = sandbox._docker_quiet("ps", "-a", "--filter", f"label={LABEL_RUNNER}=slowtest", "--format", "{{.Names}}")
    assert p is not None and p.stdout.decode().strip() == ""  # every container removed
    assert [d.name for d in ev.work_root.iterdir()] == []  # every work folder removed
    records.close_jsonl()
