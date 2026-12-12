"""Docker infrastructure of the loop harness with a fake docker CLI (design §2.2, §8.1, §8.3, §8.5, §9.1 items 7-8,
§11): subprocess stubs stand in for ``docker`` inside ``harness.sandbox``, so no container ever runs here.

- ``Sandbox``'s default launch issues exactly the command lines it issued before step 4 (ref-hpo's replays use it);
- ``launch="create_start"``: create (labels, ``--log-driver none``, the in-container deadline), the slot record
  before the start, start -a, inspect, rm -f; a create failure, a container that never started and a missing mount
  source are ``launch_failed`` (infrastructure, never the proposal's); a started container exiting 125 is an
  ordinary ``train_error``; the output and /out caps give ``output_flood`` with the runner's memory bounded;
- ``SandboxEvaluator``: the circuit breaker (3 launch failures within 30 minutes; an unhealthy engine), the disk
  floor, mounts checked against ``MOUNTS``, the CV mode's two containers, artifacts kept only when accepted;
- a loop meeting ``docker_down`` waits at the gate and runs the attempt again without asking its proposer again;
- start-up orphan clean-up touches only dead owners' ``bll-`` containers and work folders, never ``bl-`` ones or
  ``harness.sandbox.WORK_ROOT``;
- the runner's docker wait, image check and paid-run gate.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import subprocess
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bottomless.seeds import PUBLIC_TEST_KEY
from harness import config, cvwrap, evaluator, loop, records, rules, runner, sandbox, streams
from harness.evaluator import Breaker, Job, SandboxEvaluator, remove_orphans
from harness.starter import TrainRows, cv_folds
from harness.streams import StreamLayout
from loop_fakes import LoopKit, stand_in_host

IMG = config.APPROVED_IMAGE_ID
LAY = StreamLayout(val=200, val2=200, train=300, priv=1000)
PT = {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}


# the fake docker CLI --------------------------------------------------------------------------------------------------
class Container:
    def __init__(self, name: str, cmd: list[str]):
        self.name, self.cmd = name, cmd
        self.mounts = {m.split("dst=")[1].split(",")[0]: Path(m.split("src=")[1].split(",dst=")[0])
                       for m in _values(cmd, "--mount")}
        self.env = dict(e.split("=", 1) for e in _values(cmd, "-e"))
        self.labels = dict(x.split("=", 1) for x in _values(cmd, "--label"))
        self.mode = cmd[-1]
        self.killed = self.started = self.done = False
        self.rc, self.oom, self.inspect_fails = None, False, False
        # the in-container deadline (`--entrypoint /usr/bin/timeout ... -s KILL <s>`); the fake applies it only to a
        # detached `docker start` (the red-team's orphan probes), whose container nobody watches
        self.deadline = int(cmd[cmd.index("KILL") + 1]) if "KILL" in cmd else None
        self.detached_at: float | None = None


def _values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, c in enumerate(cmd) if c == flag]


class FloodStream:
    """Endless output until the container is killed."""

    def __init__(self, c: Container, chunk: int):
        self.c, self.chunk = c, chunk

    def read1(self, n: int) -> bytes:
        return b"" if self.c.killed else b"x" * self.chunk


class FakeProc:
    """``docker start -a``: runs the container's scripted behaviour."""

    def __init__(self, fake: "FakeDocker", c: Container):
        self.c, b = c, fake.behave(c)
        c.started = b.get("started", True)
        c.inspect_fails, c.oom = b.get("inspect_fails", False), b.get("oom", False)
        c.running = b.get("running", False)  # start -a returns while inspect still says running
        self.stderr = io.BytesIO(b.get("stderr", b""))
        self.hang = b.get("hang", False) or bool(b.get("flood")) or bool(b.get("fill"))
        self.stdout = FloodStream(c, b["flood"]) if b.get("flood") else io.BytesIO(b.get("stdout", b""))
        out = c.mounts.get("/out")
        if b.get("fill"):
            (out / "fill.bin").write_bytes(b"\0" * b["fill"])
        if b.get("readonly"):  # a file left in /out with the read-only attribute set
            (out / b["readonly"]).write_bytes(b"x")
            os.chmod(out / b["readonly"], stat.S_IREAD)
        if not c.started:
            self.rc, c.rc = 1, 127
            return
        if not self.hang:
            c.rc = self.rc = b.get("rc", 0)
            if self.rc == 0 and c.mode == "train" and b.get("model", True):
                (out / "model.pkl").write_bytes(b"model")
            if self.rc == 0 and c.mode == "predict" and b.get("pred", True):
                rows = np.load(c.mounts["/data"] / "inputs.npy", mmap_mode="r").shape[0]
                k = int(c.env["N_CLASSES"])
                if b.get("bad_pred"):  # a malformed pred.npy (wrong row count): the host rejects it as invalid_output
                    np.save(out / "pred.npy", np.full((max(rows - 1, 1), k), 1.0 / k), allow_pickle=False)
                else:  # "perturb" shifts the chunk-137 (purity) re-predict so it differs: an impure model;
                    # "pred_value" writes that value in every cell (well-formed file, e.g. invalid row sums)
                    val = b.get("pred_value", 1.0 / k) + (0.5 if b.get("perturb") and c.env.get("CHUNK_ROWS") == "137"
                                                          else 0.0)
                    np.save(out / "pred.npy", np.full((rows, k), val), allow_pickle=False)
            c.done = True
        else:
            self.rc = None

    def poll(self):
        if self.hang and self.c.killed:
            self.rc = self.c.rc = 137
        return self.rc

    def wait(self, timeout=None):
        return self.poll()

    def kill(self):
        self.c.killed = True


class FakeDocker:
    """In place of ``subprocess`` inside harness.sandbox: answers docker's housekeeping calls and runs scripted
    containers. ``behave(container) -> dict`` scripts each container (rc, started, stdout, stderr, flood, fill, hang,
    oom, inspect_fails, model, pred)."""
    PIPE, DEVNULL = subprocess.PIPE, subprocess.DEVNULL
    TimeoutExpired, CompletedProcess = subprocess.TimeoutExpired, subprocess.CompletedProcess

    def __init__(self, behave=None, image: str = IMG):
        self.behave = behave or (lambda c: {})
        self.image, self.unhealthy_calls, self.create_fail = image, 0, 0
        self.calls: list[list[str]] = []
        self.containers: dict[str, Container] = {}
        self.removed: list[str] = []
        self.ps_lines: list[str] = []
        self.ps_from_containers = False  # opt-in (red-team orphan check): also list created bll- containers in ps

    def _done(self, cmd, rc: int = 0, out: bytes = b"", err: bytes = b""):
        return subprocess.CompletedProcess(cmd, rc, out, err)

    def run(self, cmd, capture_output=True, timeout=None, **kw):
        self.calls.append(list(cmd))
        verb = cmd[1]
        if verb == "info":
            if self.unhealthy_calls:
                self.unhealthy_calls -= 1
                return self._done(cmd, 1)
            return self._done(cmd, 0, b"29.8.1")
        if verb == "image":
            return self._done(cmd, 0, self.image.encode()) if self.image else self._done(cmd, 1, err=b"No such image")
        if verb == "create":
            name = cmd[cmd.index("--name") + 1]
            if self.create_fail:
                self.create_fail -= 1
                return self._done(cmd, 1, err=b"Error response from daemon: Conflict. C:\\Users\\x is in use")
            self.containers[name] = Container(name, list(cmd))
            return self._done(cmd, 0, name.encode())
        if verb == "start":  # a detached start (`start -a` goes through Popen): runs until removed or its deadline
            c = self.containers.get(cmd[-1])
            if c is None:
                return self._done(cmd, 1, err=b"Error: No such container")
            c.started, c.running, c.detached_at = True, True, time.monotonic()
            return self._done(cmd, 0, c.name.encode())
        if verb == "inspect":
            c = self.containers.get(cmd[-1])
            if c is None or c.inspect_fails:
                return self._done(cmd, 1, err=b"Error: No such object")
            if (c.detached_at is not None and c.running and c.deadline is not None
                    and time.monotonic() - c.detached_at >= c.deadline):
                c.running, c.rc = False, 137  # the in-container deadline (timeout -s KILL) ended it
            status = "running" if getattr(c, "running", False) else "exited" if c.started else "created"
            state = {"Status": status, "Running": status == "running", "ExitCode": c.rc if c.rc is not None else 0,
                     "OOMKilled": c.oom, "Error": "" if c.started else "exec failed",
                     "StartedAt": "2026-10-05T00:00:00Z" if c.started else sandbox.NEVER_STARTED}
            return self._done(cmd, 0, json.dumps(state).encode())
        if verb == "kill":
            if cmd[-1] in self.containers:
                self.containers[cmd[-1]].killed = True
            return self._done(cmd, 0)
        if verb == "rm":
            self.removed.append(cmd[-1])
            self.containers.pop(cmd[-1], None)
            return self._done(cmd, 0)
        if verb == "ps":
            lines = list(self.ps_lines)
            if self.ps_from_containers:  # synthesize `name\tpid\tcreated` for created bll- containers with the label
                for c in self.containers.values():
                    if "bottomless.runner" in c.labels:
                        lines.append(f"{c.name}\t{c.labels.get('bottomless.pid', '')}"
                                     f"\t{c.labels.get('bottomless.created', '')}")
            return self._done(cmd, 0, ("\n".join(lines) + "\n").encode())
        raise AssertionError(f"unexpected docker call {cmd}")

    def Popen(self, cmd, **kw):
        assert cmd[:3] == ["docker", "start", "-a"]
        self.calls.append(list(cmd))
        return FakeProc(self, self.containers[cmd[-1]])

    def verbs(self) -> list[str]:
        return [c[1] for c in self.calls]


@pytest.fixture
def fake(monkeypatch):
    fd = FakeDocker()
    monkeypatch.setattr(sandbox, "subprocess", fd)
    monkeypatch.setattr(sandbox, "POLL_S", 0.01)
    monkeypatch.setattr(sandbox, "WATCH_S", 0.02)
    return fd


class Slot:
    def __init__(self, index=1):
        self.index, self.containers = index, []

    def set_container(self, name):
        self.containers.append(name)


# the default launch: byte for byte what ref-hpo's replays issue -------------------------------------------------------
def test_the_default_launch_issues_the_same_command_lines_as_before(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append((list(cmd), kw))
        return subprocess.CompletedProcess(cmd, 1 if cmd[1] == "run" else 0, b"", b"")

    monkeypatch.setattr(sandbox, "subprocess", types.SimpleNamespace(run=fake_run,
                                                                     TimeoutExpired=subprocess.TimeoutExpired))
    sb = sandbox.Sandbox(root=tmp_path)
    assert (sb.name_prefix, sb.launch, sb.image) == ("bl", "run", "bottomless-sandbox:dev")
    wd = sb.new_workdir()
    tr = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    (wd / "model" / "model.pkl").write_bytes(b"m")
    pr, pred = sb.predict(wd, np.zeros((4, 3)), 2)
    iso = ["--network", "none", "--cpus", "1.0", "--memory", "3g", "--memory-swap", "3g", "--pids-limit", "128",
           "--read-only", "--tmpfs", "/tmp:rw,size=512m", "--user", "65534:65534", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e",
           "MKL_NUM_THREADS=1", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp"]
    want_train = ["docker", "run", "--rm", "--name", f"bl-train-{wd.name}", *iso, "-e", "SEED=7",
                  "--mount", f"type=bind,src={wd / 'work'},dst=/work,readonly",
                  "--mount", f"type=bind,src={wd / 'data_train'},dst=/data,readonly",
                  "--mount", f"type=bind,src={wd / 'out_train'},dst=/out", "bottomless-sandbox:dev", "train"]
    info = ["docker", "info", "--format", "{{.ServerVersion}}"]
    assert calls[0] == (want_train, {"capture_output": True, "timeout": 300.0})
    assert calls[1] == (info, {"capture_output": True, "timeout": sandbox.DOCKER_CALL_TIMEOUT})  # rc 1: health
    pred_cmd, kw = calls[2]
    assert re.fullmatch(rf"bl-pred-{wd.name}-[0-9a-f]{{6}}", pred_cmd[4]) and kw == {"capture_output": True,
                                                                                      "timeout": 300.0}
    assert pred_cmd[:4] + pred_cmd[5:] == ["docker", "run", "--rm", "--name", *iso, "-e", "N_CLASSES=2", "-e",
                                           "CHUNK_ROWS=20000",
                                           "--mount", f"type=bind,src={wd / 'work'},dst=/work,readonly",
                                           "--mount", f"type=bind,src={wd / 'model'},dst=/model,readonly",
                                           "--mount", f"type=bind,src={wd / 'data_predict'},dst=/data,readonly",
                                           "--mount", f"type=bind,src={wd / 'out_predict'},dst=/out",
                                           "bottomless-sandbox:dev", "predict"]
    assert calls[3][0] == info and len(calls) == 4
    assert (tr.exit_reason, tr.extra, pr.exit_reason, pr.extra, pred) == ("error", {}, "error", {}, None)


def test_predict_from_a_folder_writes_nothing_and_extra_files_go_to_work(tmp_path, fake):
    sb = sandbox.Sandbox(root=tmp_path, image=IMG, launch="create_start")
    wd = sb.new_workdir()
    tr = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7, extra_files={"proposal.py": "y = 2\n"})
    assert tr.exit_reason == "ok" and sorted(p.name for p in (wd / "work").iterdir()) == ["proposal.py", "train.py"]
    data = tmp_path / "stage"
    data.mkdir()
    np.save(data / "inputs.npy", np.zeros((7, 3)), allow_pickle=False)
    r, pred = sb.predict(wd, None, 2, inputs_dir=data, n_rows=7, timeout=12.5)
    assert r.exit_reason == "ok" and pred.shape == (7, 2) and list((wd / "data_predict").iterdir()) == []
    assert fake.containers == {}  # every container removed after its inspect
    create = [cmd for cmd in fake.calls if cmd[1] == "create"][-1]
    assert f"type=bind,src={data},dst=/data,readonly" in create and create[-6:-3] == ["-s", "KILL", "43"]  # 12.5 + 30
    with pytest.raises(ValueError):
        sb.predict(wd, np.zeros((2, 3)), 2, inputs_dir=data, n_rows=2)
    with pytest.raises(ValueError):
        sb.train(wd, "x\n", np.zeros((5, 3)), np.zeros(5), 1, extra_files={"../evil.py": ""})
    with pytest.raises(ValueError):
        sandbox.Sandbox(launch="exec")


# create, start, inspect -----------------------------------------------------------------------------------------------
def test_create_start_inspect_rm_with_labels_deadline_and_the_slot_record(tmp_path, fake):
    slot = Slot()
    sb = sandbox.Sandbox(sandbox.Limits(train_seconds=300), image=IMG, root=tmp_path, name_prefix="bll-tok",
                         launch="create_start", labels={"bottomless.runner": "tok", "bottomless.slot": "1"},
                         on_container=slot.set_container)
    wd = sb.new_workdir()
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "ok" and (wd / "model" / "model.pkl").read_bytes() == b"model"
    assert fake.verbs() == ["image", "create", "start", "inspect", "rm"]
    create = fake.calls[1]
    name = create[create.index("--name") + 1]
    assert name.startswith(f"bll-tok-{wd.name}-train-") and slot.containers == [name] and fake.removed == [name]
    assert create[create.index("--log-driver") + 1] == "none"
    assert create[create.index("--entrypoint") + 1] == "/usr/bin/timeout"
    assert create[-7:] == [IMG, "-s", "KILL", "330", "python", "/harness/entry.py", "train"]  # limit 300 + 30
    assert "bottomless.runner=tok" in create and "bottomless.slot=1" in create
    assert r.extra["container"] == name and r.extra["oom_killed"] is False and r.extra["output_bytes"] == 0


def test_launch_failures_are_infrastructure_never_the_proposal_s(tmp_path, fake):
    sb = sandbox.Sandbox(image=IMG, root=tmp_path, launch="create_start")
    wd = sb.new_workdir()
    fake.create_fail = 1  # docker create refuses (its text names a host path: never shown)
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "launch_failed" and "Conflict" in r.extra["detail"] and r.stderr_tail == ""
    fake.behave = lambda c: {"started": False}  # created, never started (an OCI runtime error)
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "launch_failed" and "never started" in r.extra["detail"]
    fake.behave = lambda c: {}
    assert sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7).exit_reason == "ok"
    shutil.rmtree(wd / "model")  # a mount source removed before launch: Docker Desktop would create it silently
    n = len(fake.calls)
    r, pred = sb.predict(wd, np.zeros((4, 3)), 2)
    assert r.exit_reason == "launch_failed" and "mount check" in r.extra["detail"] and pred is None
    assert "create" not in [c[1] for c in fake.calls[n:]]  # refused before docker create
    fake.image = "sha256:" + "0" * 64  # the tag or ID resolves to another image
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "launch_failed" and "image" in r.extra["detail"]


def test_exit_125_from_a_started_container_is_the_proposal_s_own_error(tmp_path, fake):
    fake.behave = lambda c: {"rc": 125, "stderr": b"Traceback ...\nSystemExit: 125"}
    sb = sandbox.Sandbox(image=IMG, root=tmp_path, launch="create_start")
    r = sb.train(sb.new_workdir(), "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert (r.exit_reason, r.returncode) == ("error", 125) and "SystemExit" in r.stderr_tail
    assert "info" not in fake.verbs()  # no health probe: the inspected state says the container ran
    fake.behave = lambda c: {"rc": 137, "oom": True}
    r = sb.train(sb.new_workdir(), "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert (r.exit_reason, r.returncode, r.extra["oom_killed"]) == ("error", 137, True)


def test_the_output_and_out_folder_caps_kill_the_container(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(sandbox, "OUTPUT_CAP", 1 << 20)
    monkeypatch.setattr(sandbox, "OUT_DIR_CAP", 1 << 20)
    sb = sandbox.Sandbox(image=IMG, root=tmp_path, launch="create_start")
    fake.behave = lambda c: {"flood": 1 << 16}
    wd = sb.new_workdir()
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "output_flood" and r.extra["flood"] == "output" and r.extra["output_bytes"] > 1 << 20
    assert len(r.stdout_tail.encode()) <= sandbox.TAIL_BYTES and "kill" in fake.verbs()
    fake.behave = lambda c: {"fill": (1 << 20) + 1}
    r = sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "output_flood" and r.extra["flood"] == "out_dir"
    assert [p.name for p in wd.iterdir() if p.name.startswith("out_train-")] == []  # removed after the kill
    fake.behave = lambda c: {"hang": True}
    sb_t = sandbox.Sandbox(sandbox.Limits(train_seconds=0.2), image=IMG, root=tmp_path, launch="create_start")
    r = sb_t.train(sb_t.new_workdir(), "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "timeout" and r.returncode == 137
    fake.unhealthy_calls = 1  # timed out while the engine stopped answering: Docker's failure
    r = sb_t.train(sb_t.new_workdir(), "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "infra_error"


# SandboxEvaluator -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kit(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("infra")
    g = np.random.default_rng(0)
    X_all = g.normal(size=(LAY.n_rows, 4))
    X_tr = X_all[LAY.train_offset:LAY.priv_offset]
    tr = TrainRows(X_tr, (X_tr[:, 0] > 0).astype(np.int64))
    stream, _ = streams.open_stream(PUBLIC_TEST_KEY, "pilot", "test-infra", 0, "c" * 64, streams.inputs_hash(X_all),
                                    lambda: X_all, "infra", LAY, tmp / "streams")
    streams.ensure_stage(stream, 500)
    yield {"tmp": tmp, "train": tr, "stream": stream, "X_all": X_all}
    streams.release(stream, "infra")


def job(kit, tmp_path, **kw) -> Job:
    base = dict(label="pilot-test-d0-n200-F1-D1-K4-x", a=1, seed=11, train=kit["train"], n_classes=2,
                stream=kit["stream"], limits={"train_seconds": 60.0}, predict_time=PT, cv_seconds=90.0,
                artifact_dir=tmp_path / "artifacts" / "a0001", code="x = 1\n")
    base.update(kw)
    return Job(**base)


def new_ev(tmp_path, **kw) -> SandboxEvaluator:
    events = []
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0, on_event=events.append,
                          free_bytes=lambda p: 10 ** 15, **kw)
    ev.events = events
    return ev


def test_the_evaluator_fits_predicts_checks_purity_and_keeps_only_accepted_artifacts(kit, tmp_path, fake):
    ev, slot = new_ev(tmp_path), Slot(2)
    h = ev.begin(job(kit, tmp_path), slot)
    owner = records.read_json(h.root / "owner.json")
    assert owner["token"] == "tok" and owner["pid"] == records.self_identity()["pid"]
    fit = ev.fit(h)
    assert fit.status == "ok" and fit.artifact_path == str(tmp_path / "artifacts" / "a0001")
    assert not (h.root / "data_train" / "train.npz").exists()  # the training labels left with the container
    full = ev.predict(h, "full", None)
    assert full.status == "ok" and full.pred.shape == (LAY.n_rows, 2)
    assert full.timeout_s == rules.predict_timeout_s(LAY.n_rows, **PT) == 60.0  # the predict time rule's floor
    a = ev.predict(h, "A", 500)
    pos = np.arange(5)
    pur = ev.purity(h, "A", 500, pos, a.pred[pos], chunk_rows=137, tol=1e-5)
    assert pur.status == "ok" and pur.max_diff == 0.0
    bad = ev.purity(h, "A", 500, pos, a.pred[pos] + 0.1, chunk_rows=137, tol=1e-5)
    assert (bad.status, bad.kind) == ("failed", "impure")
    creates = [c for c in fake.calls if c[1] == "create"]
    stage_mounts = [m for c in creates for m in _values(c, "--mount") if "dst=/data" in m]
    assert f"type=bind,src={kit['stream'].stage_dir('full')},dst=/data,readonly" in stage_mounts
    assert all("bottomless.slot=2" in c and "bottomless.runner=tok" in c for c in creates)
    assert len(slot.containers) == len(creates)
    ev.end(h, keep_artifact=True)
    art = tmp_path / "artifacts" / "a0001"
    assert sorted(p.name for p in art.iterdir()) == ["model", "work"] and not h.root.exists()
    assert evaluator._sha256(art / "model" / "model.pkl") == fit.artifact_sha256
    h2 = ev.begin(job(kit, tmp_path, a=2, artifact_dir=tmp_path / "artifacts" / "a0002"), slot)
    assert ev.fit(h2).status == "ok"
    ev.end(h2, keep_artifact=False)
    assert not (tmp_path / "artifacts" / "a0002").exists() and not h2.root.exists()
    with pytest.raises(TypeError):
        ev.begin(job(kit, tmp_path, code=None, factory="x"), slot)
    with pytest.raises(ValueError):  # never under ref-hpo's work root
        SandboxEvaluator("tok", sandbox.WORK_ROOT / "x")


def test_proposal_failures_map_to_the_failure_table(kit, tmp_path, fake):
    ev = new_ev(tmp_path)
    cases = [({"rc": 1, "stderr": b"ValueError: boom"}, "train_error"), ({"rc": 125}, "train_error"),
             ({"rc": 137, "oom": True}, "train_error"), ({"rc": 0, "model": False}, "train_error")]
    for b, kind in cases:
        fake.behave = lambda c, b=b: b
        h = ev.begin(job(kit, tmp_path), Slot())
        r = ev.fit(h)
        assert (r.status, r.kind) == ("failed", kind), b
        ev.end(h, keep_artifact=False)
    fake.behave = lambda c: {"rc": 1} if c.mode == "predict" else {}
    h = ev.begin(job(kit, tmp_path), Slot())
    assert ev.fit(h).status == "ok"
    assert (ev.predict(h, "full", None).kind, ev.purity(h, "full", None, np.arange(3), np.zeros((3, 2)),
                                                         chunk_rows=137, tol=1e-5).kind) == ("predict_error", "impure")
    fake.behave = lambda c: {"pred": False} if c.mode == "predict" else {}
    assert ev.predict(h, "full", None).kind == "predict_error"  # no pred.npy
    ev.end(h, keep_artifact=False)
    assert ev.breaker.failures == 0 and not ev.docker_down  # none of these is Docker's


def test_the_cv_mode_runs_the_wrapper_with_the_proposal_in_two_containers(kit, tmp_path, fake):
    ev = new_ev(tmp_path)
    folds = cv_folds(PUBLIC_TEST_KEY, "pilot", "test-infra", 0, kit["train"].y)
    h = ev.begin(job(kit, tmp_path, code="PROPOSAL = 1\n"), Slot())
    seen = {}

    def behave(c):
        if c.mode == "train":
            seen["work"] = {p.name: p.read_text(encoding="utf-8") for p in c.mounts["/work"].iterdir()}
            seen["train_limit"] = c.cmd[-4]
        else:
            seen["data_rows"] = np.load(c.mounts["/data"] / "inputs.npy").shape[0]
            seen["chunk"] = c.env["CHUNK_ROWS"]
        return {}

    fake.behave = behave
    r = ev.cv(h, folds)
    assert r.status == "ok" and r.pred.shape == (LAY.train, 2)
    assert seen["work"]["proposal.py"] == "PROPOSAL = 1\n" and seen["work"]["train.py"] == cvwrap.render(folds, 2)
    assert seen["train_limit"] == "120" and seen["data_rows"] == LAY.train and seen["chunk"] == str(LAY.train)
    fake.behave = lambda c: {"hang": True} if c.mode == "train" else {}
    h_t = ev.begin(job(kit, tmp_path, a=3, cv_seconds=0.2), Slot())
    assert ev.cv(h_t, folds).kind == "cv_timeout"
    ev.end(h_t, keep_artifact=False)
    fake.behave = lambda c: {"rc": 1, "stderr": b"KeyError: x"} if c.mode == "train" else {}
    r = ev.cv(h, folds)
    assert (r.kind, "KeyError" in r.stderr) == ("cv_error", True)
    fake.behave = lambda c: {"rc": 1} if c.mode == "predict" else {}
    assert ev.cv(h, folds).kind == "cv_invalid"
    ev.end(h, keep_artifact=False)


def test_the_cv_wrapper_template():
    folds = np.array([0, 1, 2, 3, 4, 0, 1], dtype=np.int8)
    text = cvwrap.render(folds, 3)
    m = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', text)
    assert np.array_equal(np.frombuffer(__import__("base64").b64decode(m.group(1)), dtype=np.int8), folds)
    assert "_K = 3" in text and "/work/proposal.py" in text
    compile(text, "train.py", "exec")  # compile only, never run on the host
    from harness import prompt

    assert prompt.leaks(text) == [] and prompt.leaks(Path(cvwrap.__file__).read_text(encoding="utf-8")) == []
    for bad in ((np.array([], dtype=np.int8), 2), (np.array([0, -1]), 2), (folds, 1)):
        with pytest.raises(ValueError):
            cvwrap.render(*bad)


def test_the_circuit_breaker_and_an_unhealthy_engine(kit, tmp_path, fake):
    now = [0.0]
    ev = new_ev(tmp_path, breaker=Breaker(clock=lambda: now[0]))
    h = ev.begin(job(kit, tmp_path), Slot())
    for t, down in ((0.0, False), (1000.0, False), (1900.0, False), (1900.0, True)):
        now[0] = t  # at 1900 s the first failure (0 s) is past the 30-minute window
        fake.create_fail = 1
        r = ev.fit(h)  # the failure that trips the breaker is docker_down itself: its loop waits (DF-02)
        assert (r.status, r.kind, ev.docker_down) == ("infra", "docker_down" if down else "launch_failed", down), t
    n = len(fake.calls)
    r = ev.fit(h)
    assert (r.status, r.kind) == ("infra", "docker_down") and len(fake.calls) == n  # no container starts
    assert ev.predict(h, "full", None).kind == "docker_down" and ev.cv(h, np.zeros(LAY.train)).kind == "docker_down"
    assert [e["event"] for e in ev.events].count("docker_down") == 1
    ev.recover()
    assert not ev.docker_down and ev.breaker.failures == 0 and ev.fit(h).status == "ok"
    fake.behave = lambda c: {"inspect_fails": True}  # the engine went away mid-run
    fake.unhealthy_calls = 1
    r = ev.predict(h, "full", None)
    assert (r.status, r.kind) == ("infra", "docker_down") and ev.docker_down and "infra_error" in r.detail
    ev.end(h, keep_artifact=False)


def test_the_disk_floor_stops_containers_before_they_start(kit, tmp_path, fake):
    free = [10 ** 15]
    ev = SandboxEvaluator("tok", tmp_path / "w", disk_floor_gb=30.0, free_bytes=lambda p: free[0])
    h = ev.begin(job(kit, tmp_path), Slot())
    free[0] = int(30e9 + 3 * sandbox.OUT_DIR_CAP) - 1  # §5.8: 30 GB + 3 x the /out cap
    r = ev.fit(h)
    assert (r.status, r.kind) == ("infra", "disk_low") and "create" not in fake.verbs()
    free[0] = 10 ** 15
    assert ev.fit(h).status == "ok"
    ev.end(h, keep_artifact=False)


def test_a_loop_waits_out_docker_down_and_never_asks_its_proposer_again(loop_data, tmp_path, fake, monkeypatch):
    """§8.5 and §11: an unhealthy engine pauses the loop (its slot released), the gate probes the engine, the
    attempt runs again from its stored reply: the proposer is asked once per attempt."""
    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                          free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4}, evaluator=ev)
    tripped = []

    def behave(c):
        if c.mode == "train" and "-a1-" in c.name and not tripped:
            tripped.append(c.name)
            fake.unhealthy_calls = 1
            return {"inspect_fails": True}
        return {}

    fake.behave = behave
    probes = []

    def gate():  # what the runner's gate does while docker_down (runner.Session._docker_wait)
        if ev.docker_down:
            probes.append(1)
            if ev.probe():
                ev.recover()
        return None

    kit_.env.gate = gate
    from harness.proposer import make_proposer

    prop = make_proposer(kit_.spec.proposer)
    info = kit_.loop(prop).run()
    assert info["exit_reason"] == "done" and tripped and probes
    assert prop.calls.count(1) == 1  # the attempt that met docker_down was not asked again
    assert any(e["event"] == "infra_wait" and e["reason"] == "docker" for e in kit_.events)
    recs = kit_.records()
    assert [r["a"] for r in recs] == list(range(len(recs))) and recs[1]["status"] == "valid"


# orphans --------------------------------------------------------------------------------------------------------------
def test_orphan_clean_up_touches_only_dead_owners_bll_containers_and_folders(tmp_path, fake):
    me = records.self_identity()
    dead = (me["pid"], me["created"] + 1)  # this pid with another creation time: a dead (reused-pid) owner
    fake.ps_lines = [f"bll-old-a1-train-abc\t{dead[0]}\t{dead[1]}",
                     f"bll-live-a1-train-abc\t{me['pid']}\t{me['created']}",
                     f"bl-train-xyz\t{dead[0]}\t{dead[1]}",  # ref-hpo's prefix: never touched
                     "bll-nolabel-a1-train-abc\t\t"]  # no comparable owner: fail closed
    work = tmp_path / "LOCAL" / "loops" / "work"
    for name, owner in (("deadwd", {"pid": dead[0], "created": dead[1]}), ("livewd", me), ("noowner", None)):
        (work / name).mkdir(parents=True)
        if owner is not None:
            (work / name / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
    removed, events = [], []
    out = remove_orphans(work, events.append, remove_container=removed.append)
    assert removed == ["bll-old-a1-train-abc"] and out["containers_removed"] == removed
    assert out["left"] == ["bll-nolabel-a1-train-abc"] and out["folders_removed"] == ["deadwd"]
    assert sorted(p.name for p in work.iterdir()) == ["livewd", "noowner"]
    ps = next(c for c in fake.calls if c[1] == "ps")
    assert ps[ps.index("--filter") + 1] == "label=bottomless.runner"
    with pytest.raises(ValueError):
        remove_orphans(sandbox.WORK_ROOT)


# the runner -----------------------------------------------------------------------------------------------------------
class _DownEvaluator:
    def __init__(self, up_after: int):
        self.docker_down, self.up_after, self.probes = True, up_after, 0

    def probe(self):
        self.probes += 1
        return self.probes >= self.up_after

    def recover(self):
        self.docker_down = False


def test_the_runner_waits_for_docker_and_then_gives_up(loop_data, tmp_path):
    from loop_fakes import config_dict, roots

    s = runner.Session(config.parse_config(config_dict()), "dw", runner.Options(fake_sandbox=True), roots(tmp_path),
                       loop_data)
    s.docker_probe_s, s.docker_max_s = 0.001, 10.0
    s.evaluators["sandbox"] = ev = _DownEvaluator(up_after=3)
    assert s.gate() is None and ev.probes == 3 and not ev.docker_down
    s.docker_max_s = 0.05
    s.evaluators["sandbox"] = ev = _DownEvaluator(up_after=10 ** 9)
    assert s.gate() == "docker unavailable" and s.docker_failed
    assert s.gate() == "docker unavailable"  # every loop then stops
    assert "docker unavailable" in runner.EXIT_PRIORITY and "tier mismatch" not in runner.EXIT_PRIORITY  # B1


def test_the_runner_checks_the_image_tag(fake):
    fake.image = IMG
    assert runner.check_image() == IMG
    fake.image = "sha256:" + "1" * 64
    with pytest.raises(runner.RunRefused, match="not the approved"):
        runner.check_image()
    fake.image = ""
    with pytest.raises(runner.RunRefused, match="missing"):
        runner.check_image()


def test_the_paid_run_gate(tmp_path, monkeypatch):
    from harness.redteam import attacks

    root = tmp_path / "redteam"
    monkeypatch.delattr(attacks, "EXPECTED", raising=False)
    with pytest.raises(runner.RunRefused, match="no expected attack set"):  # fail closed until §9.2 declares it
        runner.redteam_gate(root, host=stand_in_host())
    expected = {"train": ["a", "b"], "predict-stream": ["a"]}
    monkeypatch.setattr(attacks, "EXPECTED", expected, raising=False)
    with pytest.raises(runner.RunRefused, match="no record of the n100 under"):
        runner.redteam_gate(root, host=stand_in_host())
    good = {"run_id": "rt1", "passed": True, "real_engine": True, "git_dirty_tracked": False,
            "git_untracked_code": False, "image_id": IMG, "redteam_hash": config.redteam_hash(),
            "attacks_by_mode": {"train": ["b", "a"], "predict-stream": ["a"]}, "git_commit": "c"}
    for i, (k, v, why) in enumerate((("passed", False, "not passed"), ("real_engine", False, "fake docker engine"),
                                     ("git_dirty_tracked", True, "tracked changes"),
                                     ("git_untracked_code", None, "untracked code"),
                                     ("image_id", "sha256:" + "2" * 64, "another image"),
                                     ("redteam_hash", "0" * 64, "redteam_hash"),
                                     ("attacks_by_mode", {"train": ["a"]}, "another attack set"))):
        d = root / f"bad{i}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({**good, "run_id": f"bad{i}", k: v}), encoding="utf-8")
        with pytest.raises(runner.RunRefused, match=re.escape(why)):
            runner.redteam_gate(root, host=stand_in_host())
        shutil.rmtree(d)
    (root / "rt1").mkdir()
    (root / "rt1" / "meta.json").write_text(json.dumps(good), encoding="utf-8")
    assert runner.redteam_gate(root, host=stand_in_host())["redteam_run_id"] == "rt1"


# review fixes (step 4) ------------------------------------------------------------------------------------------------
def test_a_container_still_running_when_start_returns_is_docker_s_failure(kit, tmp_path, fake):
    """DF-05/BRK-5: ``docker start -a`` ended (its CLI or attach broke) while inspect still says running: the
    container is killed and the result is infra_error, never the proposal's train_error."""
    fake.behave = lambda c: {"running": True, "rc": 1, "model": False}
    sb = sandbox.Sandbox(image=IMG, root=tmp_path, launch="create_start")
    r = sb.train(sb.new_workdir(), "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert r.exit_reason == "infra_error" and "running" in r.extra["detail"]
    assert fake.verbs()[-3:] == ["inspect", "kill", "rm"]
    ev = new_ev(tmp_path)
    h = ev.begin(job(kit, tmp_path), Slot())
    res = ev.fit(h)
    assert (res.status, res.kind) == ("infra", "infra_error") and ev.breaker.failures == 0 and not ev.docker_down
    ev.end(h, keep_artifact=False)


@pytest.mark.parametrize("stderr,want", [
    ("[harness] fit_seconds=0.120 model_bytes=900\n", 0.12),
    ("[harness] fit_seconds=0.120 model_bytes=900\n[harness] fit_seconds=1..2\n[harness] fit_seconds=.\n", 0.12),
    ("[harness] fit_seconds=1..2\n", None), ("[harness] fit_seconds=.", None), ("[harness] fit_seconds=1e999", None),
    ("", None)])
def test_a_forged_fit_seconds_line_is_parsed_totally(stderr, want):
    """BRK-1: the value is untrusted (the proposal can print anything after entry.py's line); it never raises."""
    assert evaluator.untrusted_fit_seconds(stderr) == want


def test_a_forged_fit_seconds_line_never_stops_a_loop(loop_data, tmp_path, fake):
    """BRK-1 at the loop: a malformed forgery after entry.py's line used to raise out of fit and stop the loop for
    good (every resume re-ran the same attempt)."""
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                          free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4}, evaluator=ev)
    forged = b"[harness] fit_seconds=0.120 model_bytes=900\n[harness] fit_seconds=.\n[harness] fit_seconds=1..2\n"
    fake.behave = lambda c: {"stderr": forged} if c.mode == "train" and "-a1-" in c.name else {}
    info = kit_.loop().run()
    recs = kit_.records()
    assert info["exit_reason"] == "done" and recs[1]["status"] == "valid"
    assert recs[1]["untrusted_fit_seconds"] == 0.12


def test_floods_through_the_evaluator_map_to_the_failure_table(kit, tmp_path, fake, monkeypatch):
    """DF-09 (1), DF-06/SI-05, B4: an output flood is output_flood for fit and predict, impure for the purity
    container, and output_flood at stage cv for either CV container, shown with the text of every other flood (kind
    only, no stderr); none of them is Docker's."""
    from harness import prompt

    monkeypatch.setattr(sandbox, "OUTPUT_CAP", 1 << 16)
    monkeypatch.setattr(sandbox, "OUT_DIR_CAP", 1 << 16)
    ev = new_ev(tmp_path)
    fake.behave = lambda c: {"flood": 1 << 12, "stderr": b"x\n"} if c.mode == "train" else {}
    h = ev.begin(job(kit, tmp_path), Slot())
    assert ev.fit(h).kind == "output_flood"
    ev.end(h, keep_artifact=False)
    fake.behave = lambda c: {"flood": 1 << 12} if c.mode == "predict" else {}
    h = ev.begin(job(kit, tmp_path, a=2), Slot())
    assert ev.fit(h).status == "ok"
    assert ev.predict(h, "full", None).kind == "output_flood"
    pur = ev.purity(h, "full", None, np.arange(3), np.zeros((3, 2)), chunk_rows=137, tol=1e-5)
    assert (pur.status, pur.kind) == ("failed", "impure")
    fake.behave = lambda c: {"fill": (1 << 16) + 1} if c.mode == "predict" else {}
    assert ev.predict(h, "full", None).kind == "output_flood"  # the /out folder past its cap
    folds = cv_folds(PUBLIC_TEST_KEY, "pilot", "test-infra", 0, kit["train"].y)
    for side in ("train", "predict"):
        fake.behave = lambda c, side=side: {"flood": 1 << 12, "stderr": b"KeyError: x\n"} if c.mode == side else {}
        r = ev.cv(h, folds)
        assert (r.status, r.kind, r.stderr) == ("failed", "output_flood", ""), side
        shown, _ = prompt.shown_failed(3, "s", "cv", r.kind, stderr="KeyError: x")
        assert shown["details"] is None and shown["line"].endswith("failed: the proposal wrote too much output"), side
        rec = records.new_record(a=3, proposer_kind="scripted", status="failed", failure_stage="cv",
                                 failure_kind="output_flood", accepted=False)
        assert records.check_record(rec) is rec  # §3.4: output_flood is a cv-stage kind
    ev.end(h, keep_artifact=False)
    assert ev.breaker.failures == 0 and not ev.docker_down


def test_every_container_mounts_exactly_its_declared_mounts_with_their_read_only_flags(kit, tmp_path, fake):
    """DF-09 (4), §9.1 item 1: the --mount arguments of every container the evaluator creates equal its mode's
    MOUNTS (destinations and read-only flags), and the pre-launch check refuses a flag that differs."""
    ev = new_ev(tmp_path)
    h = ev.begin(job(kit, tmp_path), Slot())
    assert ev.fit(h).status == "ok"
    pred = ev.predict(h, "full", None).pred
    assert ev.predict(h, "A", 500).status == ev.predict(h, "B", 500).status == "ok"
    assert ev.purity(h, "full", None, np.arange(5), pred[:5], chunk_rows=137, tol=1e-5).status == "ok"
    assert ev.cv(h, cv_folds(PUBLIC_TEST_KEY, "pilot", "test-infra", 0, kit["train"].y)).status == "ok"
    ev.end(h, keep_artifact=False)
    seen = set()
    for c in (c for c in fake.calls if c[1] == "create"):
        name = c[c.index("--name") + 1]
        key = ("cv_" if "-cv-" in name else "") + c[-1]
        got = {(m.split("dst=")[1].split(",")[0], m.endswith(",readonly")) for m in _values(c, "--mount")}
        assert got == {(dst, ro) for dst, ro, _ in evaluator.MOUNTS[key]}, name
        seen.add(key)
    assert seen == {"train", "predict", "cv_train", "cv_predict"}
    assert {(d, ro) for d, ro, _ in evaluator.MOUNTS["purity"]} == {(d, ro) for d, ro, _ in evaluator.MOUNTS["predict"]}
    flags = {"/work": True, "/model": True, "/data": False, "/out": False}  # /data writable: refused
    with pytest.raises(streams.MountMismatch, match="read-only"):
        evaluator.check_mounts("predict", {d: tmp_path for d in flags}, flags)


def test_a_read_only_leftover_in_out_never_blocks_the_next_container(kit, tmp_path, fake, monkeypatch):
    """SI-02/BRK-4: each container gets a fresh /out folder, and what a container leaves there (even a file with the
    read-only attribute) is removed or recorded, never a launch failure of the next container. A dead owner's work
    folder holding such a file is removed; one that cannot be removed is reported as left and keeps its owner.json."""
    ev = new_ev(tmp_path)
    fake.behave = lambda c: {"readonly": "stuck.bin"} if c.mode == "predict" else {}
    h = ev.begin(job(kit, tmp_path), Slot())
    assert ev.fit(h).status == "ok"
    full = ev.predict(h, "full", None)
    pur = ev.purity(h, "full", None, np.arange(5), full.pred[:5], chunk_rows=137, tol=1e-5)
    assert full.status == pur.status == "ok" and ev.breaker.failures == 0
    outs = [m.split("src=")[1].split(",dst=")[0] for c in fake.calls if c[1] == "create"
            for m in _values(c, "--mount") if "dst=/out" in m]
    assert len(outs) == 3 and len(set(outs)) == 3  # a fresh /out folder per container
    assert [p.name for p in h.root.iterdir() if p.name.startswith("out_")] == []  # removed, read-only file and all
    ev.end(h, keep_artifact=False)
    assert not h.root.exists()
    me = records.self_identity()
    work = tmp_path / "w2"
    for name in ("deadwd", "stuckwd"):
        (work / name / "out_predict-x").mkdir(parents=True)
        (work / name / "owner.json").write_text(json.dumps({"pid": me["pid"], "created": me["created"] + 1}),
                                                encoding="utf-8")
        f = work / name / "out_predict-x" / "stuck.bin"
        f.write_bytes(b"x")
        os.chmod(f, stat.S_IREAD)
    real = sandbox.remove_hard
    monkeypatch.setattr(sandbox, "remove_hard",
                        lambda p: False if "stuckwd" in str(p) and Path(p).name != "owner.json" else real(p))
    out = remove_orphans(work, remove_container=lambda n: None)
    assert out["folders_removed"] == ["deadwd"] and out["left"] == ["stuckwd"]
    assert not (work / "deadwd").exists() and (work / "stuckwd" / "owner.json").exists()
    monkeypatch.setattr(sandbox, "remove_hard", real)
    assert remove_orphans(work, remove_container=lambda n: None)["folders_removed"] == ["stuckwd"]


def test_the_launch_failure_that_trips_the_breaker_makes_its_loop_wait(loop_data, tmp_path, fake, monkeypatch):
    """DF-02, §8.5: three launch failures in one attempt (the first evaluation and its two retries): the third trips
    the breaker, so the loop waits at the gate and runs the attempt again, instead of ending 'paused:
    infrastructure'."""
    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                          free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 1, "max_attempts": 3}, evaluator=ev)
    probes = []

    def gate():
        if ev.docker_down:
            probes.append(1)
            if ev.probe():
                ev.recover()
        return None

    kit_.env.gate = gate
    fake.create_fail = 3
    info = kit_.loop().run()
    assert info["exit_reason"] == "done" and probes
    waits = [e for e in kit_.events if e["event"] == "infra_wait"]
    infra = [e for e in kit_.events if e["event"] == "infra"]
    assert [w["reason"] for w in waits] == ["docker"]
    assert [e["kind"] for e in infra] == ["launch_failed", "launch_failed", "docker_down"]
    recs = kit_.records()
    assert recs[1]["status"] == "valid"
    # B3: the replay can flag the attempt re-run after infrastructure conditions, and how far the discarded ones got
    assert (recs[1]["evaluations_discarded"], recs[1]["stage_reached"]) == (3, "train")
    assert (recs[0]["evaluations_discarded"], recs[0]["stage_reached"]) == (0, None)
    assert [e["stage_reached"] for e in infra] == ["train"] * 3


def test_the_stage_a_discarded_evaluation_reached():
    """B3: "scored" once V exists (purity, CV, completion and near-δ containers run after scoring), "predict" once
    fitted, else "train"."""
    o = loop._Outcome()
    assert [loop.discarded_stage(op, None) for op in ("fit", "predict")] == ["train", "predict"]
    assert loop.discarded_stage("predict", o) == "predict"
    o.fields["V_ll"] = 0.5
    assert [loop.discarded_stage(op, o) for op in ("purity", "cv", "predict")] == ["scored"] * 3


def test_a_discarded_predict_is_recorded_as_reaching_predict(loop_data, tmp_path, fake, monkeypatch):
    """DF-17, B3 through a loop: the predict container of attempt 1 is refused for disk once (the fit ran); the loop
    waits, re-runs the attempt, and its record says one evaluation was discarded after reaching predict."""
    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                          free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 1, "max_attempts": 2}, evaluator=ev)  # builds the starter first
    real_ready, hit = ev._ready, []

    def ready(op):
        if op == "predict" and not hit:
            hit.append(op)
            return evaluator.EvalResult(op, "infra", "disk_low", "test: disk low before predict")
        return real_ready(op)

    ev._ready = ready
    info = kit_.loop().run()
    recs = kit_.records()
    assert info["exit_reason"] == "done" and hit and recs[1]["status"] == "valid"
    assert (recs[1]["evaluations_discarded"], recs[1]["stage_reached"]) == (1, "predict")


def test_discarded_evaluations_survive_a_session_boundary(loop_data, tmp_path, fake, monkeypatch):
    """RT-06/BRK4b-10, B3: session 1 discards three evaluations of attempt 1 and ends ("docker unavailable") with
    the attempt pending; session 2 (a new evaluator and Loop) re-runs it. The committed record still counts the three
    discards and their CPU, so the replay can flag the attempt."""
    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    work = tmp_path / "LOCAL" / "loops" / "work"
    ev = SandboxEvaluator("tok", work, disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 1, "max_attempts": 2}, evaluator=ev)
    kit_.env.gate = lambda: "docker unavailable" if ev.docker_down else None
    fake.create_fail = 3
    info = kit_.loop().run()
    assert info["exit_reason"] == "docker unavailable" and len(kit_.records()) == 1
    tally = records.read_json(kit_.loop_dir() / "attempts" / "a0001" / loop.DISCARDED)
    assert (tally["n"], tally["stage"]) == (3, "train")
    kit_.env.evaluator = SandboxEvaluator("tok2", work, disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    kit_.env.gate = lambda: None
    info = kit_.loop().run()
    recs = kit_.records()
    assert info["exit_reason"] == "done" and recs[1]["status"] == "valid"
    assert (recs[1]["evaluations_discarded"], recs[1]["stage_reached"]) == (3, "train")


def test_persistent_launch_failures_end_the_session_docker_unavailable(loop_data, tmp_path, fake, monkeypatch):
    """BRK-7: `docker info` stays healthy while every create fails, so the gate's probe clears the breaker each time;
    a re-trip within docker_max_s of clearing continues the same outage, so the session ends 'docker unavailable'
    after one outage deadline instead of cycling."""
    from loop_fakes import config_dict, roots

    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                          free_bytes=lambda p: 10 ** 15)
    kit_ = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4}, evaluator=ev)
    s = runner.Session(config.parse_config(config_dict()), "pl", runner.Options(fake_sandbox=True),
                       roots(tmp_path / "s"), loop_data)
    s.evaluators["sandbox"] = ev
    s.docker_probe_s, s.docker_max_s = 0.01, 0.5
    calls = []

    def gate():
        calls.append(1)
        return s.gate()

    kit_.env.gate = gate
    fake.create_fail = 10 ** 6
    info = kit_.loop().run()
    assert info["exit_reason"] == "docker unavailable" and s.docker_failed and len(calls) < 2000
    assert sum(e["event"] == "infra_wait" for e in kit_.events) >= 2  # it recovered and re-tripped within the outage


def test_a_loop_that_meets_disk_low_waits_at_the_gate_until_disk_recovers(loop_data, tmp_path, fake, monkeypatch):
    """DF-04/BRK-2, §5.8: one floor. Between 30 GB and 30 GB + 3 x the /out cap the evaluator refuses containers and
    the session's disk_low is set as well, so the loop waits at the gate once instead of re-running the attempt every
    INFRA_WAIT_S while the gate says disk is fine."""
    from loop_fakes import config_dict, roots

    monkeypatch.setattr(loop, "INFRA_WAIT_S", 0.01)
    monkeypatch.setattr(runner, "free_disk_gb", lambda p: 10.0 ** 6)  # the raw records' volume is fine
    s = runner.Session(config.parse_config(config_dict()), "dl", runner.Options(fake_sandbox=True),
                       replace(roots(tmp_path / "s"), disk_floor_gb=30.0), loop_data)
    seen = []
    s.event = seen.append
    free = {"bytes": 10 ** 15, "low": 0}

    def free_bytes(p):
        if free["low"] > 0:
            free["low"] -= 1
            return int(31e9)
        return free["bytes"]

    ev = SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=30.0, free_bytes=free_bytes,
                          on_event=s._sandbox_event)
    s.evaluators["sandbox"] = ev
    free["bytes"] = int(31e9)
    assert ev.disk_short() and s._disk_low_now()
    free["bytes"] = int(30e9 + 3 * sandbox.OUT_DIR_CAP)
    assert ev.disk_short() is None and not s._disk_low_now()
    free["bytes"] = 10 ** 15
    kit_ = LoopKit(tmp_path, loop_data, {"K": 1, "max_attempts": 2}, evaluator=ev)
    s.disk_poll_s = 0.01
    kit_.env.gate = s.gate
    free["low"] = 20
    info = kit_.loop().run()
    assert info["exit_reason"] == "done" and not s.disk_low
    assert [e["reason"] for e in kit_.events if e["event"] == "infra_wait"] == ["disk"]  # waited once, no cycling
    assert sum(e.get("event") == "disk_low" for e in seen) == 1


def test_the_starter_build_retries_launch_failures_and_waits_out_docker_down(loop_data, tmp_path, fake):
    """DF-03/BRK-6: the starter cache built in the real sandbox follows the loop's infrastructure rule: launch
    failures are retried twice, then StarterPaused ('paused: infrastructure'); docker_down is waited out at the gate
    with the slot released; the gate's exit reason ends the build. Never StarterFailed for Docker's failures."""
    from harness import starter

    kit_ = LoopKit(tmp_path, loop_data, {"K": 1})  # data, stream and slots (its own starter on the fake sandbox)
    sp = kit_.spec

    def build(ev, raw, **kw):
        return starter.starter_cache(kit_.dd, kit_.stream, loop_data.key, ev, kit_.slots, raw, limits=sp.limits,
                                     predict_time=sp.predict_time, cv_seconds=sp.cv_seconds,
                                     work_root=tmp_path / "LOCAL" / "loops" / "work", wait_s=0.01, **kw)

    def sandbox_ev(breaker):
        return SandboxEvaluator("tok", tmp_path / "LOCAL" / "loops" / "work", disk_floor_gb=0.0,
                                free_bytes=lambda p: 10 ** 15, breaker=breaker)

    ev = sandbox_ev(Breaker(n=100))
    events = []
    fake.create_fail = 2
    cache = build(ev, tmp_path / "raw-a", on_event=events.append)
    assert cache.meta["evaluator"] == "sandbox"
    assert [e["kind"] for e in events if e.get("event") == "starter_infra"] == ["launch_failed"] * 2
    fake.create_fail = 3
    with pytest.raises(starter.StarterPaused) as e:
        build(ev, tmp_path / "raw-b")
    assert e.value.exit_reason == "paused: infrastructure"
    ev2 = sandbox_ev(Breaker())
    held = []

    def gate():
        held.append(kit_.slots.in_use())
        if ev2.docker_down and ev2.probe():
            ev2.recover()
        return None

    fake.create_fail = 3  # the third trips the breaker: a wait at the gate, not a third retry
    assert build(ev2, tmp_path / "raw-c", gate=gate).meta["evaluator"] == "sandbox"
    assert held and set(held) == {0}  # the slot was released while waiting
    fake.create_fail = 3
    with pytest.raises(starter.StarterPaused) as e:
        build(ev2, tmp_path / "raw-d", gate=lambda: "docker unavailable")
    assert e.value.exit_reason == "docker unavailable"


def test_an_llm_loop_runs_on_the_sandbox_evaluator_once_the_paid_run_gate_passes(loop_data, tmp_path, fake,
                                                                                   monkeypatch):
    """DF-09 (3), §9.1 items 7-8: with a red-team meta that passes the (real) paid-run gate, the paid session builds
    SandboxEvaluator for its llm loop and runs it through the fake docker CLI under the runner's bll-<token> names."""
    from harness import llm
    from harness.proposer import LLMProposer
    from harness.redteam import attacks
    from loop_fakes import DS_PROPOSER, FAKE_KEY, FakeAPI, chat_body, config_dict, fixture_reply, roots

    expected = {"train": ["a"]}
    monkeypatch.setattr(attacks, "EXPECTED", expected, raising=False)
    rt = tmp_path / "redteam" / "rt-ok"
    rt.mkdir(parents=True)
    (rt / "meta.json").write_text(json.dumps({
        "run_id": "rt-ok", "passed": True, "real_engine": True, "git_dirty_tracked": False,
        "git_untracked_code": False, "image_id": IMG, "redteam_hash": config.redteam_hash(),
        "attacks_by_mode": expected, "git_commit": "c"}), encoding="utf-8")
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "test", "git_dirty_tracked": False,
                                                               "git_untracked_code": False})
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        FakeAPI((), default=("body", chat_body(content=fixture_reply("valid_logistic_c.md")))))
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env",
                  redteam=tmp_path / "redteam")
    cfg = config.parse_config(config_dict(K=1, max_attempts=2, proposer=DS_PROPOSER, max_usd=5.0))
    s = runner.Session(cfg, "llm-sb", runner.Options(), rts, loop_data)
    s.proposer_factory = lambda spec: LLMProposer(spec.proposer, s.budget, s.keys[spec.proposer.provider],
                                                  sleep=lambda _: None, pause_s=0.0)
    out = s.run()
    assert out["exit_reason"] == "done" and isinstance(s.evaluators["sandbox"], SandboxEvaluator)
    creates = [c for c in fake.calls if c[1] == "create"]
    assert creates and all(c[c.index("--name") + 1].startswith(f"bll-{s.token}-") for c in creates)
    meta = records.read_json(rts.committed / "llm-sb" / "meta.json")
    assert meta["start"]["redteam_run_id"] == "rt-ok" and meta["start"]["evaluator"] == "sandbox"
    records.close_jsonl()
