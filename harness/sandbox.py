"""Host-side sandbox runner: train and predict containers with no network and hard resource limits.

Only the files a mode needs are mounted. The repo, ``private/`` and the scorer's state are never
mounted. The scorer never unpickles anything a container produces: only ``pred.npy`` comes back, and it
is loaded with ``allow_pickle=False`` and validated.

Every addition for the loop harness (design §2.2) is opt-in; the defaults keep the behaviour ref-hpo's replays rely
on (``docker run --rm`` under the ``bl-`` prefix, the same command line, the same results):
- ``Sandbox(..., name_prefix, launch)``: the container name prefix, and ``launch="create_start"`` (§8.5): before
  each container the image ID and every mount source's file list are checked (``mount_check``, else the files this
  sandbox wrote; a failure is ``launch_failed``); ``docker create`` with a unique name, the ``labels``,
  ``--log-driver none`` and an in-container deadline (``--entrypoint /usr/bin/timeout`` with ``-s KILL <limit + 30>
  python /harness/entry.py <mode>``); ``on_container(name)`` (the CPU slot record); ``docker start -a`` through
  ``Popen`` with two reader threads that keep the last ``TAIL_BYTES`` of each stream and count every byte; a
  watcher of the ``/out`` folder's size every ``WATCH_S``; past ``OUTPUT_CAP`` bytes of output or ``OUT_DIR_CAP``
  bytes in ``/out`` the container is killed (``output_flood``), and at the host-side limit too (``timeout``); then
  ``docker inspect`` of its ``State``: a container that never started is ``launch_failed`` (Docker's failure, never
  the proposal's), and one still running when ``start -a`` ended is killed and is ``infra_error`` (the CLI or its
  attach failed); otherwise ``ExitCode`` and ``OOMKilled`` are the container's own, so exit code 125 from a
  started container is an ordinary error; then ``docker rm -f``. Docker's own CLI text goes to ``extra["detail"]``
  only (host-side, never shown). Container names use ``name_tag`` (if given) in place of the work folder's name, so a
  caller can give folders opaque names and containers readable ones. Each container gets its own fresh, empty
  ``/out`` folder, removed after it with
  ``remove_hard`` (read-only attributes cleared), so nothing one container leaves can fail the next one's mount
  check; a folder that cannot be removed is recorded in ``extra["out_left"]`` (host-side).
- ``predict(..., inputs_dir, n_rows, timeout)``: a folder mounted read-only at ``/data`` as it is (the cached
  stream's stage folder; nothing is written), and a per-call time limit.
- ``train(..., extra_files)``: more files in ``/work`` (the CV wrapper's ``proposal.py``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

IMAGE = "bottomless-sandbox:dev"  # pinned by digest once built; the digest goes into meta.json
WORK_ROOT = Path(tempfile.gettempdir()) / "bottomless-sandbox"
TAIL_BYTES = 20_000
MAX_MODEL_BYTES = 256 * 1024 * 1024
LAUNCHES = ("run", "create_start")
OUTPUT_CAP = 256 * 1024 * 1024  # §8.5: stdout + stderr of one container
OUT_DIR_CAP = 1024 ** 3  # §8.5: its /out folder (a model is at most 256 MB, pred.npy at most 25 MB at k = 3)
WATCH_S = 2.0  # the /out size watcher's period
POLL_S = 0.2
DEADLINE_GRACE_S = 30.0  # §2.2: the in-container deadline is the host-side limit + 30 s
NEVER_STARTED = "0001-01-01T00:00:00Z"  # docker inspect's StartedAt of a container that never started
ENTRY = ("python", "/harness/entry.py")


def _regular_file(path: Path, max_bytes: int) -> bool:
    """True only for a real file no larger than max_bytes: not a symlink, directory or reparse point.

    Uses lstat and never follows links. A container can leave special files in its output mount (for
    example a Linux symlink, which Windows sees as an inaccessible reparse point); they must not crash
    the harness (red-team finding, 2026-10-01).
    """
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size <= max_bytes


def _remove(path: Path) -> None:
    """Best-effort removal of anything a container left behind, without following links."""
    try:
        if stat.S_ISDIR(os.lstat(path).st_mode):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.unlink(path)
    except OSError:
        pass  # left for cleanup(); never followed or read


def _writable_retry(fn, path, _exc=None) -> None:
    """``shutil.rmtree``'s onexc: clear the read-only attribute and try once more (a container's ``chmod a-w``
    through Docker Desktop's bind mount sets it, and Windows then refuses the delete). A failure is left; the caller
    reports what is still there."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        fn(path)
    except OSError:
        pass


def remove_hard(path: Path) -> bool:
    """Remove a file or folder a container wrote, clearing read-only attributes and never following links or reparse
    points; True if nothing is left at ``path``. Used by ``launch="create_start"`` and its callers only (the default
    launch keeps ``_remove``)."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    reparse = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if stat.S_ISDIR(st.st_mode) and not reparse:
        shutil.rmtree(path, onexc=_writable_retry)
    else:
        try:
            (os.rmdir if stat.S_ISDIR(st.st_mode) else os.unlink)(path)  # a link to a folder: the link only
        except OSError:
            _writable_retry(os.rmdir if stat.S_ISDIR(st.st_mode) else os.unlink, path)
    return not os.path.lexists(path)


@dataclass
class Limits:
    cpus: float = 1.0
    memory: str = "3g"
    pids: int = 128
    train_seconds: float = 300.0
    predict_seconds: float = 300.0
    tmpfs: str = "512m"


INFRA_PATTERNS = ("error during connect", "cannot connect to the docker daemon", "is the docker daemon running",
                  "docker daemon is not running", "unable to find image", "no such image")
DOCKER_CALL_TIMEOUT = 60  # seconds for docker housekeeping calls (kill, info)


def docker_healthy() -> bool:
    """True if the Docker engine answers within DOCKER_CALL_TIMEOUT."""
    try:
        return subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                              timeout=DOCKER_CALL_TIMEOUT).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _infra_failure(rc: int | None, err: str) -> bool:
    """docker run's own failure (exit 125: the container never ran) or an engine that no longer answers, as
    opposed to a proposal that failed inside its container (its own exit code, or 137 at the memory limit).

    The container's stderr is mixed into ``err``, so its text is never trusted on its own: a proposal could
    print a Docker error message. A nonzero exit counts as infrastructure only if Docker itself then fails a
    health check. ``err`` is kept for the INFRA_PATTERNS hint in logs."""
    if rc == 125:
        return True
    return rc not in (0, None) and not docker_healthy()


def _read_pred(path: Path, n: int, k: int) -> tuple[np.ndarray | None, str]:
    """Load pred.npy only if its header says float64, C order, shape (n, k), and its size matches exactly."""
    try:
        with open(path, "rb") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                return None, f"unsupported npy version {version}"
            header_end = f.tell()
        if dtype != np.dtype("<f8") or fortran or tuple(shape) != (n, k):
            return None, f"header: dtype {dtype}, fortran {fortran}, shape {shape}"
        if os.path.getsize(path) != header_end + n * k * 8:
            return None, "file size does not match its header"
        pred = np.load(path, allow_pickle=False)
    except Exception as e:  # anything a container wrote is untrusted: reject, never crash the host
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    if not isinstance(pred, np.ndarray) or pred.shape != (n, k) or pred.dtype != np.float64:
        return None, "not a float64 array of the expected shape"
    return pred, ""


@dataclass
class RunResult:
    mode: str
    # ok | timeout | error | invalid_output | infra_error (Docker itself failed, not the proposal); with
    # launch="create_start" also launch_failed (the container never started) and output_flood (a cap was passed)
    exit_reason: str
    returncode: int | None
    seconds: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    extra: dict = field(default_factory=dict)


def _container_args(limits: Limits, env: dict[str, str], mounts: list[tuple[Path, str, bool]]) -> list[str]:
    """The isolation flags, environment and mounts every container gets (both launches)."""
    args = ["--network", "none", "--cpus", str(limits.cpus), "--memory", limits.memory, "--memory-swap", limits.memory,
            "--pids-limit", str(limits.pids), "--read-only", "--tmpfs", f"/tmp:rw,size={limits.tmpfs}",
            "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
    threads = str(max(1, int(limits.cpus)))
    base_env = {"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
                "PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp"}
    for k, v in {**base_env, **env}.items():
        args += ["-e", f"{k}={v}"]
    for src, dst, ro in mounts:
        args += ["--mount", f"type=bind,src={src},dst={dst}" + (",readonly" if ro else "")]
    return args


def _docker_run(name: str, mounts: list[tuple[Path, str, bool]], env: dict[str, str], args: list[str],
                limits: Limits, timeout: float, image: str) -> tuple[int | None, str, str, float, bool]:
    cmd = ["docker", "run", "--rm", "--name", name, *_container_args(limits, env, mounts), image, *args]
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        try:
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=DOCKER_CALL_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass  # a hung engine: the caller's health check reports it
        timed_out, rc, out, err = True, None, e.stdout or b"", e.stderr or b""
    seconds = time.perf_counter() - t0
    return rc, out[-TAIL_BYTES:].decode(errors="replace"), err[-TAIL_BYTES:].decode(errors="replace"), seconds, timed_out


# create, start, inspect (launch="create_start", §8.5) -------------------------------------------------------------
def _docker_quiet(*args: str, timeout: float = DOCKER_CALL_TIMEOUT) -> subprocess.CompletedProcess | None:
    """A housekeeping docker call; None if it could not run or did not answer in time."""
    try:
        return subprocess.run(["docker", *args], capture_output=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None


def container_state(name: str) -> dict | None:
    """``docker inspect`` of a container's State, or None if it cannot be read."""
    p = _docker_quiet("inspect", "--format", "{{json .State}}", name)
    if p is None or p.returncode != 0:
        return None
    try:
        st = json.loads(p.stdout.decode(errors="replace"))
    except ValueError:
        return None
    return st if isinstance(st, dict) else None


def _started(state: dict) -> bool:
    return state.get("StartedAt") not in (None, "", NEVER_STARTED) and state.get("Status") != "created"


def dir_bytes(path: Path) -> int:
    """Total size of the regular files under ``path``, never following links or reparse points."""
    total, stack = 0, [str(path)]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for e in entries:
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            reparse = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            if stat.S_ISDIR(st.st_mode) and not reparse:
                stack.append(e.path)
            elif stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


class _Tail(threading.Thread):
    """Reads one output stream of ``docker start -a`` to its end: keeps its last TAIL_BYTES, counts every byte into
    the shared ``total`` and sets ``flood`` past ``cap`` (the runner's memory stays bounded whatever is printed)."""

    def __init__(self, stream, total: list[int], lock: threading.Lock, cap: int, flood: threading.Event):
        super().__init__(daemon=True)
        self.stream, self.total, self.lock, self.cap, self.flood = stream, total, lock, cap, flood
        self.buf = bytearray()

    def run(self) -> None:
        try:
            while chunk := self.stream.read1(1 << 16):
                self.buf += chunk
                if len(self.buf) > 2 * TAIL_BYTES:
                    del self.buf[:-TAIL_BYTES]
                with self.lock:
                    self.total[0] += len(chunk)
                    if self.total[0] > self.cap:
                        self.flood.set()
        except (OSError, ValueError):
            pass  # the pipe closed under a kill

    def text(self) -> str:
        return bytes(self.buf[-TAIL_BYTES:]).decode(errors="replace")


@dataclass
class _Launched:
    rc: int | None
    out: str
    err: str
    seconds: float
    reason: str | None  # None (ran to its own end) | timeout | output_flood | launch_failed | infra_error
    info: dict


def _check_sources(sources: dict[str, Path], expected: dict[str, frozenset]) -> None:
    """Every mount source holds exactly its expected regular files (an empty set for /out)."""
    for dst, src in sources.items():
        try:
            names = set(os.listdir(src))
        except OSError as e:
            raise RuntimeError(f"{dst}: cannot list {src} ({type(e).__name__})") from None
        want = set(expected.get(dst, ()))
        if names != want or not all(_regular_file(Path(src) / n, 1 << 62) for n in names):
            raise RuntimeError(f"{dst}: expected {sorted(want)}, found {sorted(names)}")


class Sandbox:
    def __init__(self, limits: Limits | None = None, image: str = IMAGE, root: Path = WORK_ROOT,
                 name_prefix: str = "bl", launch: str = "run", *, labels: dict[str, str] | None = None,
                 on_container: Callable[[str], None] | None = None,
                 mount_check: Callable[[str, dict[str, Path], dict[str, bool]], None] | None = None,
                 name_tag: str | None = None):
        if launch not in LAUNCHES:
            raise ValueError(f"launch must be one of {LAUNCHES}, not {launch!r}")
        self.limits = limits or Limits()
        self.image = image
        self.root = Path(root)
        self.name_prefix, self.launch = name_prefix, launch
        # create_start only: container labels, the callback that records each container (the CPU slot), and the
        # pre-launch content check of the mount sources (mode "train" or "predict", {dst: src}, {dst: read-only};
        # raises to refuse)
        self.labels, self.on_container, self.mount_check = dict(labels or {}), on_container, mount_check
        # create_start: the readable part of container names (host-side only) when work folders have opaque names (B2)
        self.name_tag = name_tag
        self._work_files: dict[str, frozenset[str]] = {}  # create_start: what train() put in each work folder

    def new_workdir(self) -> Path:
        d = self.root / uuid.uuid4().hex
        repo = Path(__file__).resolve().parent.parent
        if repo in d.resolve().parents or d.resolve() == repo:
            raise RuntimeError("sandbox work directories must live outside the repository")
        for sub in ("work", "data_train", "data_predict", "model", "out_train", "out_predict"):
            (d / sub).mkdir(parents=True)
        return d

    def _prelaunch(self, mode: str, mounts: list[tuple[Path, str, bool]], expected: dict) -> str | None:
        """Why the container must not be created (the image or a mount source), or None."""
        p = _docker_quiet("image", "inspect", "--format", "{{.Id}}", self.image)
        got = p.stdout.decode(errors="replace").strip() if p is not None else ""
        if p is None or p.returncode != 0 or not got or (self.image.startswith("sha256:") and got != self.image):
            return f"image {self.image} is missing or differs ({got[:80] or 'not found'})"
        sources = {dst: Path(src) for src, dst, _ in mounts}
        try:
            if self.mount_check is not None:
                self.mount_check(mode, sources, {dst: bool(ro) for _, dst, ro in mounts})
            else:
                _check_sources(sources, expected)
        except (RuntimeError, OSError, ValueError) as e:
            return f"mount check: {e}"
        return None

    def _launch(self, mode: str, name: str, mounts: list[tuple[Path, str, bool]], env: dict[str, str],
                timeout: float, expected: dict) -> _Launched:
        """create, start -a, inspect, rm -f (see the module docstring)."""
        info: dict = {"container": name}

        def failed(reason: str, detail: str, seconds: float = 0.0) -> _Launched:
            info["detail"] = detail[-2000:]
            return _Launched(None, "", "", seconds, reason, info)

        why = self._prelaunch(mode, mounts, expected)
        if why:
            return failed("launch_failed", why)
        deadline = str(int(math.ceil(timeout + DEADLINE_GRACE_S)))
        cmd = ["docker", "create", "--name", name, "--log-driver", "none"]
        for k, v in self.labels.items():
            cmd += ["--label", f"{k}={v}"]
        cmd += [*_container_args(self.limits, env, mounts), "--entrypoint", "/usr/bin/timeout", self.image,
                "-s", "KILL", deadline, *ENTRY, mode]
        p = _docker_quiet(*cmd[1:])
        if p is None or p.returncode != 0:
            _docker_quiet("rm", "-f", name)  # a half-created container or a name conflict
            err = p.stderr.decode(errors="replace") if p is not None else "no answer"
            return failed("launch_failed", f"docker create: {err}")
        if self.on_container is not None:
            self.on_container(name)
        out_dir = next(Path(src) for src, dst, _ in mounts if dst == "/out")
        total, lock, flood = [0], threading.Lock(), threading.Event()
        reason = None
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(["docker", "start", "-a", name], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
        except OSError as e:
            _docker_quiet("rm", "-f", name)
            return failed("infra_error", f"docker start: {type(e).__name__}: {e}")
        tails = [_Tail(proc.stdout, total, lock, OUTPUT_CAP, flood), _Tail(proc.stderr, total, lock, OUTPUT_CAP, flood)]
        for t in tails:
            t.start()
        next_watch = 0.0
        while proc.poll() is None:
            now = time.perf_counter() - t0
            if now > timeout:
                reason = "timeout"
            elif flood.is_set():
                reason, info["flood"] = "output_flood", "output"
            elif now >= next_watch:
                next_watch = now + WATCH_S
                if dir_bytes(out_dir) > OUT_DIR_CAP:
                    reason, info["flood"] = "output_flood", "out_dir"
            if reason is not None:
                break
            flood.wait(POLL_S)
        if reason is not None:
            _docker_quiet("kill", name)
            try:
                proc.wait(DOCKER_CALL_TIMEOUT)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        seconds = time.perf_counter() - t0
        for t in tails:
            t.join(DOCKER_CALL_TIMEOUT)
        if reason is None and (total[0] > OUTPUT_CAP or dir_bytes(out_dir) > OUT_DIR_CAP):
            reason, info["flood"] = "output_flood", "output" if total[0] > OUTPUT_CAP else "out_dir"
        state = container_state(name)
        still = state is not None and _started(state) and (bool(state.get("Running"))
                                                           or state.get("Status") not in ("exited", "dead"))
        if reason is None and still:  # start -a ended (its CLI or attach failed) while the container ran on
            _docker_quiet("kill", name)
        _docker_quiet("rm", "-f", name)
        info["output_bytes"] = total[0]
        out, err = tails[0].text(), tails[1].text()
        if state is None:
            info["detail"] = "the container's state could not be read"
            return _Launched(None, out, err, seconds, "infra_error", info)
        if not _started(state):
            return failed("launch_failed", f"the container never started: {state.get('Error') or ''}", seconds)
        if reason is None and still:  # Docker's failure, never the proposal's (§8.5 step 4)
            info["detail"] = f"docker start -a returned while the container was {state.get('Status')}"
            return _Launched(None, out, err, seconds, "infra_error", info)
        rc = state.get("ExitCode")
        info["oom_killed"] = bool(state.get("OOMKilled"))
        if reason == "timeout" and not docker_healthy():
            reason = "infra_error"
        return _Launched(rc if isinstance(rc, int) else None, out, err, seconds, reason, info)

    def _name(self, wd: Path, mode: str) -> str:
        return f"{self.name_prefix}-{self.name_tag or wd.name}-{mode}-{uuid.uuid4().hex[:6]}"

    def _out(self, wd: Path, mode: str) -> Path:
        """The /out mount: ``out_<mode>`` (the default launch), or with create_start a fresh, empty folder made for
        this container alone, so whatever one container leaves behind never blocks the next one's launch."""
        if self.launch == "run":
            return wd / f"out_{mode}"
        out = wd / f"out_{mode}-{uuid.uuid4().hex[:8]}"
        out.mkdir()
        return out

    def _clear_out(self, out: Path, extra: dict) -> None:
        """Nothing a container wrote survives: the default launch removes what is in its folder (as it always has);
        create_start removes the container's own folder, clearing read-only attributes, and records a folder it
        could not remove (``extra["out_left"]``, host-side only: never the proposal's failure)."""
        if self.launch == "run":
            for leftover in list(out.iterdir()):
                _remove(leftover)
        elif not remove_hard(out):
            extra["out_left"] = out.name

    def train(self, wd: Path, train_py: str, X: np.ndarray, y: np.ndarray, seed: int,
              extra_files: dict[str, str] | None = None) -> RunResult:
        (wd / "work" / "train.py").write_text(train_py, encoding="utf-8")
        for fname, text in (extra_files or {}).items():  # read-only /work too (the CV wrapper's proposal.py)
            if fname == "train.py" or Path(fname).name != fname:
                raise ValueError(f"bad extra file name {fname!r}")
            (wd / "work" / fname).write_text(text, encoding="utf-8")
        np.savez(wd / "data_train" / "train.npz", X=np.ascontiguousarray(X, dtype=np.float64), y=np.asarray(y))
        out_dir = self._out(wd, "train")
        mounts = [(wd / "work", "/work", True), (wd / "data_train", "/data", True), (out_dir, "/out", False)]
        model = out_dir / "model.pkl"
        if self.launch == "create_start":
            work = frozenset({"train.py", *(extra_files or {})})
            self._work_files[str(wd)] = work
            r = self._launch("train", self._name(wd, "train"), mounts, {"SEED": str(seed)}, self.limits.train_seconds,
                             {"/work": work, "/data": frozenset({"train.npz"}), "/out": frozenset()})
            rc, out, err, sec, extra = r.rc, r.out, r.err, r.seconds, r.info
            reason = r.reason or ("ok" if rc == 0 and _regular_file(model, MAX_MODEL_BYTES) else "error")
        else:
            rc, out, err, sec, to = _docker_run(f"{self.name_prefix}-train-{wd.name}", mounts, {"SEED": str(seed)},
                                                ["train"], self.limits, self.limits.train_seconds, self.image)
            extra = {}
            if (to and not docker_healthy()) or (not to and _infra_failure(rc, err)):
                reason = "infra_error"
            else:
                reason = "timeout" if to else ("ok" if rc == 0 and _regular_file(model, MAX_MODEL_BYTES) else "error")
        if reason == "ok":
            shutil.move(str(model), str(wd / "model" / "model.pkl"))
        self._clear_out(out_dir, extra)  # nothing else written by train.py survives
        return RunResult("train", reason, rc, sec, out, err, extra)

    def predict(self, wd: Path, inputs: np.ndarray | None, n_classes: int, chunk_rows: int = 20_000,
                inputs_dir: Path | None = None, n_rows: int | None = None,
                timeout: float | None = None) -> tuple[RunResult, np.ndarray | None]:
        """Predict ``inputs`` (written to the work folder), or the ``n_rows`` rows of ``inputs_dir/inputs.npy``
        (that folder mounted read-only at /data as it is). ``timeout`` overrides ``limits.predict_seconds``."""
        if (inputs is None) == (inputs_dir is None) or (inputs_dir is not None and n_rows is None):
            raise ValueError("give exactly one of inputs or (inputs_dir, n_rows)")
        if inputs is not None:
            np.save(wd / "data_predict" / "inputs.npy", np.ascontiguousarray(inputs, dtype=np.float64),
                    allow_pickle=False)
            data, rows = wd / "data_predict", inputs.shape[0]
        else:
            data, rows = Path(inputs_dir), int(n_rows)
        limit = self.limits.predict_seconds if timeout is None else float(timeout)
        out_dir = self._out(wd, "predict")
        mounts = [(wd / "work", "/work", True), (wd / "model", "/model", True), (data, "/data", True),
                  (out_dir, "/out", False)]
        env = {"N_CLASSES": str(n_classes), "CHUNK_ROWS": str(chunk_rows)}
        if self.launch == "create_start":
            r = self._launch("predict", self._name(wd, "pred"), mounts, env, limit,
                             {"/work": self._work_files.get(str(wd), frozenset({"train.py"})),
                              "/model": frozenset({"model.pkl"}), "/data": frozenset({"inputs.npy"}),
                              "/out": frozenset()})
            rc, out, err, sec, extra, early = r.rc, r.out, r.err, r.seconds, r.info, r.reason
        else:
            rc, out, err, sec, to = _docker_run(f"{self.name_prefix}-pred-{wd.name}-{uuid.uuid4().hex[:6]}", mounts,
                                                env, ["predict"], self.limits, limit, self.image)
            extra = {}
            early = ("infra_error" if (to and not docker_healthy()) or (not to and _infra_failure(rc, err))
                     else "timeout" if to else None)
        pred_path = out_dir / "pred.npy"
        if early is not None:
            if early != "timeout" or self.launch == "create_start":  # "run" keeps a timed-out container's output
                self._clear_out(out_dir, extra)
            return RunResult("predict", early, rc, sec, out, err, extra), None
        try:
            present = os.path.lexists(pred_path)
        except OSError:
            present = True
        if rc != 0 or not present:
            self._clear_out(out_dir, extra)
            return RunResult("predict", "error", rc, sec, out, err, extra), None
        if not _regular_file(pred_path, rows * n_classes * 8 + 4096):
            self._clear_out(out_dir, extra)
            return RunResult("predict", "invalid_output", rc, sec, out, err,
                             {**extra, "reason": "not a regular file of the expected size"}), None
        try:
            pred, why = _read_pred(pred_path, rows, n_classes)
        finally:
            self._clear_out(out_dir, extra)
        if pred is None:
            return RunResult("predict", "invalid_output", rc, sec, out, err, {**extra, "reason": why}), None
        return RunResult("predict", "ok", rc, sec, out, err, extra), pred

    def cleanup(self, wd: Path) -> None:
        shutil.rmtree(wd, ignore_errors=True)


def purity_check(sb: Sandbox, wd: Path, inputs: np.ndarray, pred: np.ndarray, n_classes: int,
                 rng: np.random.Generator, n_rows: int = 500, tol: float = 1e-5) -> bool:
    """Re-predict a random subset in a fresh container, in a different order and chunking.

    Predictions must be a function of each row alone (review C6). Anything else (batch statistics,
    transductive fitting on the pooled inputs, branching on the number of rows) fails this check.
    """
    idx = rng.choice(inputs.shape[0], size=min(n_rows, inputs.shape[0]), replace=False)
    res, sub = sb.predict(wd, inputs[idx], n_classes, chunk_rows=137)
    return sub is not None and bool(np.max(np.abs(sub - pred[idx])) <= tol)
