"""The machine-wide CPU slot pool (design §8.1).

Slot files ``LOCAL\\slots\\slot-{i}.json`` (i below ``N_SLOTS``) are O_EXCL locks (``records.take_lock``: pid,
process creation time, runner token, holder, the current container and the start time). Every user of a CPU core
outside ref-hpo takes one: both harness runners, ``runner prepare``, the red-team, the replays and the slow Docker test.

- **The slot count** ``N_SLOTS`` is this machine's (``harness/machines.py``, read at import): the slots of the profile
  the host declares (``private/machine_id`` or ``BLL_MACHINE``) when its processor is that profile's, and otherwise
  the fewest of any profile (3, the N100's: the safe direction).
- **Eligible slots** are the indices below ``N_SLOTS − r``, where r counts the live ref-hpo workers: detached
  processes with a ``launch.json`` under ``results/raw/runs/`` whose name starts with neither ``loops-`` (a harness
  runner, which takes its own slots) nor ``memlog-`` (``analysis/memlog.py``'s sampler, which needs no core). A recorded pid
  counts unless it is gone, or (on Windows) its creation time is readable and differs from the record's
  ``created`` (a reused pid); when the comparison cannot be made, an existing pid counts as live (fewer slots: the
  safe direction). r is recomputed at most every ``REFRESH_S``. Every slot user applies the same rule to the same
  files.
- **Within a process** threads wait on a ``threading.Condition`` over the process's own slots (a release wakes
  them); foreign slot files are polled every ``POLL_S``.
- **Stale slots**: a slot is stale only if its holder is dead by ``records.process_alive`` (fail closed). Before a
  stale slot is reused, what its record names is stopped and waited for: a container (``remove_container``), or a
  host-evaluator worker process (``worker_name``; stopped only when its creation time matches the record), so a
  hard-killed runner's orphan never runs beside new work.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

from bottomless.detach import RUNS

from . import machines, records
from .config import local_root

N_SLOTS = machines.host_slots()  # 3 on the N100 (and wherever the host's profile cannot be confirmed)
NOT_REFHPO_PREFIXES = ("loops-", "memlog-")  # detached processes that take no ref-hpo slot (see above)
REFRESH_S = 600.0
POLL_S = 5.0
DOCKER_TIMEOUT_S = 60.0
WORKER_PREFIX = "host-worker:"  # a slot record's "container" naming a HostEvaluator worker process
CREATED_TOLERANCE_S = 1.0  # detach's creation time (WMI, microseconds) against the FILETIME of the same process
_FILETIME_UNIX_OFFSET_S = 11_644_473_600  # seconds from 1601-01-01 to 1970-01-01 (Windows FILETIME epoch)


class NoSlot(RuntimeError):
    """No eligible slot (a foreground command refuses to start) or the wait timed out."""


def slots_root(local: Path | None = None) -> Path:
    return local_root(local) / "slots"


def _launch_alive(pid: int, created) -> bool:
    """Whether a detach launch record's process still runs. Its ``created`` is text from another tool (an ISO time);
    on Windows it is compared with the process's FILETIME, so a reused pid does not count. When the comparison
    cannot be made (no or unparseable time, unreadable FILETIME, another platform), an existing pid counts."""
    if not records.process_alive(pid, None):
        return False
    if sys.platform != "win32" or not isinstance(created, str):
        return True
    try:
        ts = datetime.fromisoformat(created).timestamp()
    except ValueError:
        return True
    now = records.process_created(pid)
    if now is None:
        return True
    return abs(now / 1e7 - _FILETIME_UNIX_OFFSET_S - ts) <= CREATED_TOLERANCE_S


def live_refhpo_workers(runs_dirs: Iterable[Path] = (RUNS,)) -> int:
    """Live detached processes outside the loop harness (``launch.json`` names starting with none of
    ``NOT_REFHPO_PREFIXES``)."""
    n = 0
    for runs in runs_dirs:
        for f in sorted(Path(runs).glob("*/launch.json")) if Path(runs).exists() else []:
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                n += 1  # unreadable: count it (fewer slots)
                continue
            name, pid = str(rec.get("name", f.parent.name)), rec.get("pid")
            if name.startswith(NOT_REFHPO_PREFIXES) or not isinstance(pid, int):
                continue
            n += _launch_alive(pid, rec.get("created"))
    return n


def worker_name(pid: int, created: int | None) -> str:
    """The slot record's name for a host-evaluator worker process."""
    return f"{WORKER_PREFIX}{pid}:{created}"


def stop_worker(name: str, timeout_s: float = 30.0) -> None:
    """Stop a dead runner's host worker named in a slot record, and wait until it is gone. Only a process whose
    creation time matches the record is stopped (a reused pid is left alone); raises when that cannot be confirmed,
    so the slot is left alone (fail closed)."""
    pid_text, _, created_text = name[len(WORKER_PREFIX):].partition(":")
    pid, created = int(pid_text), int(created_text)  # "None" (unreadable at start): raises, the slot stays held
    if not records.process_alive(pid, created):
        return
    if records.process_created(pid) != created:
        raise RuntimeError(f"cannot confirm that pid {pid} is the recorded worker")
    os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
    deadline = time.monotonic() + timeout_s
    while records.process_alive(pid, created):
        if time.monotonic() > deadline:
            raise RuntimeError(f"host worker {pid} is still running")
        time.sleep(0.1)


def docker_rm(name: str) -> None:
    """Remove a container and wait until it is gone (raises if Docker cannot confirm it within the timeout)."""
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=DOCKER_TIMEOUT_S)
    deadline = time.monotonic() + DOCKER_TIMEOUT_S
    while time.monotonic() < deadline:
        p = subprocess.run(["docker", "inspect", "--format", "{{.Id}}", name], capture_output=True,
                           timeout=DOCKER_TIMEOUT_S)
        if p.returncode != 0:
            return
        time.sleep(1.0)
    raise RuntimeError(f"container {name} is still there after docker rm -f")


@dataclass
class Slot:
    index: int
    path: Path
    holder: str
    pool: "SlotPool"
    wait_seconds: float
    acquired: float = field(default_factory=time.monotonic)

    def set_container(self, name: str | None) -> None:
        """Record the container this slot runs now (a reclaimer removes it if this process dies)."""
        self.pool._update(self, container=name)

    def release(self) -> None:
        self.pool.release(self)

    def __enter__(self) -> "Slot":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class SlotPool:
    def __init__(self, root: Path | None = None, token: str = "", n: int = N_SLOTS,
                 runs_dirs: Iterable[Path] = (RUNS,), remove_container: Callable[[str], None] = docker_rm,
                 refresh_s: float = REFRESH_S, poll_s: float = POLL_S,
                 on_event: Callable[[dict], None] | None = None):
        self.root = Path(root) if root is not None else slots_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.token, self.n, self.runs_dirs = token, n, tuple(runs_dirs)
        self.remove_container, self.refresh_s, self.poll_s = remove_container, refresh_s, poll_s
        self.on_event = on_event or (lambda e: None)
        self._cond = threading.Condition()
        self._mine: dict[int, Slot] = {}
        self._r: tuple[float, int] | None = None
        self.busy_seconds = 0.0
        self.started = time.monotonic()

    def path(self, i: int) -> Path:
        return self.root / f"slot-{i}.json"

    def eligible(self) -> list[int]:
        now = time.monotonic()
        if self._r is None or now - self._r[0] > self.refresh_s:
            self._r = (now, live_refhpo_workers(self.runs_dirs))
        return list(range(max(0, self.n - self._r[1])))

    def _try_take(self, i: int, holder: str) -> bool:
        path = self.path(i)
        rec = records.lock_holder(path)
        if rec is not None and not records.holder_alive(rec) and rec.get("container"):
            name = str(rec["container"])
            try:
                (stop_worker if name.startswith(WORKER_PREFIX) else self.remove_container)(name)
            except Exception as e:  # cannot confirm the orphan is gone: leave the slot alone
                self.on_event({"event": "orphan_not_removed", "slot": i, "container": rec["container"],
                               "error": f"{type(e).__name__}: {e}"})
                return False
            self.on_event({"event": "orphan_removed", "slot": i, "container": rec["container"]})
        return records.take_lock(path, purpose="slot", token=self.token, holder=holder, container=None,
                                 start_utc=records.utc_now())

    def acquire(self, holder: str, wait: bool = True, timeout_s: float | None = None) -> Slot:
        t0 = time.monotonic()
        with self._cond:
            while True:
                for i in self.eligible():
                    if i not in self._mine and self._try_take(i, holder):
                        slot = Slot(i, self.path(i), holder, self, time.monotonic() - t0)
                        self._mine[i] = slot
                        return slot
                if not wait:
                    raise NoSlot(f"no eligible CPU slot is free (eligible: {self.eligible()})")
                if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                    raise NoSlot(f"no CPU slot within {timeout_s:.0f} s")
                self._cond.wait(self.poll_s)

    def _update(self, slot: Slot, **fields) -> None:
        rec = records.lock_holder(slot.path)
        if rec is None or rec.get("pid") != records.self_identity()["pid"]:
            raise RuntimeError(f"slot {slot.index} is not held by this process")
        rec.update(fields)
        records.write_atomic(slot.path, records.dumps(rec), slot.path.parent)

    def release(self, slot: Slot) -> None:
        with self._cond:
            if self._mine.get(slot.index) is not slot:
                return
            del self._mine[slot.index]
            self.busy_seconds += time.monotonic() - slot.acquired
            if not records.release_lock(slot.path):
                self.on_event({"event": "release_lock_failed", "slot": slot.index, "path": str(slot.path)})
            self._cond.notify_all()

    def in_use(self) -> int:
        with self._cond:
            return len(self._mine)

    def utilisation(self) -> float:
        """Share of this pool's slot-seconds held by this process since it started (released slots only)."""
        elapsed = max(time.monotonic() - self.started, 1e-9)
        return self.busy_seconds / (elapsed * self.n)
