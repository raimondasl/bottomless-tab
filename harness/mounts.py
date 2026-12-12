"""Where every folder a container mounts lives, and how it is named (design §5.2, §5.8, §8.5; step-4b B2).

A container sees the host paths of its mount sources (``/proc/self/mountinfo``), so every mounted folder lives under
``MOUNT`` (``mount_root``: ``%ProgramData%\\bll`` by default), whose path names neither the study nor the user, in a
folder named by ``opaque_id`` (a hash of the identity); the readable identity is kept beside it, never mounted.
``MOUNT`` holds ``w/`` (attempt work folders, ``work_root``), ``s/`` (streams, ``streams_dir``) and ``a/``
(artifacts, ``artifacts_root``). The runner, the loop, the stream code and the red-team all take their roots from
here, and this file is in the red-team hash (``config.REDTEAM_FILES``), so a change to what a container can read of
its host paths needs a new red-team run before the next paid session.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from bottomless.draws import NAMESPACES
from bottomless.seeds import REPO_ROOT

MOUNT_DIRNAME = "bll"
WORK, STREAMS, ARTIFACTS = "w", "s", "a"
# Bottomless-real (PREREG §5.11): its loop namespace and the pinned datasets' lowercase names (the real loops' instance
# ids, harness.realdata.INSTANCE_IDS; a test checks the two agree). Written out here, not imported, so a change to the
# words is a change to this file and so to the red-team hash.
REAL_WORDS = ("real", "adult", "bank-marketing", "covertype", "electricity", "higgs", "jannis", "miniboone")


class MountError(ValueError):
    """A mount root that a container could read something from, or one inside the repository."""


def leak_words(extra: Iterable[str] = ()) -> list[str]:
    """The words no host path a container sees may contain (§9.2 ``mount_paths``): "bottomless", "pool-", every
    namespace (Bottomless-real's included) and the pinned real datasets' names (``REAL_WORDS``), the host user's
    names, and ``extra`` (loop/run ids), lower case. Computed on the host at run time, so the user name is never
    written into committed code."""
    words = {"bottomless", "pool-", *NAMESPACES, *REAL_WORDS, *(w for w in extra if w)}
    for user in (os.environ.get("USERNAME"), os.environ.get("USER"), Path.home().name):
        if user and len(user) >= 2:
            words.add(user)
    return sorted({w.lower() for w in words})


def path_leaks(path: str | Path, extra: Iterable[str] = ()) -> list[str]:
    """What a host path would tell a container: the ``leak_words`` it contains, case-insensitively."""
    text = str(path).lower()
    return [w for w in leak_words(extra) if w in text]


def mount_root(override: Path | None = None, local: Path | None = None) -> Path:
    """MOUNT: where every mounted folder lives (stream folders, attempt work folders, artifacts). ``override``; else,
    with a LOCAL override (tests), ``<LOCAL>/mnt``; else ``%ProgramData%\\bll`` (elsewhere ``/var/tmp/bll``), which is
    refused if its path names the study or the user (``path_leaks``)."""
    if override is not None:
        root = Path(override)
    elif local is not None:
        root = Path(local) / "mnt"
    else:
        root = Path(os.environ.get("ProgramData") or "/var/tmp") / MOUNT_DIRNAME
        bad = path_leaks(root.resolve())
        if bad:
            raise MountError(f"the mount root {root} names {bad}; a container would see it (B2)")
    root = root.resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise MountError(f"MOUNT must be outside the repository, not {root}")
    return root


def work_root(mount: Path) -> Path:
    """``MOUNT/w``: attempt work folders (``SandboxEvaluator``; the red-team uses the same root as the loops)."""
    return Path(mount) / WORK


def streams_dir(mount: Path) -> Path:
    """``MOUNT/s``: the per-draw stream folders."""
    return Path(mount) / STREAMS


def artifacts_root(mount: Path) -> Path:
    """``MOUNT/a``: kept artifacts, one opaque folder per loop and per attempt."""
    return Path(mount) / ARTIFACTS


def opaque_id(*parts) -> str:
    """A folder name that tells a container nothing (B2): 16 hex digits of the sha256 of the identity. The readable
    identity is kept in a manifest outside every mount."""
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]
