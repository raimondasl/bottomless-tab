"""The pre-registration guard of every gate command (the hard rule of 2026-10-12: no gate decision, score or
performance on a real loop record before ``PREREG.md`` is frozen).

``require_frozen_prereg`` refuses unless ``version`` names the sha256 (or a prefix of at least 12 hex digits) of a
committed, unchanged ``PREREG.md`` that is not a draft (none of its first ``HEAD_LINES`` non-empty lines, where the
title and status lines are, has the word "draft" or "not frozen", in any case). That sha256 is the version string
(the researcher's decision of 2026-10-15, freeze-list row 59). ``gates.evaluate`` calls it before it opens any record;
``gates.common.prereg_guard`` calls it for the re-running and LLM gates on data other than the public test key's.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from bottomless.seeds import REPO_ROOT

PREREG_PATH = REPO_ROOT / "PREREG.md"
HEAD_LINES = 12


class PreregRefused(RuntimeError):
    """Real loop records may not be used: no frozen PREREG is named."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=60)


def require_frozen_prereg(version: str | None, path: Path = PREREG_PATH, *, check_git: bool = True) -> dict:
    """Refuse unless ``version`` names a frozen PREREG (module docstring). Returns the identity recorded in meta."""
    if not version:
        raise PreregRefused("real loop records are used only under a frozen PREREG: pass --prereg-version")
    p = Path(path)
    if not p.is_file():
        raise PreregRefused(f"{p.name} does not exist, so PREREG is not frozen")
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    head = "\n".join([ln for ln in text.splitlines() if ln.strip()][:HEAD_LINES])
    if re.search(r"\bdraft\b|\bnot frozen\b", head, re.IGNORECASE):
        raise PreregRefused(f"{p.name} is a draft, not a frozen PREREG")
    sha = hashlib.sha256(raw).hexdigest()
    v = version.strip().lower()
    if len(v) < 12 or not all(c in "0123456789abcdef" for c in v) or not sha.startswith(v):
        raise PreregRefused(f"--prereg-version {version!r} is not the sha256 (or a 12+ digit prefix) of {p.name}")
    if check_git:
        repo = p.parent
        tracked = _git(repo, "ls-files", "--error-unmatch", "--", p.name)
        clean = _git(repo, "diff", "--quiet", "HEAD", "--", p.name)
        if tracked.returncode != 0 or clean.returncode != 0:
            raise PreregRefused(f"{p.name} is not committed unchanged, so it is not frozen")
    return {"prereg_version": version, "prereg_sha256": sha}
