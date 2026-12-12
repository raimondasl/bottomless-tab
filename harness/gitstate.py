"""The git-state rule shared by the runner and the red-team (design §8.7).

- ``git_dirty_tracked``: ``git status --porcelain --untracked-files=no`` lists a path outside ``results/``; or it
  lists a run input (the frozen delta_floor.csv and every input the config names), or a run input is not tracked at
  all; or ``results/costs.csv`` differs from HEAD by anything but appended bytes (HEAD's bytes must be a prefix).
- ``git_untracked_code``: untracked, non-ignored files under harness/ controls/ bottomless/ analysis/ tests/
  instances/ real/ gates/, an untracked pyproject.toml or uv.lock, or an untracked importable file (``*.py``,
  ``*.pyd``, ``*.so``) anywhere; and importable files under those folders or at the repository root even when
  .gitignore hides them (``python -m`` puts the root first on sys.path, so such a file can shadow an installed
  module; the root .gitignore ignores ``data/``, ``build/``, ``cache/`` ... at any depth, and ``*.pyd`` through
  ``*.py[cod]``). ``__pycache__`` is never code.

So a run's own appends to costs.csv and its files under results/loops/ never block a resume or the next stage, and
an untracked results/ref-hpo/ does not block the red-team; any code change does.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable

from bottomless.seeds import REPO_ROOT

from .rules import DELTA_FLOOR_CSV

CODE_DIRS = ("harness", "controls", "bottomless", "analysis", "tests", "instances", "real", "gates")
CODE_FILES = ("pyproject.toml", "uv.lock")
IMPORTABLE = (".py", ".pyd", ".so")
COSTS_CSV = "results/costs.csv"
FROZEN_INPUTS = (DELTA_FLOOR_CSV.relative_to(REPO_ROOT).as_posix(),)


class GitStateError(RuntimeError):
    """git could not answer; a paid run must refuse rather than guess."""


def _git(repo: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GitStateError(f"git {args[0]} failed: {type(e).__name__}") from None
    if proc.returncode != 0:
        raise GitStateError(f"git {args[0]} exited {proc.returncode}: {proc.stderr.decode(errors='replace')[:300]}")
    return proc.stdout


def _split_z(out: bytes) -> list[str]:
    return [p for p in out.decode("utf-8", errors="replace").split("\0") if p]


def _status_paths(repo: Path) -> list[str]:
    """Paths of tracked changes (both sides of a rename or copy)."""
    fields = _split_z(_git(repo, "status", "--porcelain", "-z", "--untracked-files=no"))
    paths, i = [], 0
    while i < len(fields):
        xy, path = fields[i][:2], fields[i][3:]
        paths.append(path)
        i += 1
        if ("R" in xy or "C" in xy) and i < len(fields):
            paths.append(fields[i])
            i += 1
    return paths


def _rel(repo: Path, p: str | Path) -> str | None:
    """A repository-relative POSIX path, or None if ``p`` lies outside the repository."""
    p = Path(p)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(Path(repo).resolve()).as_posix()
    except ValueError:
        return None


def _costs_appended_only(repo: Path) -> bool:
    """HEAD's costs.csv bytes are a prefix of the working file (checked on bytes, whatever git's status says, so
    rewritten line endings count as a change)."""
    if not _split_z(_git(repo, "ls-tree", "-z", "--name-only", "HEAD", "--", COSTS_CSV)):
        return True  # not in HEAD: an added file shows up as an ordinary results change
    work = Path(repo) / COSTS_CSV
    return work.is_file() and work.read_bytes().startswith(_git(repo, "cat-file", "blob", f"HEAD:{COSTS_CSV}"))


def _root_importables(repo: Path) -> list[str]:
    """The root's entries whose names end in an importable suffix. Of the ignored files at the root, only these can
    be importable, and naming them to git spares it a walk of every ignored folder."""
    try:
        return sorted(e.name for e in os.scandir(repo) if e.name.endswith(IMPORTABLE))
    except OSError as e:
        raise GitStateError(f"listing the repository root failed: {type(e).__name__}") from None


def _untracked_code(repo: Path) -> list[str]:
    others = _split_z(_git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *CODE_DIRS, *CODE_FILES,
                           *(f":(glob)**/*{s}" for s in IMPORTABLE)))
    # Ignored importable files under CODE_DIRS, or at the root itself (no "/"). The root's are named literally: the
    # earlier pathspec ``:(glob)*.py`` matched only root files, but git could not prune its walk for it and walked every
    # ignored folder, results/raw and .venv included; on the 285H on 2026-11-13 it most likely ran past _git's 120 s. A
    # literal name also matches files under a folder of that name, and the "/" rule drops those, as the glob did not
    # (except under a folder literally named "*.py", which Windows forbids)
    ignored = _split_z(_git(repo, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *CODE_DIRS,
                            *(f":(literal){n}" for n in _root_importables(repo))))
    ignored = [p for p in ignored if p.endswith(IMPORTABLE) and "__pycache__" not in p.split("/")
               and ("/" not in p or p.startswith(tuple(f"{d}/" for d in CODE_DIRS)))]
    return sorted(set(others) | set(ignored))


def git_state(repo: Path = REPO_ROOT, run_inputs: Iterable[str | Path] = ()) -> dict:
    """Commit, both flags and the paths behind them (for meta.json and refusal messages)."""
    repo = Path(repo)
    inputs = list(dict.fromkeys([*FROZEN_INPUTS, *run_inputs]))
    rel_inputs = {_rel(repo, p) for p in inputs}
    reasons: list[str] = []
    if None in rel_inputs:
        reasons.append("a run input lies outside the repository")
        rel_inputs.discard(None)
    changed = _status_paths(repo)
    reasons += [f"changed: {p}" for p in changed if not p.startswith("results/")]
    reasons += [f"run input changed: {p}" for p in changed if p in rel_inputs]
    tracked = set(_split_z(_git(repo, "ls-files", "-z", "--", *sorted(rel_inputs)))) if rel_inputs else set()
    reasons += [f"run input not tracked: {p}" for p in sorted(rel_inputs - tracked)]
    if not _costs_appended_only(repo):
        reasons.append(f"{COSTS_CSV} differs from HEAD by more than appended rows")
    untracked = _untracked_code(repo)
    return {"git_commit": _git(repo, "rev-parse", "HEAD").decode().strip(), "git_dirty_tracked": bool(reasons),
            "git_untracked_code": bool(untracked), "dirty_reasons": reasons, "untracked_code": untracked}


def git_dirty_tracked(repo: Path = REPO_ROOT, run_inputs: Iterable[str | Path] = ()) -> bool:
    return git_state(repo, run_inputs)["git_dirty_tracked"]


def git_untracked_code(repo: Path = REPO_ROOT) -> bool:
    return bool(_untracked_code(Path(repo)))
