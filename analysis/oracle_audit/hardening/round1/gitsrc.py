"""Load committed versions of repo files at run time, so the round-1 scripts never need copied source files.

The round-1 verifiers compared the hardened oracle with copies of older or patched code. Those copies are rebuilt
here from git, with the same edits the verifiers made:

- ``oracle_old`` (round1/oracle_old.py): bottomless/oracle.py at OLD, the audited code, with its one relative import
  made absolute (``from .scm import Instance`` -> ``from bottomless.scm import Instance``).
- ``oracle_new_offm`` (invariance/oracle_new_offm.py) and ``oracle_exp`` (implementer/oracle_exp.py): bottomless/oracle.py
  at NEW with the same import edit plus one experimental change each.
- ``load_module("bottomless.oracle_orig", OLD, "bottomless/oracle.py")``: the implementer's saved copy of OLD, loaded
  as a submodule of the package so that its relative import works unchanged.
- ``snapshot(NEW, dir)``: bottomless/, controls/, harness/, instances/, tests/ and pyproject.toml at NEW, the scratch
  repo copy the review verifier patched (it matched NEW file for file).

Usage as a script: ``uv run python gitsrc.py snapshot <rev> <dir>`` writes such a snapshot to <dir>.
"""

from __future__ import annotations

import io
import linecache
import subprocess
import sys
import tarfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # repo root
OLD = "b3782e1"  # HEAD before round 1: the code the audit read
NEW = "607a198"  # the round-1 hardening commit: the code the verifiers checked
ABS_IMPORT = ("from .scm import Instance", "from bottomless.scm import Instance")
SNAPSHOT_PATHS = ("bottomless", "controls", "harness", "instances", "tests", "pyproject.toml")


def show(rev: str, path: str) -> str:
    """The text of ``path`` at commit ``rev`` (``git show rev:path``; no line-ending conversion)."""
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def patched(rev: str, path: str, edits=()) -> str:
    """``show(rev, path)`` with exact replacements; each old string must occur exactly once."""
    src = show(rev, path)
    for old, new in edits:
        assert src.count(old) == 1, (rev, path, old, src.count(old))
        src = src.replace(old, new)
    return src


def _exec(src: str, namespace: dict, label: str) -> None:
    linecache.cache[label] = (len(src), None, src.splitlines(True), label)  # readable tracebacks
    exec(compile(src, label, "exec", dont_inherit=True), namespace)


def exec_into(namespace: dict, rev: str, path: str, edits=()) -> None:
    """Run the (edited) file in an importing module's globals, so ``import <that module>`` gives the old code."""
    _exec(patched(rev, path, edits), namespace, f"<git {rev}:{path}>")


def load_module(name: str, rev: str, path: str, edits=()) -> types.ModuleType:
    """A module called ``name``, registered in sys.modules, holding the (edited) file at ``rev``."""
    mod = types.ModuleType(name)
    mod.__file__ = f"<git {rev}:{path}>"
    mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod
    _exec(patched(rev, path, edits), mod.__dict__, mod.__file__)
    return mod


def snapshot(rev: str, dest, paths=SNAPSHOT_PATHS) -> Path:
    """Extract ``paths`` at ``rev`` into ``dest`` (git archive, unpacked with tarfile); returns dest."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", rev, *paths], capture_output=True,
                         check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(dest, filter="data")
    return dest


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "snapshot":
        sys.exit("usage: gitsrc.py snapshot <rev> <dir>")
    print(snapshot(sys.argv[2], sys.argv[3]))
