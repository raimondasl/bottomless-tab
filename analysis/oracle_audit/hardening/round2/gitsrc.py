"""Load the code states of hardening round 2 at run time, so the round-2 scripts never need copied source files.

Round 2 has four code states. The verifiers compared them using copies; those copies are rebuilt here instead:

- ``r0`` = b3782e1, the audited oracle (before round 1).
- ``r1`` = 607a198, the round-1 hardening commit.
- ``r2`` = the round-2 implementer's code, which the first round-2 verifiers (``verify/``) checked. It was never
  committed. ``r2.patch`` turns r3's versions of four files into r2's: bottomless/oracle.py, tests/test_oracle.py,
  tests/test_oracle_hardening.py and docs/oracle-note.md. Every other file is the same in r2 and r3.
- ``r3`` = round 2-b, the code after the fixes for the first verifiers' findings, which the second verifiers
  (``verify-b/``) checked. It is the working tree this folder was packaged with. ``R3_BLOBS`` pins the files that
  differ from 607a198 by their git blob ids; they are read from the object store once that code is committed, or else
  from the working tree when the file there is still that blob. Every other file is as in 607a198.

The verifiers' copies of r0 and r1 (``git show`` with ``from .scm import Instance`` made absolute), of r2
(``oracle_r2_snapshot.py``, ``round3/oracle_r2.py``, ``review/copy/``) and of r3 (``oracle_r3_snapshot.py``,
``review/repo/``) equal the text this module builds, byte for byte after CRLF to LF; this was checked while packaging.

Usage as a script: ``uv run python gitsrc.py snapshot <state> <dir>`` writes bottomless/, controls/, harness/,
instances/, tests/ and pyproject.toml at that state to <dir>.
"""

from __future__ import annotations

import hashlib
import io
import linecache
import re
import subprocess
import sys
import tarfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]  # repo root
R0 = "b3782e1"  # pre-audit oracle
R1 = "607a198"  # round-1 hardening commit
R2_PATCH = HERE / "r2.patch"  # r3 -> r2 for four files
R3_BLOBS = {  # round 2-b: the files that differ from 607a198, by git blob id
    "analysis/oracle_g0.py": "e86cc4f1e0441d0813d8c72dbb6f03e27c4caadb",
    "bottomless/families/interactions.py": "0efb7532a41f335f49b04a3c90690b7af7e59232",
    "bottomless/oracle.py": "a7216181a6408c3df81b3d21a5596c625e8f1f28",
    "docs/oracle-note.md": "b9d174bdb415439d1b7aab980d02145dd00bd602",
    "harness/scorer.py": "90b3bbe047a4e2113cfd7fe317d29993d3d9fcae",
    "tests/reference_oracle.py": "b601a9bacdf2d201ed4fabf696d56a10a93d65c4",
    "tests/test_oracle.py": "6f606152799c6b4bc6d859adef25c738364aabc6",
    "tests/test_oracle_hardening.py": "ee5bbce413e20c86bbc06614f2053d000b80d6c5",
    "tests/test_scorer.py": "5f81d3aeb80f3d52b5fbda430f0d3176331530c5",
}
STATES = ("r0", "r1", "r2", "r3")
ABS_IMPORT = ("from .scm import Instance", "from bottomless.scm import Instance")
SNAPSHOT_PATHS = ("bottomless", "controls", "harness", "instances", "tests", "pyproject.toml")


def show(rev: str, path: str) -> str:
    """The text of ``path`` at commit ``rev`` (``git show rev:path``; no line-ending conversion)."""
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"], capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def _blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _r3_bytes(path: str) -> bytes:
    blob = R3_BLOBS[path]
    out = subprocess.run(["git", "-C", str(REPO), "cat-file", "blob", blob], capture_output=True)
    if out.returncode == 0:
        return out.stdout
    wt = REPO / path
    if wt.is_file() and _blob_id(wt.read_bytes()) == blob:
        return wt.read_bytes()
    raise RuntimeError(f"r3 {path} (blob {blob}) is neither in the git object store nor the working-tree file; "
                       "check out the commit that holds the round 2-b code")


def _r2_patches() -> dict[str, list[tuple[int, list[str]]]]:
    """r2.patch as {path: [(0-based start in r3, hunk lines), ...]}."""
    out: dict[str, list[tuple[int, list[str]]]] = {}
    path, hunk = None, None
    for line in R2_PATCH.read_text(encoding="utf-8").splitlines(True):
        if line.startswith("diff --git ") or line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            path = line[4:].strip()[2:]  # drop "b/"
            out[path] = []
        elif line.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))?", line)
            start, length = int(m.group(1)), int(m.group(2) or 1)
            hunk = []
            out[path].append((start if length == 0 else start - 1, hunk))  # 0-based index of the first old line
        else:
            hunk.append(line)
    return out


def _apply(src: str, hunks: list[tuple[int, list[str]]], label: str) -> str:
    """Apply unified-diff hunks exactly: every context and removed line must match."""
    old = src.splitlines(True)
    new, i = [], 0
    for start, lines in hunks:
        new.extend(old[i:start])
        i = start
        for h in lines:
            tag, text = h[0], h[1:]
            if tag in " -":
                assert old[i] == text, (label, i + 1, old[i], text)
                i += 1
            if tag in " +":
                new.append(text)
    new.extend(old[i:])
    return "".join(new)


def text(state: str, path: str) -> str:
    """The text of ``path`` in code state r0, r1, r2 or r3 (or at any commit)."""
    if state == "r0":
        return show(R0, path)
    if state == "r1":
        return show(R1, path)
    if state == "r3":
        return _r3_bytes(path).decode("utf-8") if path in R3_BLOBS else show(R1, path)
    if state == "r2":
        src = text("r3", path)
        hunks = _r2_patches().get(path)
        return _apply(src, hunks, path) if hunks else src
    return show(state, path)


def patched(state: str, path: str, edits=()) -> str:
    """``text(state, path)`` with exact replacements; each old string must occur exactly once."""
    src = text(state, path)
    for old, new in edits:
        assert src.count(old) == 1, (state, path, old, src.count(old))
        src = src.replace(old, new)
    return src


def _exec(src: str, namespace: dict, label: str) -> None:
    linecache.cache[label] = (len(src), None, src.splitlines(True), label)  # readable tracebacks
    exec(compile(src, label, "exec", dont_inherit=True), namespace)


def exec_into(namespace: dict, state: str, path: str, edits=()) -> None:
    """Run the (edited) file in an importing module's globals, so ``import <that module>`` gives that code."""
    _exec(patched(state, path, edits), namespace, f"<{state} {path}>")


def load_module(name: str, state: str, path: str, edits=()) -> types.ModuleType:
    """A module called ``name``, registered in sys.modules, holding the (edited) file in that state."""
    mod = types.ModuleType(name)
    mod.__file__ = f"<{state} {path}>"
    mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod
    _exec(patched(state, path, edits), mod.__dict__, mod.__file__)
    return mod


def snapshot(state: str, dest, paths=SNAPSHOT_PATHS) -> Path:
    """Write ``paths`` in code state ``state`` to ``dest``: git archive of r0 or r1, plus r3's files (and r2.patch)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    base = R0 if state == "r0" else R1
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", base, *paths], capture_output=True,
                         check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(dest, filter="data")
    if state in ("r2", "r3"):
        for path in R3_BLOBS:
            if any(path == p or path.startswith(p + "/") for p in paths):
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                (dest / path).write_bytes(text(state, path).encode("utf-8"))
    return dest


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "snapshot" or sys.argv[2] not in STATES:
        sys.exit("usage: gitsrc.py snapshot r0|r1|r2|r3 <dir>")
    print(snapshot(sys.argv[2], sys.argv[3]))
