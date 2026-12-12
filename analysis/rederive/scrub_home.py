"""Replace a Windows home folder in recorded paths with "~", in place, and print each file's sha256 before and after.

The second programs' meta.json files record some paths absolutely (the Python executable in a command, a repo_root
field). A committed file should carry no home path (no user name), so the main session scrubs them before committing.
Only the prefix "<drive>:\\Users\\<name>" or "<drive>:/Users/<name>" (with JSON-escaped backslashes too) changes; the
rest of each path stays, so the record keeps its meaning.

    uv run python -m analysis.rederive.scrub_home FILE [FILE ...]
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

HOME = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[^\\/\"'\s]+")


def main(argv: list[str]) -> int:
    for f in argv:
        p = Path(f)
        b = p.read_bytes()
        s = b.decode("utf-8")
        new, n = HOME.subn("~", s)
        if n:
            p.write_bytes(new.encode("utf-8"))
        print(f"{p.as_posix()}: {n} replaced; sha256 {hashlib.sha256(b).hexdigest()} -> "
              f"{hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
