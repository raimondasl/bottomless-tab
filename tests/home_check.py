"""The tests' check that no output names the home folder (2026-12-12).

The home folder's name is looked for as a whole path segment, after a slash or a backslash (JSON-escaped included) or
after "pytest-of-" (pytest's temporary folders), never as a bare substring. A bare substring check failed whenever the
name also occurs in an output's fixed text: as "root" in "--raw-root" (a container run as root), as "runner" (a hosted
CI machine), or as a short name inside a longer word, such as "sam" in "same". A path under the home folder is still
caught, also at the end of a sentence; the name in plain text that is not a path, such as "user: sam", is not.
"""

from __future__ import annotations

import re
from pathlib import Path


def names_home(text: str, name: str | None = None) -> bool:
    """Whether ``text`` holds the home folder's name (or ``name``) as a path segment, in any letter case."""
    name = Path.home().name if name is None else name
    pattern = r"(?:(?<=[\\/])|(?<=pytest-of-))" + re.escape(name) + r"(?![\w-]|\.\w)"
    return bool(name) and re.search(pattern, text, re.IGNORECASE) is not None
