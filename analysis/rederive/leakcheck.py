"""Scan the re-derivation sheets for printed values before any blind writer reads them.

For each sheet docs/rederive/<unit>.md, every token of the paper's numbers build is a candidate leak: its printed
text, and the text without sign, percent or dollar, with and without thousands commas. A candidate is searched for
when it has a decimal point or a comma, or at least four characters (so "200" or "12" alone, which are settings and
design counts everywhere, are not searched). A group sheet is searched for its own tokens; a shared sheet (no token
list of its own) for every token. A hit is printed with the sheet's line number, for the main session to judge; this
script changes no file.

    uv run python -m analysis.rederive.leakcheck [--numbers PATH] [--sheets DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MINUS = "−"


def candidates(text: str) -> set[str]:
    core = text
    while core and core[0] in "+-$" + MINUS:
        core = core[1:]
    core = core.rstrip("%")
    out = set()
    for c in {text, core, core.replace(",", "")}:
        if len(c) >= 3 and ("." in c or "," in c or len(c) >= 4):
            out.add(c)
    return out


def boundary_hit(line: str, c: str) -> bool:
    """c occurs in line not as part of a longer number (no digit, '.' or ',' digit on either side)."""
    for m in re.finditer(re.escape(c), line):
        a, b = m.start(), m.end()
        before = line[a - 1] if a > 0 else ""
        after = line[b] if b < len(line) else ""
        after2 = line[b + 1] if b + 1 < len(line) else ""
        if before.isdigit() or (before in ".," and a > 1 and line[a - 2].isdigit()):
            continue
        if after.isdigit() or (after in ".," and after2.isdigit()):
            continue
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", default="results/paper-numbers/m4-paper-numbers-20261205/numbers.json")
    ap.add_argument("--sheets", default="docs/rederive")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    nb = json.loads(Path(a.numbers).read_text(encoding="utf-8"))["numbers"]
    sheets = Path(a.sheets)
    total = 0
    for sheet in sorted(sheets.glob("*.md")):
        unit = sheet.stem
        tok_file = sheets / "tokens" / f"{unit}.json"
        if tok_file.exists():
            ids = [r["id"] for r in json.loads(tok_file.read_text(encoding="utf-8"))]
        else:
            ids = sorted(nb)
        lines = sheet.read_text(encoding="utf-8").split("\n")
        hits = []
        for t in ids:
            for c in candidates(nb[t]["text"]):
                for i, line in enumerate(lines, 1):
                    if boundary_hit(line, c):
                        hits.append((i, t, c))
        total += len(hits)
        print(f"{sheet.as_posix()}: {len(hits)} hit(s)")
        for i, t, c in sorted(set(hits)):
            print(f"  line {i}: {t} {c!r}")
    print(f"hits: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
