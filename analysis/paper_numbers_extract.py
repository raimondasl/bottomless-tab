"""The decisions log's lines that state a number the paper prints, as a committed extract.

The decisions log, `results/decisions.md`, stays private (the researcher's decision of 2026-12-04). The paper's
numbers are read from committed files by `analysis/paper_numbers.py`, and 17 of its spec entries read 11 lines of the
log. On 2026-12-06 the researcher approved committing those lines as an extract, provided all are technical, with
nothing personal and no opinion of theirs (results/decisions.md, 2026-12-06). This script writes the extract and
points the 17 entries at it, so that the private repository and the public copy read the same files.

    uv run python -m analysis.paper_numbers_extract build [--repoint]
    uv run python -m analysis.paper_numbers_extract check

`build` collects every spec entry whose file is the log, checks each line against the log and the entry's
line_sha256, and writes `results/paper-numbers/decisions-extract.md`: per log line, in log order, a comment line with
its line number and sha256, then the line byte for byte, then a blank line. `--repoint` then rewrites those entries'
`file` and `md.line` in the spec files in place (their regex and line_sha256 stay, since the line is the same).
`check` reads the extract and confirms every copied line against the log: a private-repository check.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = "results/decisions.md"
EXTRACT = "results/paper-numbers/decisions-extract.md"
SPEC_DIR = ROOT / "analysis" / "paper_numbers_spec"
HEADER = """# The decisions log's lines that state a number the paper prints

The decisions log, `results/decisions.md`, stays private. `analysis/paper_numbers.py` reads every number the paper
prints from committed files, and these are the log's lines it needs, copied byte for byte by
`analysis/paper_numbers_extract.py`. Before each line, a comment gives its line number in the log and its sha256.
"""
SRC_RE = re.compile(r"^<!-- results/decisions\.md line (\d+) sha256 ([0-9a-f]{64}) -->$")
ENTRY_RE = re.compile(r'("file": )"results/decisions\.md"(,\s*"md": \{"line": )(\d+)')


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def log_lines() -> list[str]:
    return (ROOT / LOG).read_bytes().decode("utf-8").split("\n")


def collect() -> dict[int, str]:
    """{log line number: line sha256} over every spec entry that reads the log, each checked against the log."""
    from analysis import paper_numbers as pn

    lines = log_lines()
    want: dict[int, str] = {}
    for sf in pn.load_specs(SPEC_DIR):
        for e in sf.entries:
            if e.file != LOG:
                continue
            if e.kind != "md":
                raise SystemExit(f"{e.id}: reads the log by {e.kind}, not a line")
            n, h = int(e.locator["line"]), e.locator.get("line_sha256")
            if sha(lines[n - 1]) != h:
                raise SystemExit(f"{e.id}: log line {n} is not the spec's line (sha256)")
            if want.setdefault(n, h) != h:
                raise SystemExit(f"log line {n}: two spec entries give different sha256s")
    return want


def build(repoint: bool) -> int:
    want = collect()
    if not want:
        raise SystemExit("no spec entry reads the log (already repointed?)")
    lines = log_lines()
    out = [HEADER]
    where: dict[int, int] = {}
    for n in sorted(want):
        out.append(f"<!-- results/decisions.md line {n} sha256 {want[n]} -->")
        out.append(lines[n - 1])
        out.append("")
    text = "\n".join(out[:1]) + "\n" + "\n".join(out[1:])
    # line numbers in the written file
    for k, ln in enumerate(text.split("\n"), 1):
        m = SRC_RE.match(ln)
        if m:
            where[int(m.group(1))] = k + 1
    p = ROOT / EXTRACT
    with open(p, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    written = text.split("\n")
    for n, k in where.items():
        assert sha(written[k - 1]) == want[n], n
    print(f"wrote {EXTRACT}: {len(want)} log lines; sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    if repoint:
        total = 0
        for f in sorted(SPEC_DIR.glob("*.json")):
            s = f.read_bytes().decode("utf-8")
            new, k = ENTRY_RE.subn(lambda m: f'{m.group(1)}"{EXTRACT}"{m.group(2)}{where[int(m.group(3))]}', s)
            if k:
                with open(f, "w", encoding="utf-8", newline="") as fh:
                    fh.write(new)
                total += k
                print(f"repointed {k} entries in {f.relative_to(ROOT).as_posix()}")
        print(f"repointed {total} entries in all")
    return 0


def check() -> int:
    lines = log_lines()
    ext = (ROOT / EXTRACT).read_bytes().decode("utf-8").split("\n")
    bad, n_ok = 0, 0
    for k, ln in enumerate(ext):
        m = SRC_RE.match(ln)
        if not m:
            continue
        n, h = int(m.group(1)), m.group(2)
        copied = ext[k + 1]
        if sha(copied) != h or lines[n - 1] != copied:
            print(f"differs: log line {n}")
            bad += 1
        else:
            n_ok += 1
    print(f"extract lines checked against the log: {n_ok} equal, {bad} differ")
    return 0 if bad == 0 and n_ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--repoint", action="store_true")
    sub.add_parser("check")
    a = ap.parse_args(argv)
    return build(a.repoint) if a.cmd == "build" else check()


if __name__ == "__main__":
    sys.exit(main())
