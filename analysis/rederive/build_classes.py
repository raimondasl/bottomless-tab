"""Build docs/rederive/classes.json, the comparator's class map, from the group sheets' token tables.

Each group sheet docs/rederive/<group>.md has a section 5 table (| id | meaning | how computed | format | class | notes |)
with one row per token of docs/rederive/tokens/<group>.json. This script reads each row's id and class (E, B, M, S, T),
checks that every listed token appears exactly once, and adds what the comparator's rule needs
(results/decisions.md, 2026-12-05 (evening)):

- B, an interval end (`..._lo` / `..._hi`): "interval" = the other end;
- B, a count of undefined replicates (C35.share_k*_undef, C82.sens_boot_undef): "count_of_B" = 2000;
- B, a share of replicates or a bootstrap or BH-adjusted p-value: "share_of_B" = the test's B (20,000 for G3's
  primary family: C20.undef_share, C44.p_boot, C44.sel_share; 2,000 for the BH members);
- B, a bootstrap SE or MDD (vprime): "se_of_B" = 2000;
- M: "model" ("h1" for C20, else "linear") and "stat" ("end" with "interval" for an interval end, else "beta");
- S: "orig_se" = the token C06.sim_<n>_se for a mean, {"sd_of_R": 600} for the SE itself.

Three rows whose cells contain a literal "|" are read by the fixed classes below (each checked against the sheet).

    uv run python -m analysis.rederive.build_classes [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEETS = ROOT / "docs" / "rederive"
OUT = SHEETS / "classes.json"
SHARED = {"loops", "edits", "replay"}
CLASSES = {"E", "B", "M", "S", "T"}
# Rows whose meaning cell holds a literal "|", so the split misplaces the class cell: id -> (class, text the row holds).
FIXED = {"C37.check_flag": ("E", "| raw | E |"), "C01.dp_bound": ("T", "| 4E | raw | T |"),
         "C01.dp_obs": ("T", "| 4E | raw | T |")}


def partner(t: str) -> str | None:
    m = re.match(r"(.*[._])(lo|hi)([._].*)?$", t)
    if not m:
        return None
    return m.group(1) + ("hi" if m.group(2) == "lo" else "lo") + (m.group(3) or "")


def read_rows() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for sheet in sorted(SHEETS.glob("*.md")):
        g = sheet.stem
        if g in SHARED:
            continue
        lines = sheet.read_text(encoding="utf-8").split("\n")
        start = next(i for i, l in enumerate(lines) if l.startswith("## 5"))
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        seen: dict[str, str] = {}
        for l in lines[start:end]:
            if not l.startswith("|") or l.startswith("|---") or l.startswith("| id"):
                continue
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            tid = cells[0].strip("` ")
            if tid in FIXED:
                cls, must = FIXED[tid]
                if must not in l:
                    raise SystemExit(f"{g}: fixed row {tid} changed")
            else:
                cls = cells[4].strip("` *") if len(cells) >= 6 else ""
            if cls not in CLASSES:
                raise SystemExit(f"{g}: {tid} has class {cls!r}")
            if tid in seen or tid in rows:
                raise SystemExit(f"{g}: {tid} listed twice")
            seen[tid] = cls
        listed = [r["id"] for r in json.loads((SHEETS / "tokens" / f"{g}.json").read_text(encoding="utf-8"))]
        if sorted(listed) != sorted(seen):
            raise SystemExit(f"{g}: table ids differ from the token list "
                             f"(missing {sorted(set(listed) - set(seen))[:5]}, extra {sorted(set(seen) - set(listed))[:5]})")
        for tid, cls in seen.items():
            rows[tid] = {"group": g, "class": cls}
    return rows


def build() -> dict[str, dict]:
    rows = read_rows()
    out: dict[str, dict] = {}
    for t in sorted(rows):
        d = dict(rows[t])
        c, g = d["class"], d["group"]
        p = partner(t)
        if c == "B":
            if p and p in rows:
                d["interval"] = p
            elif re.match(r"C35\.share_k\d+_undef$", t) or t == "C82.sens_boot_undef":
                d["count_of_B"] = 2000
            elif t in ("C20.undef_share", "C44.p_boot", "C44.sel_share"):
                d["share_of_B"] = 20000
            elif re.search(r"p_?bh", t):
                d["share_of_B"] = 2000
            elif g == "vprime" and (t.endswith("_se") or ".mdd_" in t):
                d["se_of_B"] = 2000
            else:
                raise SystemExit(f"B token without a rule form: {t}")
        elif c == "M":
            d["model"] = "h1" if t.startswith("C20.") else "linear"
            if p and p in rows:
                d["stat"], d["interval"] = "end", p
            else:
                d["stat"] = "beta"
        elif c == "S":
            m = re.match(r"(C06\.sim_\d+)(_se)?$", t)
            if not m:
                raise SystemExit(f"S token without a rule form: {t}")
            d["orig_se"] = {"sd_of_R": 600} if m.group(2) else m.group(1) + "_se"
        out[t] = d
    for t, d in out.items():
        if "interval" in d:
            o = out[d["interval"]]
            if o.get("interval") != t or o["class"] != d["class"]:
                raise SystemExit(f"interval partners disagree: {t}, {d['interval']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the committed file instead of writing it")
    a = ap.parse_args(argv)
    text = json.dumps(build(), indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    if a.check:
        same = OUT.read_text(encoding="utf-8") == text
        print("classes.json " + ("matches" if same else "differs"))
        return 0 if same else 1
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}: {len(json.loads(text))} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
