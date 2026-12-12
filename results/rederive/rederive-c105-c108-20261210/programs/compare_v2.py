"""Compare every C105/C106/C107 entry with the blind second implementations' outputs (C1_v2_out.json, C2_v2_out.json).

Counts (int, int_commas) must be equal exactly. Every other number: the v2 value formatted with the entry's own fmt
must equal the entry's expect (U+2212 and ASCII '-' the same; a trailing '%' ignored). v2's own token texts are also
compared after normalisation; a text difference whose value agrees under our format is a format guess, listed apart.
"""
import json
import sys
from pathlib import Path

ROOT = Path("C:/Users/raimo/bottomless")
sys.path.insert(0, str(ROOT))
from analysis import paper_numbers as pn  # noqa: E402

SP = Path(sys.argv[1])
SPEC = ROOT / "analysis" / "paper_numbers_spec"
c1 = json.loads((SP / "C1_v2_out.json").read_text(encoding="utf-8"))
c2 = json.loads((SP / "C2_v2_out.json").read_text(encoding="utf-8"))
v2_c2 = {**c2["C106"], **c2["C107"]}


def norm(s):
    s = str(s).replace(pn.MINUS, "-")
    return s[:-1] if s.endswith("%") else s


res = {"compared": 0, "count_compared": 0, "mismatches": [], "missing_in_v2": [], "v2_text_format_only": [],
       "v2_extra_ids": [], "c39_refs": []}
ours = {}
for name in ("c105.json", "c106.json", "c107.json"):
    for e in pn.load_spec_file(SPEC / name).entries:
        ours[e.id] = e
        base = e.id[:-4] if e.id.endswith("_pct") else e.id
        kind, _ = pn.parse_fmt(e.fmt)
        if e.id.startswith("C105."):
            v2_text = c1["c105_tokens"].get(e.id)
            try:
                v2_val = pn.walk_json(c1, e.locator)
            except pn.Refused as x:
                v2_val = None
                res["missing_in_v2"].append([e.id, f"v2 rows: {x}"])
        else:
            rec = v2_c2.get(base)
            if rec is None:
                res["missing_in_v2"].append([e.id, "no v2 token"])
                continue
            v2_val, v2_text = rec["value"], rec["text"]
            if e.id != base:
                v2_text = None  # prose variant: v2 has no pct:0 text
        if v2_val is None:
            continue
        res["compared"] += 1
        if kind in ("int", "int_commas"):
            res["count_compared"] += 1
            ok = (not isinstance(v2_val, bool)) and float(v2_val).is_integer() and int(v2_val) == int(
                pn.to_number(pn.locate(e, pn.Sources(ROOT))))
            if not ok:
                res["mismatches"].append({"id": e.id, "ours": e.expect, "v2_value": v2_val, "rule": "count exact"})
                continue
        if kind == "raw":
            v2_fmt = v2_val if isinstance(v2_val, str) else repr(v2_val)
        else:
            v2_fmt = pn.format_value(v2_val, e.fmt)
        if norm(v2_fmt) != norm(e.expect):
            res["mismatches"].append({"id": e.id, "ours": e.expect, "v2_value": v2_val, "v2_in_our_fmt": v2_fmt,
                                      "v2_text": v2_text})
            continue
        if v2_text is not None and norm(v2_text) != norm(e.expect):
            res["v2_text_format_only"].append({"id": e.id, "ours": e.expect, "v2_text": v2_text, "v2_value": v2_val})
# v2 ids we did not create
for k in list(c1["c105_tokens"]) + list(v2_c2):
    if k.startswith("(") and k.endswith(")"):
        continue
    if k not in ours:
        res["v2_extra_ids"].append(k)
# v2's references to C39 tokens, against C39's spec expects
c39 = {e.id: e for e in pn.load_spec_file(SPEC / "c34-c42.json").entries}
for k, rec in v2_c2.items():
    if k.startswith("(") and k.endswith(")"):
        cid = k[1:-1]
        e = c39.get(cid)
        res["c39_refs"].append({"id": cid, "ours": e.expect if e else None,
                                "v2_in_our_fmt": pn.format_value(rec["value"], e.fmt) if e else None,
                                "agree": bool(e) and norm(pn.format_value(rec["value"], e.fmt)) == norm(e.expect)})
res["n_ours"] = len(ours)
res["v2_c105_tokens"] = len(c1["c105_tokens"])
res["v2_c2_tokens"] = {"C106": len(c2["C106"]), "C107": len(c2["C107"])}
res["v2_c1_checks_all_ok"] = c1.get("checks_all_ok")
res["v2_c2_checks_all_ok"] = all(c["ok"] for c in c2["checks"])
(SP / "compare_out.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="")
print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:40])) for k, v in res.items()}, ensure_ascii=True))
