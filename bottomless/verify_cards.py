"""Check a machine's setup against the admitted instance cards.

For each card in instances/: the stored card hash matches its admission record, and regenerating the
candidate from the master key on this machine reproduces the card's structure exactly and its floats to a
tight tolerance. This confirms that the master-seed copy is the right one and that the environment
reproduces the generator. Cards stay canonical either way: scoring always loads the stored card.

    uv run python -m bottomless.verify_cards [--rtol 1e-9]
"""

from __future__ import annotations

import argparse
import json
import math

from threadpoolctl import threadpool_limits

from .pool import try_make_candidate
from .scm import Instance
from .seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT, fingerprint, load_master_key


def compare(a, b, rtol: float, path: str = "") -> tuple[list[str], float]:
    """Structural differences between two card trees, and the largest relative float difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys differ ({sorted(a.keys() ^ b.keys())})"], 0.0
        out, worst = [], 0.0
        for k in a:
            d, w = compare(a[k], b[k], rtol, f"{path}.{k}")
            out += d
            worst = max(worst, w)
        return out, worst
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths differ ({len(a)} vs {len(b)})"], 0.0
        out, worst = [], 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            d, w = compare(x, y, rtol, f"{path}[{i}]")
            out += d
            worst = max(worst, w)
        return out, worst
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return [f"{path}: types differ ({a!r} vs {b!r})"], 0.0
        rel = abs(a - b) / max(abs(a), abs(b), 1e-300) if a != b else 0.0
        return ([f"{path}: {a!r} vs {b!r}"] if not math.isclose(a, b, rel_tol=rtol, abs_tol=1e-300) else []), rel
    return ([] if a == b else [f"{path}: {a!r} vs {b!r}"]), 0.0


def verify(rtol: float = 1e-9) -> list[dict]:
    key = load_master_key()  # in-process only; never printed or written
    if fingerprint(key) != MASTER_KEY_FINGERPRINT:
        raise SystemExit("private/master_seed does not match the project's fingerprint; run `python -m bottomless.seeds check`")
    rows = []
    for path in sorted((REPO_ROOT / "instances").glob("*.json")):
        card = json.loads(path.read_text())
        stored = Instance.from_card(card)
        hash_ok = stored.card_hash() == card["meta"]["admission"]["card_hash"]
        index = int(card["instance_id"].rsplit("-", 1)[1])
        with threadpool_limits(limits=1):
            regen, status = try_make_candidate(key, index)
        if regen is None:
            rows.append({"id": card["instance_id"], "hash_ok": hash_ok, "regenerated": status, "ok": False})
            continue
        fresh = json.loads(regen.card_json())
        strip = lambda c: {k: v for k, v in c.items() if k != "meta"}
        diffs, worst = compare(strip(card), strip(fresh), rtol)
        rows.append({"id": card["instance_id"], "hash_ok": hash_ok, "regenerated": status,
                     "max_rel_diff": worst, "n_diffs": len(diffs), "first_diffs": diffs[:3],
                     "ok": hash_ok and not diffs})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtol", type=float, default=1e-9)
    rows = verify(ap.parse_args().rtol)
    for r in rows:
        print(json.dumps(r))
    bad = [r["id"] for r in rows if not r["ok"]]
    print(f"{len(rows) - len(bad)}/{len(rows)} cards verified" + (f"; FAILED: {bad}" if bad else ""))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
