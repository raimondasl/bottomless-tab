"""Summarise the admitted cards: family, target, children (mechanism, noise), warps, student-t roots."""
import json
import sys
from pathlib import Path

from bottomless.scm import Instance

ROOT = Path(__file__).resolve().parents[4]  # repo root
for p in sorted((ROOT / "instances").glob("*.json")):
    card = json.loads(p.read_text())
    inst = Instance.from_card(card)
    t = inst.target
    tn = inst.nodes[t]
    print(f"== {inst.instance_id} fam={inst.family} d={inst.d} t={t} tnoise={tn.noise.family} sd={tn.noise.sd:.3f} "
          f"tmech={tn.mechanism.kind} npar={len(tn.parents)} hash_ok={inst.card_hash()==card['meta']['admission']['card_hash']}")
    for c in inst.children(t):
        n = inst.nodes[c]
        m = n.mechanism
        j = n.parents.index(t)
        pairs = [pr for pr in m._pairs if j in pr[:2]] if m.kind == "product" else []
        print(f"   child {c}: mech={m.kind} parents={n.parents} jt={j} noise={n.noise.family} sd={n.noise.sd:.3f} "
              f"nu={n.noise.nu} warp={n.warp.kind} a={n.warp.a:.3f} pairs_on_t={pairs}")
    st = [(j, round(n.noise.nu, 2), n.warp.kind) for j, n in enumerate(inst.nodes) if n.noise.family == "student_t"]
    curved = [(j, n.warp.kind, round(n.warp.a, 3)) for j, n in enumerate(inst.nodes) if n.warp.kind in ("exp", "sinh")]
    print(f"   student_t nodes: {st}")
    print(f"   curved warps: {curved}")
