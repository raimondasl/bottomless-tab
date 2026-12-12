import json, glob
from bottomless.scm import Instance
for f in sorted(glob.glob("instances/*.json")):
    card = json.load(open(f))
    inst = Instance.from_card(card)
    t = inst.target
    nt = inst.nodes[t]
    ch = inst.children(t)
    desc = []
    for c in ch:
        n = inst.nodes[c]
        j = n.parents.index(t)
        quad = n.mechanism.kind == "product" and any(int(a)==j and int(b)==j for a,b,_ in n.mechanism.params.get("pairs", []))
        desc.append(f"{n.mechanism.kind}{'(quad)' if quad else ''}/{n.noise.family}/sd={n.noise.sd:.3f}/{n.warp.kind}/npar={len(n.parents)}")
    print(f"{f}: fam={inst.family} d={inst.d} K={inst.n_classes} thr={[round(x,4) for x in inst.thresholds]} target {nt.mechanism.kind}/{nt.noise.family}/sd={nt.noise.sd:.3f} np={len(nt.parents)}; children: {desc}; card_meta_keys={sorted(card.get('meta',{}).keys())[:12]}")
