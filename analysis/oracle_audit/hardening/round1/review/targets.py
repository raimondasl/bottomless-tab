import glob, json
from bottomless.scm import Instance
for f in sorted(glob.glob("instances/pool-*.json")):
    d = json.load(open(f))
    try:
        inst = Instance.from_card(d)
    except Exception as e:
        print(f, "load fail", type(e).__name__, e, list(d)[:10]); continue
    t = inst.target
    nz = inst.nodes[t].noise
    ch = inst.children(t)
    print(f, "target", t, nz.family, nz.nu, "children", [(c, inst.nodes[c].noise.family, inst.nodes[c].mechanism.kind) for c in ch])
