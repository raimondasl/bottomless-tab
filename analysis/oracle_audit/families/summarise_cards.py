"""Structural summary of every admitted card (read-only)."""
import json, glob, math, sys
import numpy as np
from bottomless.scm import Instance

out = []
for path in sorted(glob.glob("instances/*.json")):
    card = json.load(open(path))
    inst = Instance.from_card(card)
    t = inst.target
    ch = inst.children(t)
    # non-finite params check
    finite = True
    for nd in inst.nodes:
        if nd.mechanism is not None:
            m = nd.mechanism
            for k, v in m._arrays.items():
                if not np.all(np.isfinite(v)): finite = False
            if not (math.isfinite(m.shift) and math.isfinite(m.scale)): finite = False
        if not (math.isfinite(nd.noise.sd) and math.isfinite(nd.warp.a) and math.isfinite(nd.warp.b)): finite = False
    noise_all = {}
    for nd in inst.nodes:
        noise_all[nd.noise.family] = noise_all.get(nd.noise.family, 0) + 1
    warps = {}
    for j, nd in enumerate(inst.nodes):
        if j == t: continue
        warps[nd.warp.kind] = warps.get(nd.warp.kind, 0) + 1
    child_info = []
    for c in ch:
        nd = inst.nodes[c]
        child_info.append(dict(node=c, mech=nd.mechanism.kind, n_par=len(nd.parents), noise=nd.noise.family,
                               nu=nd.noise.nu, sd=round(nd.noise.sd, 4), warp=nd.warp.kind, warp_a=round(nd.warp.a, 3),
                               pairs_with_t=[p for p in nd.mechanism._pairs if nd.parents.index(t) in (p[0], p[1])],
                               ))
    rec = dict(id=inst.instance_id, family=inst.family, dv=inst.design_version, d=inst.d, target=t,
               target_parents=len(inst.nodes[t].parents), target_mech=inst.nodes[t].mechanism.kind,
               target_noise=inst.nodes[t].noise.family, target_sd=round(inst.nodes[t].noise.sd, 4),
               n_children=len(ch), children=child_info, noise_counts=noise_all, warp_counts=warps,
               max_exp_a=max([nd.warp.a for j, nd in enumerate(inst.nodes) if nd.warp.kind == "exp"], default=None),
               max_sinh_a=max([nd.warp.a for j, nd in enumerate(inst.nodes) if nd.warp.kind == "sinh"], default=None),
               thresholds=inst.thresholds, finite=finite, attempt=card["meta"].get("attempt"),
               in_band=card["meta"].get("in_band"), n_classes=inst.n_classes, task=inst.task,
               schema=card["schema_version"], gv=inst.generator_version)
    out.append(rec)
    print(json.dumps(rec))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
