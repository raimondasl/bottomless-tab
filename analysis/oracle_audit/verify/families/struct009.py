import json
import sys
from pathlib import Path

from bottomless.scm import Instance

ROOT = Path(__file__).resolve().parents[4]  # repo root
iid = sys.argv[1] if len(sys.argv) > 1 else "pool-009"
inst = Instance.from_card(json.loads((ROOT / "instances" / f"{iid}.json").read_text()))
for j, n in enumerate(inst.nodes):
    m = n.mechanism
    desc = "root" if m is None else f"{m.kind} scale={m.scale:.4g} shift={m.shift:.4g}"
    extra = ""
    if m is not None and m.kind in ("linear", "product"):
        extra = f" w={[round(float(x), 3) for x in m._arrays['w']]}"
        if m._pairs:
            extra += f" pairs={[(i, k, round(q, 3)) for i, k, q in m._pairs]}"
    print(f"{j:2d} {'T' if j == inst.target else ' '} pa={n.parents} {desc}{extra} noise={n.noise.family}"
          f"(sd={n.noise.sd:.3f}, nu={n.noise.nu}) warp={n.warp.kind}(a={n.warp.a:.3f})")
