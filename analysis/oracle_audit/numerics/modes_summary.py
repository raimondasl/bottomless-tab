import glob, json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(D, "results", "*.json"))):
    R = json.load(open(f))
    Pp, Pb = np.array(R["P_prod"], float), np.array(R["P_brute"], float)
    cats = np.array(R["cats"])
    nm = np.array([i["n_modes"] if i and "n_modes" in i else 0 for i in R["brute_info"]])
    mv = [i.get("mode_v", []) if i else [] for i in R["brute_info"]]
    wid = np.array([i["width"] if i and "width" in i else np.nan for i in R["brute_info"]])
    d = np.abs(Pp - Pb).max(1)
    bi = np.flatnonzero(nm >= 2)
    second = [sorted(mv[i])[-2] for i in bi]
    notG = np.array([not c.startswith("G_") for c in cats])
    print(f"{R['iid']}: rows {len(cats)}; bimodal (>=2 modes within 40 nats) {bi.size}; second-mode depth range "
          f"{(min(second) if second else float('nan')):.1f}..{(max(second) if second else float('nan')):.1f} nats; max|dP| on bimodal rows "
          f"{(d[bi].max() if bi.size else float('nan')):.1e}; min width bound (non-G rows) {np.nanmin(wid[notG]):.3f}")
    if bi.size:
        cs = {}
        for i in bi: cs[cats[i]] = cs.get(cats[i], 0) + 1
        print("    by category:", cs)
