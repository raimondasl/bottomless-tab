"""bottomless/oracle.py at gitsrc.NEW (607a198) with the implementer's experiment, from git: in _resolve, only the
bisection points of cells whose residual change exceeds panel_tv become panel edges. sweep_exp.py times it.
The implementer's copy was the final working-tree oracle (= 607a198) with these edits; the code run here is that text.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gitsrc  # noqa: E402

EDITS = [
    gitsrc.ABS_IMPORT,
    ("            new.append((cr, mid, vm))", "            new.append((cr, mid, vm, ratio > cfg.panel_tv))"),
    ("            nr, nz, nv = (np.concatenate([c[k] for c in new]) for k in range(3))",
     "            nr, nz, nv, split = (np.concatenate([c[k] for c in new]) for k in range(4))"),
    ("            er, ez = np.concatenate([er, nr]), np.concatenate([ez, nz])",
     "            er, ez = np.concatenate([er, nr[split]]), np.concatenate([ez, nz[split]])"),
]
gitsrc.exec_into(globals(), gitsrc.NEW, "bottomless/oracle.py", EDITS)
