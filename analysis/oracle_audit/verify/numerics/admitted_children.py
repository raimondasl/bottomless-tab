"""For each admitted card and each child of the target: global slope bound in z_y, sd/slope, monotonicity,
and the number of residual roots per row for Laplace children (on SCM rows)."""
from vcommon import *
names = [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json")))]
r = drng(PUBLIC_TEST_KEY, "audit", "verify-children")
for nm in names:
    inst = card(nm); t = inst.target
    s = inst.sample(4000, r)
    for c in inst.children(t):
        node = inst.nodes[c]; mech = node.mechanism; j = node.parents.index(t)
        A = mech._arrays
        if mech.kind == "mlp":
            gb = abs(mech.scale) * np.sum(np.abs(A["v"] * A["W"][j]))
            h = A["v"].shape[0]
        elif mech.kind in ("linear", "tanh", "threshold"):
            gb = abs(mech.scale) * abs(A["w"][j]) * (1 if mech.kind != "threshold" else 0.25); h = None
        else:  # product: slope = scale*(w_j + sum pairs)
            terms = [q for i, k, q in mech._pairs if j in (i, k)]
            gb = None; h = None
        # empirical over SCM rows: slope on a z grid [-10, 10] with co-parents from rows
        z = np.linspace(-10, 10, 4001)[None, :].repeat(200, 0)
        fixed = s.Z[:200][:, node.parents]
        f = mech.varying(fixed, j, z)
        d = np.diff(f, axis=1) / (z[0, 1] - z[0, 0])
        emp = np.abs(d).max()
        mono = np.all((d >= -1e-12).all(1) | (d <= 1e-12).all(1))
        line = f"{nm} child {c} {mech.kind:8s} h={h} noise={node.noise.family:9s} sd={node.noise.sd:.3f}  global_bound_slope={gb if gb is None else round(gb,3)}  sd/global={None if gb is None else round(node.noise.sd/gb,3)}  emp_slope(z in +-10, 200 rows)={emp:.3f} sd/emp={node.noise.sd/emp:.3f} monotone_all_rows={mono}"
        if mech.kind == "product":
            line += f" pairs_with_t={[ (i,k,q) for i,k,q in mech._pairs if j in (i,k)]}"
        if node.noise.family == "laplace":
            res = s.Z[:200, c][:, None] - f
            nroots = (np.sign(res[:, :-1]) * np.sign(res[:, 1:]) <= 0).sum(1)
            line += f"  laplace roots per row on [-10,10]: max={nroots.max()}"
        print(line)
