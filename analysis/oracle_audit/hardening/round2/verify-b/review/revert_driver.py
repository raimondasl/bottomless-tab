"""Revert one round-2-b rule at a time in a scratch copy of the repo and run ALL of tests/test_oracle_hardening.py
(plus the admitted-card tests for the fast-path reverts). Usage: uv run --project <repo> --no-sync python revert_driver.py [names]

The scratch copy is bottomless/, controls/, harness/, instances/, tests/ and pyproject.toml in code state r3 (round
2-b, from git via ../../gitsrc.py), unpacked into a temporary folder that is removed at the end. In round 2-b it was a
cp -r of the working tree (review/repo/), which matches that snapshot file for file."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # round2/
import gitsrc  # noqa: E402

HERE = pathlib.Path(__file__).parent
R = gitsrc.snapshot("r3", tempfile.mkdtemp(prefix="round2b-revert-"))
O = "bottomless/oracle.py"
SRC = {O: gitsrc.text("r3", O)}
H = "tests/test_oracle_hardening.py"
VARIANTS = {
    "A_old_pieces": [(O, "    size = max(1, size)\n    return (slice(s, min(n, s + size)) for s in range(0, n, size))",
                      "    return (slice(s, min(n, s + size)) for s in range(0, n, max(1, size)))")],
    "B_old_pieces_no_column_blocks": [
        (O, "    size = max(1, size)\n    return (slice(s, min(n, s + size)) for s in range(0, n, size))",
         "    return (slice(s, min(n, s + size)) for s in range(0, n, max(1, size)))"),
        (O, "            if g * lp.units <= cfg.point_budget:\n", "            if True:\n")],
    "B2_no_column_blocks_only": [(O, "            if g * lp.units <= cfg.point_budget:\n", "            if True:\n")],
    "C_no_live_cells_in_hull": [(O, "        np.minimum.at(lo, cr[live], ca[live])\n        np.maximum.at(hi, cr[live], cb[live])\n", "")],
    "D_no_sum_rule": [(O, "(total + rise <= cfg.cell_sum_nats)", "True")],
    "E_no_prior_in_walk": [(O, "        cd = np.sqrt(cd * cd + dp * dp)", "        cd = np.sqrt(cd * cd + 0.0 * dp)")],
    "F_round_off_at_max_node": [(O, "        at = np.stack([(cmass < q * cmass[:, -1:]).sum(axis=1) for q in (0.01, 0.99)], axis=1)",
                                 "        at = np.stack([vals.reshape(r, -1).argmax(axis=1)] * 2, axis=1)")],
    "F2_round_off_at_median": [(O, "for q in (0.01, 0.99)], axis=1)", "for q in (0.5, 0.5)], axis=1)")],
    "G_cap_by_width": [(O, "floor[k] = np.maximum(floor[k], self._round_off(sub, zq[k, c], dens[k]))",
                        "floor[k] = np.maximum(floor[k], self._round_off(sub, zq[k, c], 1.0 / (hi[k] - lo[k])))")],
    "H_no_run_edges": [(O, "        er = np.concatenate([cr[(band > prev) | run], cr[last]])\n        ez = np.concatenate([ca[(band > prev) | run], cb[last]])",
                        "        er, ez = cr[band > prev], ca[band > prev]")],
    "EH_no_prior_walk_no_run_edges": [
        (O, "        cd = np.sqrt(cd * cd + dp * dp)", "        cd = np.sqrt(cd * cd + 0.0 * dp)"),
        (O, "        er = np.concatenate([cr[(band > prev) | run], cr[last]])\n        ez = np.concatenate([ca[(band > prev) | run], cb[last]])",
         "        er, ez = cr[band > prev], ca[band > prev]")],
    "I_walk_max_not_rss": [(O, "                q = q + (t / sc) ** 2\n            return np.sqrt(q) / cfg.panel_tv",
                            "                q = np.maximum(q, t / sc)\n            return q / cfg.panel_tv")],
    "M_no_cell_pieces": [(O, "        k = np.maximum(1, np.ceil(2.0 * cd)).astype(int)", "        k = np.ones(cd.size, dtype=int)")],
    "J_nan_floor_not_flagged": [(O, "        floor[np.isnan(floor)] = np.inf  # e.g. 0 x inf when a saturated unit's terms overflow: flag the row\n", "")],
    "K_gaussian_rule_T_over_s": [(O, "        return (np.minimum(np.abs(ra), np.abs(rb)) + tv) * tv / s ** 2", "        return tv / s")],
    "N_fast_no_prior_in_rss": [(O, "        rho_sq = (step / lp.prior.scale) ** 2\n", "        rho_sq = 0.0 * step\n")],
    "N2_fast_max_not_rss": [(O, "        rho_sq = (step / lp.prior.scale) ** 2\n", "        rho_sq = 0.0 * step\n"),
                            (O, "var, total, rho_sq = np.maximum(var, v), total + v, rho_sq + rho * rho",
                             "var, total, rho_sq = np.maximum(var, v), total + v, np.maximum(rho_sq, rho * rho)")],
    "P_dens_cap_removed": [(O, "slope = np.minimum(1.0 - np.tanh(P @ W + c) ** 2, 16.0 * dens[:, None] / np.abs(W[j]))",
                            "slope = 1.0 - np.tanh(P @ W + c) ** 2"),
                           (O, "out = np.minimum(slope, 16.0 * dens / abs(w[j])) * out + 1.0", "out = slope * out + 1.0")],
    "Q_zone_blocks_single": [(O, "            for blk in _pieces(rows.size, cfg.point_budget // _n_units(mech)):",
                              "            for blk in [slice(0, rows.size)]:")],
}
EXTRA = {"D_no_sum_rule": ["tests/test_oracle_admitted.py"], "N_fast_no_prior_in_rss": ["tests/test_oracle_admitted.py"],
         "N2_fast_max_not_rss": ["tests/test_oracle_admitted.py"]}
only = sys.argv[1:] or list(VARIANTS)
env = dict(os.environ, PYTHONPATH=str(R) + os.pathsep + str(R / "tests"), PYTHONIOENCODING="utf-8",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
try:
    for name in only:
        src = dict(SRC)
        for f, a, b in VARIANTS[name]:
            assert src[f].count(a) == 1, (name, a, src[f].count(a))
            src[f] = src[f].replace(a, b)
        for f, text in src.items():
            (R / f).write_bytes(text.encode("utf-8"))
        p = subprocess.run(["uv", "run", "--project", str(gitsrc.REPO), "--no-sync", "python", "-m", "pytest",
                            "-q", "-p", "no:cacheprovider", "--tb=line", "-x" if False else "-q", H, *EXTRA.get(name, [])],
                           cwd=R, env=env, capture_output=True, text=True, timeout=580)
        lines = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()]
        fails = [ln for ln in lines if ln.startswith("FAILED")]
        print(f"== {name}: exit {p.returncode} ({'caught' if p.returncode else 'NOT CAUGHT'}); {lines[-1][:200]}")
        for ln in fails[:8]:
            print("    ", ln[:220])
        sys.stdout.flush()
finally:
    for f, text in SRC.items():
        (R / f).write_bytes(text.encode("utf-8"))
    shutil.rmtree(R, ignore_errors=True)
