import json, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    print("==", d["instance"], d["family"], "n", d["n"], "secs", d["seconds"])
    print(" oracle_err", d["oracle_err"])
    print(" class_z", d["class_z"])
    for k in ("reliability_equal_width", "reliability_equal_count"):
        r = d[k]; print(f" {k}: chi2 {r['chi2']} df {r['df']} p {r['p']:.3f} max|z| {r['max_abs_z']}")
        print("   bins", [(b["n"], b["mean_P"], b["mean_y"], b["z"]) for b in r["bins"]])
    for k in ("log_loss_clipped", "log_loss_unclipped", "brier", "error"):
        r = d[k]; print(f" {k}: sampled {r['sampled_mean']:.6f} exact {r['exact_mean']:.6f} diff {r['diff']:.2e} se_emp {r['se_empirical']:.2e} z_emp {r['z_empirical']:.2f}" + (f" z_cond {r['z_exact_conditional']:.2f}" if 'z_exact_conditional' in r else ""))
    for k in d:
        if k.startswith("pit_"): print(" ", k, d[k])
