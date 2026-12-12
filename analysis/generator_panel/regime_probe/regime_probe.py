import importlib.util, json, sys, time
from threadpoolctl import threadpool_limits
from bottomless.admission import evaluate_candidate_v3
from bottomless.seeds import PUBLIC_TEST_KEY
spec = importlib.util.spec_from_file_location("rm", "analysis/generator_panel/round2/regime_mixture.py")
rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
out = []
with threadpool_limits(1):
    for i in range(12):
        iid = f"regprobe-{i:02d}"
        t0 = time.time()
        try:
            inst = rm.make_instance(PUBLIC_TEST_KEY, iid)
        except Exception as e:
            print(iid, "UNBUILDABLE", e, flush=True); continue
        r = evaluate_candidate_v3(inst, 3000, 20000, 2000, ("regime-probe", iid))
        plan_lrm = max(r["closures"][k] for k in ("lgbm_default", "rf_default", "mlp_default"))
        rec = {"id": iid, "h_se": round(r["h_over_se_paired"], 2), "plan_rule2_lgbm_rf_mlp": round(plan_lrm, 3),
               "pass_plan_lrm": bool(r["h_over_se_paired"] >= 5 and plan_lrm <= 0.6),
               "boosting_fam": round(r["family_closure"].get("boosting", float("nan")), 3),
               "max_single": round(r["max_single_family_closure"], 3), "ref": r["ref_name"], "s": round(time.time() - t0)}
        out.append(rec); print(json.dumps(rec), flush=True)
print("PASS", sum(o["pass_plan_lrm"] for o in out), "/", len(out))
