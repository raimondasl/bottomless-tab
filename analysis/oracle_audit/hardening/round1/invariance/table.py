import json, os
rows=[json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'compare.jsonl'))]
print("CLASS PATH")
print(f"{'card':9} {'fam':14} {'lapl':5} {'maxdP':>9} {'relAbvClip':>10} {'flip':>4} {'errOld':>9} {'errNew':>9} {'winDif':>6} {'scanEq':>6} {'ext':>4} {'extOK':>5} {'resol':>5} {'kinkDif':>7} {'rootDz':>8} {'roots':>7} {'panDif':>6} {'pan>32o/n':>9} {'inf':>3} {'trunc':>8} {'warn':>4}")
for r in rows:
    c=r['class']; k=c['kinks']
    print(f"{r['instance']:9} {r['family']:14} {str(k['laplace_children'])[0]:5} {c['max_abs_dP']:9.2e} {c['max_rel_dP_above_clip']:10.2e} {c['argmax_flips']:4d} {c['max_err_old']:9.2e} {c['max_err_new']:9.2e} {c['window_rows_differ']:6d} {str(c['scan_sequence_identical'])[0]:>6} {c['extension_rows']:4d} {c['extension_certified']:5d} {c['resolve_rows']:5d} {k.get('rows_count_differs','-')!s:>7} {k.get('max_abs_root_diff',0):8.1e} {k.get('total_roots_new','-')!s:>7} {c['panels_rows_differ']:6d} {c['rows_panels_gt32_old']:4d}/{c['rows_panels_gt32_new']:<4d} {c['inf_err_rows_new']:3d} {c['max_trunc_rel']:8.1e} {len(c['warn_old'])+len(c['warn_new']):4d}")
print("PIT PATH")
for r in rows:
    c=r['pit']; k=c['kinks']
    print(f"{r['instance']:9} maxdcdf {c['max_abs_dcdf']:9.2e} errOld {c['max_err_old']:9.2e} errNew {c['max_err_new']:9.2e} winDif {c['window_rows_differ']} scanEq {c['scan_sequence_identical']} ext {c['extension_rows']}/{c['extension_certified']} resolve {c['resolve_rows']} kinkDif {k.get('rows_count_differs','-')} panDif {c['panels_rows_differ']} pan>32 {c['rows_panels_gt32_old']}/{c['rows_panels_gt32_new']} inf {c['inf_err_rows_new']} warn {len(c['warn_old'])+len(c['warn_new'])} dlogZ {c['max_abs_dlog_norm']:.1e}")
print("hash ok all:", all(r['card_hash_ok'] for r in rows), " any error:", [r['instance'] for r in rows if 'error' in r['class'] or 'error' in r['pit']])
print("old_hit_cap16:", {r['instance']:r['class']['kinks'].get('old_hit_cap16') for r in rows if r['class']['kinks']['laplace_children']}, "max roots old/new:", {r['instance']:(r['class']['kinks'].get('max_roots_old'),r['class']['kinks'].get('max_roots_new')) for r in rows if r['class']['kinks']['laplace_children']})
print("rows dP nonzero:", {r['instance']:r['class']['rows_dP_nonzero'] for r in rows})
print("scan points old/new:", {r['instance']:(r['class']['scan_points_old'],r['class']['scan_points_new']) for r in rows})
print("dlo/dhi/dm:", max(max(r[p]['max_abs_dlo'],r[p]['max_abs_dhi'],r[p]['max_abs_dm']) for r in rows for p in ('class','pit')))
