"""The invariance verifier's inline one-line-per-card view of big.jsonl (transcribed from its `python -c` command; the
only change is the script-relative path)."""
import json, os
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'big.jsonl')):
    r=json.loads(l); k=r['kinks']
    print(r['instance'], 'dP %.2e'%r['max_abs_dP'], 'err o/n %.2e/%.2e'%(r['max_err_old'],r['max_err_new']), 'win', r['window_rows_differ'], 'scanEq', r['scan_sequence_identical'], 'ext', r['extension_rows'], r['extension_certified'], 'resolve', r['resolve_rows'], 'flag', r['locate_flagged'], 'kinkDif', k.get('rows_count_differs','-'), 'rootdz', k.get('max_abs_root_diff','-'), 'kflag', k.get('new_flagged','-'), 'pan', r['panels_rows_differ'], r['rows_panels_gt32_old'], r['rows_panels_gt32_new'], 'inf', r['inf_err_rows_new'], 'warn', len(r['warn_old'])+len(r['warn_new']), 'errgt1e-14', r['rows_err_above_1e-14_new'])
