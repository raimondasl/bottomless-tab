"""Per (card, n, path) code-path summary from results.jsonl: extension band rows (r2 / r1, certified), scan counts,
dense grids, window differences against r1 / r0, kink totals and root differences, how often the round-off floor sets
err, tail mass, extra fine edges, panels, refinement, log_norm differences and warnings.

Transcribes the invariance verifier's inline ``python -c`` command; its terminal output is paths_summary_out.txt.
usage: uv run python paths_summary.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
seen = set()
for l in open(os.path.join(HERE, "results.jsonl")):
    r = json.loads(l); k = (r['card'], r['n'], r['path'])
    if k in seen: continue
    seen.add(k)
    p2, p1, d = r['paths_r2'], r['paths_r1'], r['diff']
    print(k, 'ext r2/r1', p2['extension_rows'], p2['extension_certified'], p1['extension_rows'], p1['extension_certified'],
      'scans', p2['scans'], p1['scans'], 'G>401', p2['scan_G_gt_401_rows'], 'win r1/r0', d['window_rows_differ_r1'], d['window_rows_differ_r0'],
      'scan_id r0', d['scan_sequence_identical_r0'], 'kinks', d.get('kinks_total_r2'), d.get('kinks_vs_r1',{}).get('rows_count_differs'), d.get('kinks_vs_r1',{}).get('max_abs_root_diff'), d.get('kinks_vs_r0',{}).get('rows_count_differs'), d.get('kinks_vs_r0',{}).get('max_abs_root_diff'),
      'floor dom', p2['rows_floor_dominates'], 'floor max %.1e med %.1e'%(p2['floor_max'],p2['floor_median']), 'trunc %.1e'%p2['max_trunc_rel'], 'maxw', p2['fine_max_extra_width'], p1['fine_max_extra_width'], 'panels', p2['panels_values'], p1['panels_values'], r['paths_r0']['panels_values'], 'refined', p2['refined_rows'], p1['refined_rows'], p1['resolve_rows'], 'lnZ d', '%.1e'%d['log_norm_max_abs_d_r1'], 'warn', r['warn'])
