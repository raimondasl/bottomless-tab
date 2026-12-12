"""The invariance verifier's per-card summary table (transcribed from its `python -c` command; the only change is the
script-relative paths): max |dP| on the 20k and 100k rows, PIT-path max |dcdf|, max err old/new, extension-band rows,
and CPU ms per row old -> new."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
c={json.loads(l)['instance']:json.loads(l) for l in open(os.path.join(H, 'compare.jsonl'))}
b={json.loads(l)['instance']:json.loads(l) for l in open(os.path.join(H, 'big.jsonl'))}
t={json.loads(l)['instance']:json.loads(l) for l in open(os.path.join(H, 'timing.jsonl'))}
for k in sorted(c):
    cc=c[k]['class']; bb=b[k]; pp=c[k]['pit']
    print(f"{k} dP20k {cc['max_abs_dP']:.1e} dP100k {bb['max_abs_dP']:.1e} dPIT {pp['max_abs_dcdf']:.1e} errNew {max(cc['max_err_new'],bb['max_err_new']):.1e} errOld {max(cc['max_err_old'],bb['max_err_old']):.1e} ext {cc['extension_rows']+bb['extension_rows']} ms/row {t[k]['ms_row_old']:.3f}->{t[k]['ms_row_new']:.3f} ({t[k]['ratio_cpu_min']:.2f})")
