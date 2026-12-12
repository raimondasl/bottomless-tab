"""The invariance verifier's inline summary of timing.jsonl (transcribed from its `python -c` command; the only change
is the script-relative path): CPU ms per row old -> new per card, and the total of the per-card minimum CPU times."""
import json, os
rows={}
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'timing.jsonl')):
    r=json.loads(l); rows[r['instance']]=r
to=tn=0
for k in sorted(rows):
    r=rows[k]; to+=min(r['cpu_old']); tn+=min(r['cpu_new'])
    print(f"{k}: old {r['ms_row_old']:.4f} ms/row  new {r['ms_row_new']:.4f} ms/row  ratio {r['ratio_cpu_min']:.3f}  (cpu old {[round(x,2) for x in r['cpu_old']]} new {[round(x,2) for x in r['cpu_new']]})")
print('total min cpu old', round(to,2), 'new', round(tn,2), 'ratio', round(tn/to,3))
