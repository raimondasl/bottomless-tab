"""The invariance verifier's inline read of the admission record (transcribed from its `python -c` command; the only
change is the repo-root-relative path): how far each recorded admission decision is from its threshold."""
import csv, os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
rows=list(csv.DictReader(open(os.path.join(REPO, 'results', 'admission', 'admission-20261002', 'candidates.csv'))))
print(len(rows), 'candidates;', sum(r['admitted']=='True' for r in rows), 'admitted')
f=lambda r,k: float(r[k]) if r[k] not in ('','nan','None') else float('nan')
import math
m1=min(abs(f(r,'h_over_se_paired')-5) for r in rows if r['status']=='ok')
m2=min(abs(f(r,'max_closure_plan')-0.6) for r in rows if r['status']=='ok')
m3=min(abs(f(r,'max_closure_v3')-0.6) for r in rows if r['status']=='ok' and not math.isnan(f(r,'max_closure_v3')))
m4=min(abs(f(r,'max_single_family_closure')-0.8) for r in rows if r['status']=='ok' and not math.isnan(f(r,'max_single_family_closure')))
print('min margins: |h/se-5|',round(m1,4),' |closure_plan-0.6|',round(m2,4),' |closure_v3-0.6|',round(m3,4),' |single_fam-0.8|',round(m4,4))
print('statuses', set(r['status'] for r in rows))
for r in rows: print(r['candidate_id'], r['status'], r['admitted'], r['h_over_se_paired'], r['max_closure_plan'], r['max_closure_v3'], r['max_single_family_closure'], r['headroom'], r['oracle_max_err'])
