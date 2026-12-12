"""The adversarial verifier's comparison of the N1 hidden-mode scan before and after hardening (transcribed from its
inline heredoc; the only change is the paths): out_hidden_mode.txt (hardened oracle, this folder) against the audit's
analysis/oracle_audit/numerics/hidden_mode_out.txt (pre-hardening oracle)."""
import os
import re
A = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(A, "..", "..", "..", "numerics", "hidden_mode_out.txt")
def parse(fn):
    rows=[]
    for l in open(fn,encoding='utf-8'):
        if 'mu=' not in l: continue
        d=re.search(r'\|dP\|=([0-9.e+-]+)',l)
        e=re.search(r'err=([0-9.e+-]+|inf)',l)
        w=re.search(r'warn=(\d+)',l)
        ref=re.search(r'ref P1=(\S+)',l)
        b=re.search(r'brute P1=(\S+)',l); p=re.search(r'prod P1=(\S+)',l)
        rows.append(dict(dP=float(d.group(1)) if d else None, err=e.group(1) if e else None, warn=w.group(1) if w else None, ref=ref.group(1), brute=b.group(1), prod=p.group(1) if p else 'EXC', line=l.strip()[:60]))
    return rows
new=parse(os.path.join(A, "out_hidden_mode.txt")); old=parse(O)
print(len(new),len(old))
import math
bad_old=[i for i,r in enumerate(old) if r['dP'] is not None and r['dP']>1e-9]
bad_new=[i for i,r in enumerate(new) if r['dP'] is not None and r['dP']>1e-9]
print('old rows |dP|>1e-9:',len(bad_old),'new:',len(bad_new))
print('max new dP', max(r['dP'] for r in new if r['dP'] is not None))
print('new warn>0', sum(1 for r in new if r['warn'] not in (None,'0')))
refx=[i for i,r in enumerate(new) if r['ref'].startswith('EXC')]
print('ref EXC new',len(refx), 'old', sum(1 for r in old if r['ref'].startswith('EXC')))
# ref vs brute where both numeric
mx=0
for r in new:
    try:
        a=float(r['ref']); b=float(r['brute']); mx=max(mx,abs(a-b))
    except: pass
print('max |ref-brute| (P1, printed 6 sig digits)', mx)
for i in bad_old: print('old bad', old[i]['line'], old[i]['prod'], '-> new', new[i]['prod'], new[i]['err'], 'brute', new[i]['brute'], 'dP', new[i]['dP'])
