"""The implementer's before/after comparison (transcribes its `paste | awk` ratio line and its `python -c` npz check;
the only change is the paths): CPU seconds per card from t_before.txt / t_after.txt, then, if the npz files that
`timing.py before_final orig` and `timing.py after_final` write are present, max |dP| after vs before and max err after.
usage: timing_compare.py [npz_dir]   (default: this folder, where timing.py writes them; *.npz is gitignored)"""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
for la, lb in zip(open(os.path.join(H, "t_before.txt")), open(os.path.join(H, "t_after.txt"))):
    a, b = la.split(), lb.split()
    print(f"{a[1]} before {a[3]} after {b[3]} ratio {float(b[3][:-1]) / float(a[3][:-1]):.3f}")
N = sys.argv[1] if len(sys.argv) > 1 else H
if os.path.exists(os.path.join(N, "out_before_final.npz")) and os.path.exists(os.path.join(N, "out_after_final.npz")):
    a=np.load(os.path.join(N, 'out_before_final.npz')); b=np.load(os.path.join(N, 'out_after_final.npz'))
    print('max|dP| after vs before', max(np.abs(a[k]-b[k]).max() for k in a.files if k.endswith('_P')), 'max err after', max(b[k].max() for k in b.files if k.endswith('_err')))
else:
    print("(npz files not found: run timing.py before_final orig and timing.py after_final first, with REPS=5)")
