"""err quantiles of r2 on the 100k class rows of every card (arrays/<card>_100000_class.npz from inv.py), rows above
1e-13, whether the round-off floor sets err on every row, and r1's largest err.

Transcribes the invariance verifier's inline ``python -c`` command; its terminal output is err_quantiles_out.txt.
The arrays are gitignored: inv.py writes them. usage: uv run python err_quantiles.py"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(HERE, 'arrays', '*_100000_class.npz'))):
    a = np.load(f); e = a['e2']
    q = np.quantile(e, [0.5, 0.99, 0.999, 1.0])
    print(os.path.basename(f), 'err r2 q50/q99/q999/max', ' '.join('%.1e'%x for x in q), '| rows >1e-13:', int((e>1e-13).sum()), '| floor==err', bool(np.all(a['floor']>=e)) , '| err r1 max %.1e'%a['e1'].max())
