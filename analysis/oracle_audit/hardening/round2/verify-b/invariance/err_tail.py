"""r3's err on every card, size and path (arrays/*.npz from inv.py): max, 99.99% quantile, rows above 1e-13 and 2e-13,
whether the round-off floor sets err on every row, and the widest mass interval.

Transcribes the invariance verifier's inline ``python -c`` command; its terminal output is err_tail_out.txt. The arrays
are gitignored: inv.py writes them. usage: uv run python err_tail.py"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(HERE, 'arrays', '*.npz'))):
    a = np.load(f); e = a['e_r3']
    print(os.path.join('arrays', os.path.basename(f)), 'max %.2e'%e.max(), 'q99.99 %.2e'%np.quantile(e,0.9999), '>1e-13:', int((e>1e-13).sum()), '>2e-13:', int((e>2e-13).sum()), 'floor==err', bool(np.all(a['floor']>=e)), 'hi-lo max %.3g'%(a['hi']-a['lo']).max())
