"""The review verifier's inline read of the oracle-G0 cells (transcribed from its `python -c` command; the only change
is the repo-root-relative path): PIT KS p range, the closest model's excess over Bayes, and the oracle error maxima."""
import json, os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
rows=[json.loads(l) for l in open(os.path.join(REPO, 'results', 'oracle-g0', 'oracle-g0-20261003', 'cells.jsonl'))]
print(len(rows), sorted(set(r['instance'] for r in rows)))
ks=[r['pit_ks_p'] for r in rows]; print('KS p', min(ks), max(ks))
mb=[min(m['minus_bayes'] for m in r['models'].values()) for r in rows]; print('closest', min(mb), max(mb))
print('err', max(r['oracle_err_max'] for r in rows), max(r['pit_err_max'] for r in rows))
