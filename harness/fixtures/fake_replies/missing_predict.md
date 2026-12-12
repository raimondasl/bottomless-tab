SUMMARY: random forest

```python
from sklearn.ensemble import RandomForestClassifier


def fit(X, y, seed):
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(X, y)
```
