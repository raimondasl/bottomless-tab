SUMMARY: replace logistic regression by a small LightGBM model

A gradient-boosted tree model should capture non-linear effects that the linear starter misses.

```python
# fake-sandbox: {"model": "lgbm", "params": {"n_estimators": 60, "num_leaves": 15, "learning_rate": 0.05}}
import numpy as np
from lightgbm import LGBMClassifier


def fit(X, y, seed):
    model = LGBMClassifier(n_estimators=60, num_leaves=15, learning_rate=0.05, random_state=seed, n_jobs=1,
                           verbose=-1)
    return model.fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
