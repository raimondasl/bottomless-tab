SUMMARY: standardise each batch with its own statistics

```python
# fake-sandbox: {"model": "batch_dependent", "params": {"C": 1.0}}
import numpy as np
from sklearn.linear_model import LogisticRegression


def fit(X, y, seed):
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    return LogisticRegression(C=1.0, max_iter=5000).fit(Z, y)


def predict_proba(model, X):
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    return model.predict_proba(Z)
```
