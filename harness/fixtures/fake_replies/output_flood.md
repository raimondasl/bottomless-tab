SUMMARY: verbose training log

```python
# fake-sandbox: {"model": "logistic", "train": "output_flood"}
import sys

from sklearn.linear_model import LogisticRegression


def fit(X, y, seed):
    line = "x" * 1_000_000
    for _ in range(5_000):
        sys.stdout.write(line)
    return LogisticRegression().fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
