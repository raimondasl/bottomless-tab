SUMMARY: a very large ensemble

```python
# fake-sandbox: {"model": "logistic", "train": "timeout"}
import time

from sklearn.linear_model import LogisticRegression


def fit(X, y, seed):
    time.sleep(100000)
    return LogisticRegression().fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
