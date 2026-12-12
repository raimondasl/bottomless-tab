SUMMARY: wrap the model in a small class that renormalises the probabilities

```python
# fake-sandbox: {"model": "custom_class", "params": {"C": 0.5}}
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class Model:
    def __init__(self, C):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=5000)

    def fit(self, X, y):
        self.clf.fit(self.scaler.fit_transform(X), y)
        return self

    def proba(self, X):
        p = self.clf.predict_proba(self.scaler.transform(X))
        return p / p.sum(axis=1, keepdims=True)


def fit(X, y, seed):
    return Model(0.5).fit(X, y)


def predict_proba(model, X):
    return model.proba(X)
```
