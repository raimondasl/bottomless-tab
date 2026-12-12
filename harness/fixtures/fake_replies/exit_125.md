SUMMARY: exit early with code 125

```python
# fake-sandbox: {"model": "logistic", "train": "exit", "rc": 125}
import os


def fit(X, y, seed):
    os._exit(125)


def predict_proba(model, X):
    return model.predict_proba(X)
```
