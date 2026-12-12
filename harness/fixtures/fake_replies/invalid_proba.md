SUMMARY: sharpen the probabilities

```python
# fake-sandbox: {"model": "bad_proba", "params": {"C": 1.0}}
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return 2.0 * model.predict_proba(X)
```
