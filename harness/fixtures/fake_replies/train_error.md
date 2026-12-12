SUMMARY: polynomial features with a wrong argument

```python
# fake-sandbox: {"model": "logistic", "train": "error", "stderr": "Traceback (most recent call last):\n  File \"/work/train.py\", line 9, in fit\n    PolynomialFeatures(degree=-1).fit(X)\nValueError: degree must be a non-negative integer, got -1."}
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def fit(X, y, seed):
    PolynomialFeatures(degree=-1).fit(X)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
