SUMMARY: logistic regression with C = 2

```python
# fake-sandbox: {"model": "logistic", "params": {"C": 2.0}}
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```

This should regularise less than the current model, which may help because the training set has 3,000 rows and
the model has few parameters. A further idea would be to
