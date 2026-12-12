SUMMARY: spline features before the logistic regression

Splines let a linear model bend with each feature.

```py
# fake-sandbox: {"model": "spline", "params": {"n_knots": 5, "C": 1.0}}
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3),
                         LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
