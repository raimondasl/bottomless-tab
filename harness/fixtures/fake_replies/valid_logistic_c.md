SUMMARY: stronger regularisation for the logistic regression (C = 0.3)

```python
# fake-sandbox: {"model": "logistic", "params": {"C": 0.3}}
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
```
