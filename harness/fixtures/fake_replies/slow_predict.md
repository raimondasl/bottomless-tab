SUMMARY: nearest neighbours on all training rows

```python
# fake-sandbox: {"model": "logistic", "predict": "timeout"}
import time

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X, y, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)


def predict_proba(model, X):
    time.sleep(100000)
    return model.predict_proba(X)
```
