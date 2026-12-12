SUMMARY: logistic regression without scaling (broken code)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

def fit(X, y, seed)
    return LogisticRegression().fit(X, y)

def predict_proba(model, X):
    return model.predict_proba(X)
```
