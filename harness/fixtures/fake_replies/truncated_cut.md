SUMMARY: gradient boosting with early stopping

```python
from sklearn.ensemble import HistGradientBoostingClassifier


def fit(X, y, seed):
    return HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=seed).fit(X, y)


def predict_proba(model, X):
    return model.predict_pro
