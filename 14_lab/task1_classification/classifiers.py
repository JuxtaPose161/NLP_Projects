"""Классификаторы токсичных комментариев."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from xgboost import XGBClassifier

_SUPPORTED = ("rf", "xgb", "lr", "sgd", "nb")


class ToxicityClassifier:
    """Единый интерфейс для классификаторов токсичности."""

    def __init__(self, model_type: str = "rf", **kwargs):
        """
        Parameters
        ----------
        model_type : 'rf', 'xgb', 'lr', 'sgd' или 'nb'
        """
        if model_type == "rf":
            defaults = dict(n_estimators=300, n_jobs=-1, random_state=42)
            defaults.update(kwargs)
            self.model = RandomForestClassifier(**defaults)
        elif model_type == "xgb":
            defaults = dict(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            )
            defaults.update(kwargs)
            self.model = XGBClassifier(**defaults)
        elif model_type == "lr":
            defaults = dict(max_iter=1000, C=1.0, n_jobs=-1, random_state=42)
            defaults.update(kwargs)
            self.model = LogisticRegression(**defaults)
        elif model_type == "sgd":
            defaults = dict(loss="modified_huber", max_iter=1000,
                            n_jobs=-1, random_state=42)
            defaults.update(kwargs)
            self.model = SGDClassifier(**defaults)
        elif model_type == "nb":
            defaults = dict(alpha=0.1)
            defaults.update(kwargs)
            self.model = ComplementNB(**defaults)
        else:
            raise ValueError(
                f"Unknown model_type: {model_type!r}. Use one of {_SUPPORTED}."
            )
        self.model_type = model_type

    def fit(self, X, y) -> "ToxicityClassifier":
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def name(self) -> str:
        return {
            "rf": "Random Forest",
            "xgb": "XGBoost",
            "lr": "Logistic Regression",
            "sgd": "SGD (Modified Huber)",
            "nb": "Complement Naive Bayes",
        }[self.model_type]
