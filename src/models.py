"""Model registry. Every model exposes fit(X, y) and score(X) -> higher means more suspicious.

Adding a model = write one builder function and add it to MODELS.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class Model:
    """Thin wrapper so supervised, unsupervised and rule-based scorers look identical to the evaluator."""

    def __init__(self, name: str, estimator=None, supervised: bool = True):
        self.name = name
        self.estimator = estimator
        self.supervised = supervised

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Model":
        if self.supervised:
            self.estimator.fit(X, y)
        else:
            self.estimator.fit(X)  # anomaly detector never sees labels
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.supervised:
            return self.estimator.predict_proba(X)[:, 1]
        return -self.estimator.score_samples(X)  # sklearn: lower = more anomalous, so flip


class RuleV14(Model):
    """One-feature rule from the EDA: the bar every ML model has to beat."""

    def __init__(self):
        super().__init__("rule_v14")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Model":
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return -X["V14"].to_numpy()


def build_rule_v14(cfg: dict) -> Model:
    return RuleV14()


def build_logreg(cfg: dict) -> Model:
    p = cfg["models"]["logreg"]
    est = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=2000),
    )
    return Model("logreg", est)


def build_lightgbm(cfg: dict) -> Model:
    p = cfg["models"]["lightgbm"]
    est = LGBMClassifier(**p, random_state=cfg["seed"], verbose=-1)
    return Model("lightgbm", est)


def build_xgboost(cfg: dict) -> Model:
    p = cfg["models"]["xgboost"]
    est = XGBClassifier(**p, random_state=cfg["seed"], n_jobs=-1)
    return Model("xgboost", est)


def build_isolation_forest(cfg: dict) -> Model:
    p = cfg["models"]["isolation_forest"]
    est = IsolationForest(**p, random_state=cfg["seed"], n_jobs=-1)
    return Model("isolation_forest", est, supervised=False)


MODELS = {
    "rule_v14": build_rule_v14,
    "logreg": build_logreg,
    "lightgbm": build_lightgbm,
    "xgboost": build_xgboost,
    "isolation_forest": build_isolation_forest,
}


def build_model(name: str, cfg: dict) -> Model:
    return MODELS[name](cfg)