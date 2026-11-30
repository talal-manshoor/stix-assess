"""Per-transaction reason codes: which features pushed this score up, and by how much.

LightGBM: exact TreeSHAP values from the booster itself (pred_contrib=True), no extra library.
Logistic regression: coefficient * standardised value, which is exact for a linear model.
Both are in log-odds units, so contributions add up to the model's raw score.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.models import Model


def contributions(model: Model, X: pd.DataFrame) -> pd.DataFrame:
    """One row per transaction, one column per feature, plus a 'bias' column. Values in log-odds."""
    est = model.estimator
    if isinstance(est, LGBMClassifier):
        raw = est.predict(X, pred_contrib=True)
        return pd.DataFrame(raw, columns=[*X.columns, "bias"], index=X.index)
    if isinstance(est, Pipeline):
        scaler, clf = est.steps[0][1], est.steps[-1][1]
        z = scaler.transform(X)
        contrib = z * clf.coef_[0]
        out = pd.DataFrame(contrib, columns=X.columns, index=X.index)
        out["bias"] = clf.intercept_[0]
        return out
    raise TypeError(f"no explainer for {type(est).__name__}")


def reason_codes(model: Model, X: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Top-n features that pushed each transaction towards fraud, formatted for an analyst."""
    contrib = contributions(model, X).drop(columns="bias")
    rows = []
    for idx, c in contrib.iterrows():
        top = c.nlargest(top_n)
        codes = [f"{feat}={X.at[idx, feat]:.2f} (+{val:.2f})" for feat, val in top.items() if val > 0]
        rows.append({"row": idx, "reason_codes": "; ".join(codes)})
    return pd.DataFrame(rows).set_index("row")


def global_importance(model: Model, X: pd.DataFrame) -> pd.Series:
    """Mean absolute contribution per feature: how much each feature moves scores on average."""
    contrib = contributions(model, X).drop(columns="bias")
    return contrib.abs().mean().sort_values(ascending=False)