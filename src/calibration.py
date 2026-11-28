"""Turn model scores into honest probabilities, fitted on VAL only.

Why: the cost rule (alert if p * amount > review_cost) multiplies p by money, so p must mean
"this fraction of such transactions really are fraud". Ranking metrics cannot see this.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-7


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    """Logistic regression on the score's log-odds: 2 parameters, stable with few frauds."""

    def fit(self, scores, y) -> "PlattCalibrator":
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(scores), np.asarray(y))
        return self

    def transform(self, scores) -> np.ndarray:
        return self.lr.predict_proba(_logit(scores))[:, 1]


class IsotonicCalibrator:
    """Monotone step function: flexible, but with ~50 val frauds it can overfit."""

    def fit(self, scores, y) -> "IsotonicCalibrator":
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(np.asarray(scores), np.asarray(y))
        return self

    def transform(self, scores) -> np.ndarray:
        return self.iso.predict(np.asarray(scores))


CALIBRATORS = {"raw": None, "platt": PlattCalibrator, "isotonic": IsotonicCalibrator}


def calibrate(method: str, val_scores, y_val, test_scores) -> np.ndarray:
    """Fit the calibrator on val, apply to test. 'raw' returns test scores unchanged."""
    if CALIBRATORS[method] is None:
        return np.asarray(test_scores)
    return CALIBRATORS[method]().fit(val_scores, y_val).transform(test_scores)


def calibration_metrics(y, p) -> dict:
    """Brier and log loss (lower = better), plus calibration-in-the-large: mean predicted vs actual rate."""
    y, p = np.asarray(y), np.clip(np.asarray(p), EPS, 1 - EPS)
    return {
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "mean_predicted": p.mean(),
        "actual_rate": y.mean(),
        "predicted_over_actual": p.mean() / y.mean(),
    }


def reliability_table(y, p, edges=(0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0)) -> pd.DataFrame:
    """Observed fraud rate per bin of predicted probability. Log-spaced bins because almost all p are tiny."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.cut(df["p"], bins=list(edges), include_lowest=True)
    return df.groupby("bin", observed=True).agg(
        n=("y", "size"), frauds=("y", "sum"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
