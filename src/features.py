"""Turn a raw dataframe into model inputs. Same function for train, val, test and serving."""
import numpy as np
import pandas as pd

from src.data import PCA_COLS, TARGET


def build_features(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). Raw Time is never a feature: it is a counter, not a property of the transaction."""
    f = cfg["features"]
    X = df[PCA_COLS].copy()
    if f.get("log_amount"):
        X["log_amount"] = np.log1p(df["Amount"])
    else:
        X["amount"] = df["Amount"]
    if f.get("is_zero_amount"):
        X["is_zero_amount"] = (df["Amount"] == 0).astype("int8")
    if f.get("hour_of_day"):
        X["hour_of_day"] = ((df["Time"] // 3600) % 24).astype("int8")
    drop = f.get("drop") or []
    X = X.drop(columns=[c for c in drop if c in X.columns])
    return X, df[TARGET]