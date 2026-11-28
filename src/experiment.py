"""Run models on one split or on every rolling-origin fold. Shared by notebooks and (later) train.py."""
import time

import numpy as np
import pandas as pd

from src.data import Splits, rolling_splits
from src.evaluate import alert_budget, evaluate, threshold_for_max_savings
from src.features import build_features
from src.models import build_model


def run_fold(splits: Splits, cfg: dict, model_names: list[str], with_ci: bool = True) -> tuple[pd.DataFrame, dict]:
    """Train on train, pick threshold on val, score test once. Returns the results table and test scores."""
    ev = cfg["evaluation"]
    X_tr, y_tr = build_features(splits.train, cfg)
    X_va, y_va = build_features(splits.val, cfg)
    X_te, y_te = build_features(splits.test, cfg)
    val_budget = alert_budget(splits.val["Time"], ev["alerts_per_day"])

    rows, test_scores = [], {}
    for name in model_names:
        t0 = time.perf_counter()
        model = build_model(name, cfg).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        thr = threshold_for_max_savings(y_va, model.score(X_va), splits.val["Amount"],
                                        ev["review_cost"], max_alerts=val_budget)
        t0 = time.perf_counter()
        s_te = model.score(X_te)
        us_per_tx = (time.perf_counter() - t0) / len(X_te) * 1e6
        row = evaluate(name, y_te, s_te, splits.test["Amount"], splits.test["Time"], cfg, thr, with_ci=with_ci)
        row.update({"fit_seconds": fit_s, "score_us_per_tx": us_per_tx})
        rows.append(row)
        test_scores[name] = s_te
    test_scores["_y"] = y_te.to_numpy()
    test_scores["_amount"] = splits.test["Amount"].to_numpy()
    test_scores["_budget"] = alert_budget(splits.test["Time"], ev["alerts_per_day"])
    return pd.DataFrame(rows).set_index("model"), test_scores


def run_rolling(raw: pd.DataFrame, cfg: dict, model_names: list[str]) -> pd.DataFrame:
    """Every model on every fold. One row per (fold, model)."""
    tables = []
    for fold, splits in rolling_splits(raw, cfg).items():
        table, _ = run_fold(splits, cfg, model_names, with_ci=False)
        tables.append(table.reset_index().assign(fold=fold))
    return pd.concat(tables, ignore_index=True)


def summarise_rolling(per_fold: pd.DataFrame, metric: str = "pr_auc") -> pd.DataFrame:
    """Mean, spread and number of folds won, per model. A model is 'better' only if it wins most folds."""
    wide = per_fold.pivot(index="fold", columns="model", values=metric)
    wins = wide.idxmax(axis=1).value_counts().reindex(wide.columns, fill_value=0)
    return pd.DataFrame({
        f"{metric}_mean": wide.mean(),
        f"{metric}_std": wide.std(),
        f"{metric}_min": wide.min(),
        f"{metric}_max": wide.max(),
        f"{metric}_folds_won": wins,
    }).sort_values(f"{metric}_mean", ascending=False)