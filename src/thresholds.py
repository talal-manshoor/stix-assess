"""Ways to turn a score into an alert decision, and how well each survives a change in fraud rate.

All strategies are fitted on VAL and applied unchanged to TEST, except 'oracle' (hindsight upper bound).
"""
import numpy as np
import pandas as pd

from src.evaluate import alert_budget, metrics_at_threshold, savings_curve, threshold_for_max_savings


def thr_max_savings(y_val, s_val, amount_val, time_val, cfg) -> float:
    """Current approach: threshold that maximised net savings on val (capped by val capacity)."""
    ev = cfg["evaluation"]
    return threshold_for_max_savings(y_val, s_val, amount_val, ev["review_cost"],
                                     max_alerts=alert_budget(time_val, ev["alerts_per_day"]))


def thr_capacity(s_val, time_val, cfg) -> float:
    """Alert rate that fills analyst capacity: the val score quantile at (1 - alerts / transactions).

    Uses only the score distribution, which is dominated by legit traffic and barely moves when
    the fraud rate shifts. No labels needed, so it can be re-estimated daily from yesterday's scores.
    """
    budget = alert_budget(time_val, cfg["evaluation"]["alerts_per_day"])
    alert_rate = budget / len(s_val)
    return float(np.quantile(s_val, 1 - alert_rate))


def thr_oracle(y_test, s_test, amount_test, cfg) -> float:
    """Best possible threshold in hindsight on test. Not usable in practice; it is the ceiling."""
    curve = savings_curve(y_test, s_test, amount_test, cfg["evaluation"]["review_cost"])
    return float(curve.loc[curve["net_savings"].idxmax(), "threshold"])


def expected_value_alerts(s_test, amount_test, review_cost: float) -> np.ndarray:
    """Alert when expected fraud loss exceeds the cost of a review: p * amount > review_cost.

    No threshold is fitted at all; it follows from the cost model. Only valid if p is a calibrated
    probability (true for unweighted LightGBM/XGBoost, not for class-weighted logreg).
    """
    return np.asarray(s_test) * np.asarray(amount_test) > review_cost


def metrics_for_mask(y, amount, alert: np.ndarray, review_cost: float) -> dict:
    """Same output as metrics_at_threshold, for a boolean alert mask."""
    y, amount = np.asarray(y), np.asarray(amount)
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    caught = float(amount[alert & (y == 1)].sum())
    return {"alerts": tp + fp, "tp": tp, "fp": fp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "fraud_amount_caught": caught,
            "net_savings": caught - review_cost * (tp + fp)}


def compare_strategies(y_val, s_val, amount_val, time_val, y_test, s_test, amount_test, time_test, cfg) -> pd.DataFrame:
    """One row per strategy: what happens on test if we deploy it."""
    rc = cfg["evaluation"]["review_cost"]
    budget_test = alert_budget(time_test, cfg["evaluation"]["alerts_per_day"])
    rows = {}
    for name, thr in [
        ("max_savings_on_val", thr_max_savings(y_val, s_val, amount_val, time_val, cfg)),
        ("capacity_quantile", thr_capacity(s_val, time_val, cfg)),
        ("oracle_hindsight", thr_oracle(y_test, s_test, amount_test, cfg)),
    ]:
        m = metrics_at_threshold(y_test, s_test, amount_test, thr, rc)
        rows[name] = {k: m[k] for k in ["threshold", "alerts", "tp", "fp", "precision", "recall",
                                        "fraud_amount_caught", "net_savings"]}
    ev_mask = expected_value_alerts(s_test, amount_test, rc)
    rows["expected_value_p_x_amount"] = {"threshold": np.nan, **metrics_for_mask(y_test, amount_test, ev_mask, rc)}
    out = pd.DataFrame(rows).T
    out["test_capacity"] = budget_test
    out["pct_of_oracle_savings"] = out["net_savings"] / out.loc["oracle_hindsight", "net_savings"]
    return out
