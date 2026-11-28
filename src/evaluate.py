"""Model-agnostic evaluation: every model is judged by the same functions on the same split.

All functions take y (0/1), score (higher = more suspicious) and, where money matters, amount.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def alert_budget(time_seconds: pd.Series, alerts_per_day: float) -> int:
    """Convert a daily analyst capacity into an alert count for this evaluation window."""
    window_days = (time_seconds.max() - time_seconds.min()) / 86400
    return max(1, int(round(alerts_per_day * window_days)))


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    """Threshold-free metrics. PR-AUC is the headline; ROC-AUC is shown to make the point that it flatters."""
    return {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
    }


def metrics_at_threshold(y: np.ndarray, score: np.ndarray, amount: np.ndarray,
                         threshold: float, review_cost: float) -> dict:
    """What happens if we alert on every transaction with score >= threshold."""
    y = np.asarray(y)
    amount = np.asarray(amount)
    alert = np.asarray(score) >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    caught = float(amount[alert & (y == 1)].sum())
    missed = float(amount[~alert & (y == 1)].sum())
    return {
        "threshold": threshold,
        "alerts": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "fraud_amount_caught": caught,
        "fraud_amount_missed": missed,
        "review_cost": review_cost * (tp + fp),
        "net_savings": caught - review_cost * (tp + fp),
    }


def threshold_for_budget(score: np.ndarray, budget: int) -> float:
    """Score of the budget-th highest transaction: alerting at >= this gives about `budget` alerts."""
    ranked = np.sort(np.asarray(score))[::-1]
    return float(ranked[min(budget, len(ranked)) - 1])


def savings_curve(y: np.ndarray, score: np.ndarray, amount: np.ndarray, review_cost: float) -> pd.DataFrame:
    """Net savings if we alert on the top-k transactions, for every k. Vectorised, no loop."""
    order = np.argsort(-np.asarray(score), kind="stable")
    y_sorted = np.asarray(y)[order]
    caught = np.cumsum(np.asarray(amount)[order] * y_sorted)
    k = np.arange(1, len(order) + 1)
    return pd.DataFrame({
        "alerts": k,
        "threshold": np.asarray(score)[order],
        "tp": np.cumsum(y_sorted),
        "fraud_amount_caught": caught,
        "net_savings": caught - review_cost * k,
    })


def threshold_for_max_savings(y: np.ndarray, score: np.ndarray, amount: np.ndarray,
                              review_cost: float, max_alerts: int | None = None) -> float:
    """Threshold that maximises net savings, optionally capped by analyst capacity. Pick it on VAL, never on test."""
    curve = savings_curve(y, score, amount, review_cost)
    if max_alerts is not None:
        curve = curve[curve["alerts"] <= max_alerts]
    return float(curve.loc[curve["net_savings"].idxmax(), "threshold"])


def bootstrap_ci(y: np.ndarray, score: np.ndarray, metric_fn, rounds: int = 1000,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI over rows.

    Caveat: frauds arrive in bursts, so rows are not independent and this interval is
    still somewhat too narrow. It is a lower bound on our uncertainty, not the full picture.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    n = len(y)
    stats = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        stats.append(metric_fn(y[idx], score[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def recall_at_k(k: int):
    """Build a metric_fn for bootstrap_ci: share of frauds inside the top-k scores."""
    def _fn(y: np.ndarray, score: np.ndarray) -> float:
        top = np.argsort(-score, kind="stable")[:k]
        return float(y[top].sum() / y.sum())
    return _fn


# def evaluate(name: str, y, score, amount, time_seconds, cfg: dict, threshold: float) -> dict:
#     """One row of the model comparison table. `threshold` must come from the validation set."""
#     ev = cfg["evaluation"]
#     y = np.asarray(y)
#     score = np.asarray(score)
#     budget = alert_budget(time_seconds, ev["alerts_per_day"])
#     row = {"model": name, "alert_budget": budget}
#     row.update(ranking_metrics(y, score))
#     row["pr_auc_ci"] = bootstrap_ci(y, score, average_precision_score, ev["bootstrap_rounds"], cfg["seed"])
#     row["recall_at_budget"] = recall_at_k(budget)(y, score)
#     row["recall_at_budget_ci"] = bootstrap_ci(y, score, recall_at_k(budget), ev["bootstrap_rounds"], cfg["seed"])
#     at_thr = metrics_at_threshold(y, score, amount, threshold, ev["review_cost"])
#     row.update({f"thr_{k}": v for k, v in at_thr.items()})
#     return row

def evaluate(name: str, y, score, amount, time_seconds, cfg: dict, threshold: float, with_ci: bool = True) -> dict:
    """One row of the model comparison table. `threshold` must come from the validation set.

    with_ci=False skips the bootstrap (slow); rolling-origin runs use the spread across folds instead.
    """
    ev = cfg["evaluation"]
    y = np.asarray(y)
    score = np.asarray(score)
    budget = alert_budget(time_seconds, ev["alerts_per_day"])
    row = {"model": name, "alert_budget": budget, "test_frauds": int(y.sum())}
    row.update(ranking_metrics(y, score))
    row["recall_at_budget"] = recall_at_k(budget)(y, score)
    if with_ci:
        row["pr_auc_ci"] = bootstrap_ci(y, score, average_precision_score, ev["bootstrap_rounds"], cfg["seed"])
        row["recall_at_budget_ci"] = bootstrap_ci(y, score, recall_at_k(budget), ev["bootstrap_rounds"], cfg["seed"])
    at_thr = metrics_at_threshold(y, score, amount, threshold, ev["review_cost"])
    row.update({f"thr_{k}": v for k, v in at_thr.items()})
    return row