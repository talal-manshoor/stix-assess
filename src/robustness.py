"""How much should we trust a number? Block bootstrap (respects fraud bursts) and multi-seed spread."""
import numpy as np
import pandas as pd

from src.models import build_model


def _block_resamples(time_seconds, block_minutes: float, rounds: int, seed: int):
    """Yield row indices for each bootstrap round, resampling whole time blocks with replacement."""
    blocks = (np.asarray(time_seconds) // (block_minutes * 60)).astype(int)
    block_ids = np.unique(blocks)
    rows_by_block = {b: np.flatnonzero(blocks == b) for b in block_ids}
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        picked = rng.choice(block_ids, size=len(block_ids), replace=True)
        yield np.concatenate([rows_by_block[b] for b in picked])


def block_bootstrap_ci(y, score, time_seconds, metric_fn, block_minutes: float = 30,
                       rounds: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI where whole time blocks are resampled, not single rows.

    Frauds from one burst share a block, so they are kept or dropped together. That respects the
    dependence between rows that the row bootstrap ignores, which gives a wider and more honest interval.
    """
    y, score = np.asarray(y), np.asarray(score)
    stats = [metric_fn(y[idx], score[idx])
             for idx in _block_resamples(time_seconds, block_minutes, rounds, seed) if y[idx].sum() > 0]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_block_bootstrap_diff(y, score_a, score_b, time_seconds, metric_fn, block_minutes: float = 30,
                                rounds: int = 1000, seed: int = 42) -> np.ndarray:
    """metric(A) - metric(B) on the SAME resampled rows each round.

    Pairing matters: both models face the same easy or hard sample, so the noise they share cancels.
    This answers "is A better than B?" more directly than comparing two separate CIs.
    """
    y, a, b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    return np.array([metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx])
                     for idx in _block_resamples(time_seconds, block_minutes, rounds, seed) if y[idx].sum() > 0])


def seed_spread(model_name: str, cfg: dict, seeds: list[int], X_train, y_train, X_eval, y_eval, metric_fn) -> pd.Series:
    """Train the same model with different random seeds; return the metric per seed."""
    out = {}
    for s in seeds:
        model = build_model(model_name, {**cfg, "seed": s}).fit(X_train, y_train)
        out[s] = metric_fn(np.asarray(y_eval), model.score(X_eval))
    return pd.Series(out, name=model_name)