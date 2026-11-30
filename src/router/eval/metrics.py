"""Probability, reliability and model-ranking metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean binary log loss with clipping at the probability boundaries."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error between outcome and predicted probability."""
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC, undefined for single-class outcomes."""
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the stepwise precision-recall curve via average precision."""
    return float(average_precision_score(y, p)) if np.any(y == 1) else 0.0


def reliability_curve(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float | int]]:
    """Split sorted probabilities into equal-mass bins and summarize outcomes."""
    if bins < 1:
        raise ValueError("Expected a positive number of bins")
    order = np.argsort(p, kind="stable")
    return [
        {"count": len(rows), "confidence": float(np.mean(p[rows])), "accuracy": float(np.mean(y[rows]))}
        for rows in np.array_split(order, bins) if len(rows)
    ]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error weighted by the number of examples per bin."""
    if not len(p):
        return float("nan")
    curve = reliability_curve(y, p, bins)
    return float(sum(row["count"] * abs(row["confidence"] - row["accuracy"]) for row in curve) / len(p))


def pairwise_ranking_acc(
    p_f: np.ndarray, p_others: np.ndarray, y_f: np.ndarray, y_others: np.ndarray,
    mask_f: np.ndarray | None = None, mask_others: np.ndarray | None = None,
) -> float:
    """Score rankings across observed model pairs that disagree in correctness."""
    target = np.asarray(y_f).reshape(-1, 1)
    score = np.asarray(p_f).reshape(-1, 1)
    others = np.asarray(y_others)
    if others.ndim == 1:
        others = others[:, None]
    other_scores = np.asarray(p_others).reshape(others.shape)
    valid = np.isfinite(target) & np.isfinite(others) & (target != others)
    valid &= np.isfinite(score) & np.isfinite(other_scores)
    if mask_f is not None:
        valid &= np.asarray(mask_f, dtype=bool).reshape(-1, 1)
    if mask_others is not None:
        valid &= np.asarray(mask_others, dtype=bool).reshape(others.shape)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.where(score == other_scores, 0.5, (score > other_scores) == (target > others))[valid]))


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    """Return JSON-safe metrics for one nonempty set of observed outcomes."""
    scores = {
        "log_loss": log_loss(y, p), "brier": brier(y, p), "ece": ece(y, p),
        "auroc": auroc(y, p), "auprc": auprc(y, p),
    }
    return {name: value if np.isfinite(value) else None for name, value in scores.items()}


def slice_report(df: pd.DataFrame, by: str | Sequence[str]) -> pd.DataFrame:
    """Compute metrics by one or more caller-supplied slice columns."""
    columns = [by] if isinstance(by, str) else list(by)
    results = []
    for key, group in df.groupby(columns, observed=True, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        observed = group.dropna(subset=["y", "p"])
        if not observed.empty:
            results.append({
                **dict(zip(columns, keys, strict=True)), "count": len(observed),
                **probability_metrics(observed["y"].to_numpy(), observed["p"].to_numpy()),
            })
    return pd.DataFrame(results)


def query_hardness(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Classify query hardness from observed shared-model outcomes only."""
    count = mask.sum(axis=1)
    rate = np.divide(np.where(mask, y, 0).sum(axis=1), count, out=np.zeros(len(y)), where=count > 0)
    return np.select(
        [count == 0, rate <= 0.2, rate >= 0.8], ["unknown", "hard", "easy"], default="medium"
    )
