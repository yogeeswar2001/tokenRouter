"""Paired percentile confidence intervals for queries and held-out models."""

from collections.abc import Callable

import numpy as np


def _interval(estimate: float, samples: np.ndarray) -> tuple[float, float, float]:
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return estimate, float("nan"), float("nan")
    low, high = np.percentile(finite, [2.5, 97.5])
    return estimate, float(low), float(high)


def paired_bootstrap(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    preds_a: np.ndarray, preds_b: np.ndarray, y: np.ndarray, B: int = 1000, seed: int = 0,
) -> tuple[float, float, float]:
    """Resample whole query rows and return the A-minus-B metric interval."""
    if preds_a.shape != preds_b.shape or preds_a.shape != y.shape or len(y) == 0 or B < 1:
        raise ValueError("Paired bootstrap needs aligned nonempty arrays and positive B")
    rng = np.random.default_rng(seed)
    samples = np.empty(B)
    for index in range(B):
        rows = rng.integers(0, len(y), size=len(y))
        samples[index] = metric_fn(y[rows], preds_a[rows]) - metric_fn(y[rows], preds_b[rows])
    return _interval(metric_fn(y, preds_a) - metric_fn(y, preds_b), samples)


def model_level_bootstrap(
    differences: np.ndarray, B: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Resample one paired difference per held-out model."""
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or not len(differences) or not np.isfinite(differences).all() or B < 1:
        raise ValueError("Expected a nonempty vector of finite model differences and positive B")
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(B, len(differences)), replace=True)
    return _interval(float(differences.mean()), draws.mean(axis=1))
