"""Fit one shared temperature using observed validation logits."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Minimize stable binary log loss with a positive temperature."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        not logits.size or logits.shape != y.shape
        or not np.isfinite(logits).all() or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Temperature fitting requires aligned finite logits and binary labels")

    def objective(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0.0, scaled) - y * scaled))

    fit = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(fit.x)) if fit.success and fit.fun < objective(0.0) else 1.0


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Evaluate temperature-scaled probabilities in float64."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    return expit(np.asarray(logits, dtype=np.float64) / temperature)
