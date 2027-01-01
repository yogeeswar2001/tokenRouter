"""Fit and score a single new model in a frozen prompt representation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit


def design(z: np.ndarray) -> np.ndarray:
    """Append the intercept column."""
    z = np.asarray(z, dtype=np.float64)
    return np.column_stack((z, np.ones(len(z))))


def prior_precision(dimension: int, scale: float) -> np.ndarray:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Prior scale must be positive and finite")
    return np.eye(dimension) / scale**2


def fit_map(
    Z: np.ndarray, y: np.ndarray, mu0: np.ndarray, prior_scale: float,
    prior_cov_inv: np.ndarray | None = None,
) -> np.ndarray:
    """Fit the model vector and bias with a Gaussian prior."""
    x = design(Z)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),) or not np.isin(y, (0, 1)).all() or mu0.shape != (x.shape[1],):
        raise ValueError("MAP fitting requires aligned binary outcomes and a prior including the bias")
    precision = prior_precision(x.shape[1], prior_scale) if prior_cov_inv is None else prior_cov_inv

    def objective(w):
        logits = x @ w
        delta = w - mu0
        penalty = precision @ delta
        loss = np.sum(np.logaddexp(0.0, logits) - y * logits) + 0.5 * (delta @ penalty)
        return loss, x.T @ (expit(logits) - y) + penalty

    solution = minimize(objective, mu0, jac=True, method="L-BFGS-B", options={"ftol": 1e-10, "maxiter": 500})
    if not solution.success or not np.isfinite(solution.x).all():
        # Weak priors can make correlated prompt features slow to fit with L-BFGS.
        # Reuse its iterate and solve the same objective with exact curvature.
        def hessian(w):
            logits = x @ w
            variance = expit(logits) * expit(-logits)
            return x.T @ (variance[:, None] * x) + precision

        initial = solution.x if np.isfinite(solution.x).all() else mu0
        retry = minimize(
            objective, initial, jac=True, hess=hessian, method="trust-exact",
            options={"gtol": 1e-6, "maxiter": 200},
        )
        if not retry.success or not np.isfinite(retry.x).all():
            raise RuntimeError(f"Onboarding fit failed: L-BFGS-B: {solution.message}; trust-exact: {retry.message}")
        return retry.x
    return solution.x


def laplace_posterior(Z: np.ndarray, w_star: np.ndarray, prior_cov_inv: np.ndarray) -> np.ndarray:
    """Invert the regularized logistic Hessian at the fitted parameters."""
    x = design(Z)
    p = expit(x @ w_star)
    hessian = x.T @ ((p * (1 - p))[:, None] * x) + prior_cov_inv
    return cho_solve(cho_factor(hessian), np.eye(len(w_star)))


def predictive_variance(x: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    return np.maximum(np.einsum("ij,ij->i", x @ covariance, x), 0.0)


def temperature_scale(p: np.ndarray, temperature: float) -> np.ndarray:
    """Apply the same monotonic probability transform to both scores."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return expit((np.log(p) - np.log1p(-p)) / temperature)


def predict(
    Zq: np.ndarray, w_star: np.ndarray, Sigma_post: np.ndarray, kappa: float = 1.0,
) -> dict[str, np.ndarray]:
    """Return posterior predictive probabilities and conservative routing scores."""
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("Kappa must be finite and nonnegative")
    x = design(Zq)
    mu = x @ w_star
    s2 = predictive_variance(x, Sigma_post)
    p = expit(mu / np.sqrt(1 + np.pi * s2 / 8))
    return {"mu": mu, "s2": s2, "p": p, "p_lcb": np.minimum(p, expit(mu - kappa * np.sqrt(s2)))}


def select_anchors(
    strategy: str, pool_idx: np.ndarray, Z: np.ndarray, n: int, seed: int,
    reveal_fn: Callable[[np.ndarray], np.ndarray], *,
    families: np.ndarray | None = None, mu0: np.ndarray | None = None, prior_scale: float = 1.0,
    distance_fraction: float = 0.05, round_size: int = 5,
) -> np.ndarray:
    """Choose a nested order of observed pool rows, revealing only chosen labels."""
    pool_idx = np.asarray(pool_idx, dtype=np.int64)
    if not 0 <= n <= len(pool_idx) or len(np.unique(pool_idx)) != len(pool_idx):
        raise ValueError("Anchor budget must fit the unique observed pool")
    rng = np.random.default_rng(seed)
    order = rng.permutation(pool_idx)
    if strategy == "random" or n == 0:
        return order[:n]
    if strategy == "stratified":
        if families is None:
            raise ValueError("Stratification needs a family for every query")
        groups = [order[families[order] == key] for key in np.unique(families[order])]
        groups = [groups[i] for i in rng.permutation(len(groups))]
        return np.array([rows[i] for i in range(n) for rows in groups if i < len(rows)][:n], dtype=np.int64)
    if strategy != "active" or mu0 is None or round_size < 1 or distance_fraction < 0:
        raise ValueError("Active selection needs a prior and valid round settings")

    chosen = order[:min(5, n)]
    if len(chosen) == n:
        return chosen
    candidates = order[len(chosen):]
    values = Z[candidates].astype(np.float64)
    available = np.ones(len(candidates), dtype=bool)
    x = design(values)
    precision = prior_precision(len(mu0), prior_scale)
    labels = reveal_fn(chosen)
    threshold2 = distance_fraction**2 * float(np.var(values, axis=0).sum())
    distance2 = np.full(len(candidates), np.inf)

    def add_distance(row: int) -> None:
        np.minimum(distance2, np.square(values - Z[row]).sum(axis=1), out=distance2)

    for row in chosen:
        add_distance(row)
    while len(chosen) < n:
        w = fit_map(Z[chosen], labels, mu0, prior_scale, precision)
        cov = laplace_posterior(Z[chosen], w, precision)
        ranked = np.argsort(-predictive_variance(x, cov), kind="stable")
        batch = []
        for _ in range(min(round_size, n - len(chosen))):
            diverse = ranked[available[ranked] & (distance2[ranked] >= threshold2)]
            # Fall back to farthest-first among the remaining queries if the threshold is exhausted.
            index = diverse[0] if len(diverse) else np.argmax(np.where(available, distance2, -1))
            available[index] = False
            row = candidates[index]
            batch.append(row)
            add_distance(row)
        chosen = np.concatenate((chosen, batch))
        if len(chosen) < n:
            labels = np.concatenate((labels, reveal_fn(np.asarray(batch))))
    return chosen
