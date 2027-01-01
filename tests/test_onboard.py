"""Check posterior behavior, anchor access and paired reports."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from router.eval.lomo_report import intervals
from router.models.onboard import (
    fit_map, laplace_posterior, predict, prior_precision, select_anchors, temperature_scale,
)


def test_map_recovers_direction_and_regularizes_separation():
    rng = np.random.default_rng(22)
    z = rng.normal(size=(200, 4))
    true = np.array([1.5, -0.8, 0.6, 0.7])
    y = rng.binomial(1, expit(z @ true + 0.2))
    prior = np.zeros(5)
    fit = fit_map(z, y, prior, 1.0)
    assert fit[:-1] @ true / (np.linalg.norm(fit[:-1]) * np.linalg.norm(true)) > 0.9
    assert np.isfinite(fit_map(z[:10], np.ones(10), prior, 1.0)).all()


def test_weak_prior_converges_with_ill_conditioned_features():
    rng = np.random.default_rng(13)
    z = rng.normal(size=(100, 32)) * np.geomspace(1, 1e-4, 32)
    y = (z[:, 0] + rng.normal(scale=0.15, size=100) > 0).astype(float)
    scale = 100.0
    fit = fit_map(z, y, np.zeros(33), scale)

    x = np.column_stack((z, np.ones(len(z))))
    gradient = x.T @ (expit(x @ fit) - y) + fit / scale**2
    assert np.linalg.norm(gradient, ord=np.inf) < 1e-5


def test_predictive_limits_and_conservative_score():
    z = np.array([[-1.0], [0.0], [1.0]])
    w = np.array([2.0, 1.0])
    exact = predict(z, w, np.zeros((2, 2)))
    np.testing.assert_allclose(exact["p"], expit(z[:, 0] * 2 + 1))
    uncertain = predict(z, w, np.eye(2) * 1e14)
    np.testing.assert_allclose(uncertain["p"], 0.5, atol=1e-6)
    assert np.all(uncertain["p_lcb"] <= uncertain["p"])
    assert np.all(temperature_scale(uncertain["p_lcb"], 2) <= temperature_scale(uncertain["p"], 2))


def test_anchor_alignment_budget_and_access():
    rng = np.random.default_rng(17)
    z = rng.normal(size=(60, 3))
    pool = np.arange(0, 60, 2)
    family = np.repeat(["a", "b", "c"], 20)
    calls = []

    def reveal(rows):
        calls.extend(rows)
        assert set(rows) <= set(pool)
        return (z[rows, 0] > 0).astype(int)

    for strategy in ("random", "stratified"):
        first = select_anchors(strategy, pool, z, 12, 4, reveal, families=family)
        second = select_anchors(strategy, pool, -z, 18, 4, reveal, families=family)
        np.testing.assert_array_equal(first, second[:12])
        if strategy == "stratified":
            assert np.unique(family[first], return_counts=True)[1].tolist() == [4, 4, 4]
    assert calls == []
    initial = select_anchors("random", pool, z, 5, 4, reveal)
    active = select_anchors("active", pool, z, 13, 4, reveal, mu0=np.zeros(4))
    np.testing.assert_array_equal(active[:5], initial)
    assert len(active) == len(set(active)) == 13
    assert set(calls) <= set(active)
    assert len(set(calls)) == len(calls)
    with pytest.raises(ValueError, match="budget"):
        select_anchors("active", pool, z, 31, 4, reveal, mu0=np.zeros(4))


def test_active_posterior_trace_across_synthetic_seeds():
    traces = {"random": [], "active": []}
    prior = np.zeros(5)
    precision = prior_precision(len(prior), 1.0)
    pool = np.arange(200)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(len(pool), 4))
        outcomes = rng.binomial(1, expit(z @ np.array([0.5, 0.2, -0.3, 0.2])))
        for strategy in traces:
            rows = select_anchors(strategy, pool, z, 25, seed, outcomes.__getitem__, mu0=prior)
            w = fit_map(z[rows], outcomes[rows], prior, 1.0)
            covariance = laplace_posterior(z[rows], w, precision)
            small = laplace_posterior(z[rows[:5]], w, precision)
            assert np.trace(covariance) < np.trace(small)
            traces[strategy].append(np.trace(covariance))
    random, active = (np.mean(traces[strategy]) for strategy in ("random", "active"))
    print(f"Mean posterior trace across 20 seeds: random {random:.4f}, active {active:.4f}")
    assert active <= random


def test_intervals_preserve_uniform_query_pair_difference():
    frame = pd.DataFrame({"qid": ["a", "a", "b", "c"], "held_out": [1, 2, 1, 2], "loss": [0.25] * 4})
    result = intervals(frame, 100, 0)
    for field in ("estimate", "query_ci_low", "query_ci_high", "model_ci_low", "model_ci_high"):
        assert result[field] == pytest.approx(0.25)
    assert result["models"] == 2
    assert result["queries"] == 3
