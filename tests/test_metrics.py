"""Check the calibration and comparison math against reference values."""

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, log_loss as sklearn_log_loss, roc_auc_score

from router.eval.bootstrap import model_level_bootstrap, paired_bootstrap
from router.eval.metrics import auroc, brier, ece, log_loss, pairwise_ranking_acc
from router.models.calibration import fit_temperature, probabilities


def test_probability_metrics_match_sklearn() -> None:
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(0.001, 0.999, 500)
    assert log_loss(y, p) == pytest.approx(sklearn_log_loss(y, p))
    assert brier(y, p) == pytest.approx(brier_score_loss(y, p))
    assert auroc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert np.isnan(auroc(np.zeros_like(y), p))


def test_calibration_and_equal_mass_bins() -> None:
    p = np.repeat(np.arange(10) / 10, 20)
    y = np.concatenate([np.r_[np.ones(2 * i), np.zeros(20 - 2 * i)] for i in range(10)])
    assert ece(y, p) == pytest.approx(0)
    logits = np.r_[np.full(100, 4.0), np.full(100, -4.0)]
    y = np.r_[np.ones(75), np.zeros(25), np.ones(25), np.zeros(75)]
    temperature = fit_temperature(logits, y)
    assert temperature > 1
    assert probabilities(logits, temperature)[0] == pytest.approx(0.75, abs=1e-5)
    assert log_loss(y, probabilities(logits, temperature)) < log_loss(y, probabilities(logits))


def test_pairwise_rank_and_bootstrap() -> None:
    y = np.array([0, 1, 0, 1])
    assert pairwise_ranking_acc(y, (1 - y)[:, None], y, (1 - y)[:, None]) == 1.0
    assert pairwise_ranking_acc(y, y[:, None], y, (1 - y)[:, None]) == 0.5
    p = np.full(len(y), 0.5)
    assert paired_bootstrap(brier, p, p, y, B=20) == (0.0, 0.0, 0.0)
    assert model_level_bootstrap(np.full(4, 0.4), B=20) == pytest.approx((0.4, 0.4, 0.4))
