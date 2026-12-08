import numpy as np
import pandas as pd
import pytest

from src import metrics
from src.models import RecencyRule

Y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
SCORE = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])


def test_recall_at_share_by_hand():
    # Top 20% = the two highest scores: one churner out of three.
    assert metrics.recall_at_share(Y, SCORE, 0.2) == pytest.approx(1 / 3)
    assert metrics.recall_at_share(Y, SCORE, 1.0) == pytest.approx(1.0)


def test_precision_and_lift_by_hand():
    assert metrics.precision_at_share(Y, SCORE, 0.3) == pytest.approx(2 / 3)
    # Top 30% finds 2 of 3 churners; random would find 30% of them.
    assert metrics.lift_at_share(Y, SCORE, 0.3) == pytest.approx((2 / 3) / 0.3)


def test_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    assert metrics.evaluate(y, s, share=0.4)["recall_top40"] == pytest.approx(1.0)
    assert metrics.evaluate(y, s)["roc_auc"] == pytest.approx(1.0)


def test_bootstrap_ci_is_reproducible_and_contains_the_auc():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.4, 500)
    s = y * 0.5 + rng.random(500)
    low, high = metrics.bootstrap_auc_ci(y, s, n_boot=300, seed=1)
    assert (low, high) == metrics.bootstrap_auc_ci(y, s, n_boot=300, seed=1)
    assert low < metrics.evaluate(y, s)["roc_auc"] < high


def test_gain_curve_ends_at_one():
    shares, gains = metrics.gain_curve(Y, SCORE, points=11)
    assert gains[0] == 0 and gains[-1] == pytest.approx(1.0)
    assert np.all(np.diff(gains) >= 0)


def test_recency_rule_ranks_the_quietest_first():
    X = pd.DataFrame({"recency_days": [5, 170, 60]})
    p = RecencyRule().predict_proba(X)[:, 1]
    assert list(np.argsort(-p)) == [1, 2, 0]
